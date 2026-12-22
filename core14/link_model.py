"""Estimate a fiber between two native XYZ clicks. No tangent, reference layer or length input."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tracefiber import axes,unit,image_tensor
def view_frame(pair,rot):
    d=pair[:,1]-pair[:,0]
    length=torch.linalg.vector_norm(d,dim=-1)
    basis=axes(unit(d),rot)
    t=torch.linspace(0,1,33,device=d.device)
    q=pair[:,0,None]+t[None,:,None]*d[:,None]
    return q,basis,length
def make_grid(device):
    a=torch.arange(-16,17,dtype=torch.float32,device=device)*2.
    y,x=torch.meshgrid(a,a,indexing='ij')
    offsets=torch.tensor([[0,0,-1.4],[0,0,0],[0,0,1.4],[1.,0,0],[0,1.,0]],dtype=torch.float32,device=device)
    z=torch.stack([x,y,x*0.],-1)
    dot=(-(x*x+y*y)/30.).exp()
    return z[:,:,None,:]+offsets,dot,z[::2,::2,:2].reshape(-1,2)
def features(ct,frame,grid):
    q,basis,length=frame
    sh,dot,_=grid
    extent=ct.new_tensor([ct.size(4)-1,ct.size(3)-1,ct.size(2)-1])
    local=(sh.view(-1,3)@basis)*(2/extent)
    center=q*(2/extent)-1
    coords=local[:,None]+center[:,:,None]
    n=len(q)
    p=F.grid_sample(ct,coords.reshape(1,n*33,33,33*5,3),align_corners=True,padding_mode='border',mode='bilinear').reshape(n,33,33,33,5)
    dev,avg=torch.std_mean(p,(1,2,3,4),correction=0,keepdim=True)
    p=((p-avg)/dev.clamp_min(8.)).clamp(-4.,4.)
    t=torch.linspace(-1,1,33,device=q.device)
    marks=torch.stack((dot[None].expand(33,-1,-1),dot[None]*t[:,None,None]**8),-1)
    z=((length-96.)/50.)[:,None,None,None,None].expand(n,33,33,33,1)
    return torch.cat((p,marks[None].expand(n,-1,-1,-1,-1),z),-1).permute(0,4,1,2,3)
class Conv(nn.Sequential):
    def __init__(self,cin,cout,stride=1,k=3):
        super().__init__(nn.Conv3d(cin,cout,k,stride=stride,padding=k//2,bias=False),nn.BatchNorm3d(cout),nn.SiLU())
class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.m=nn.Sequential(Conv(c,c),nn.Conv3d(c,c,3,padding=1,bias=False),nn.BatchNorm3d(c))
    def forward(self,z):return F.silu(z+self.m(z))
class Link(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha=nn.Sequential(Conv(8,16,(1,2,2)),Block(16))
        self.beta=nn.Sequential(Conv(16,32,2),Block(32),Block(32))
        self.gamma=nn.Sequential(Conv(32,48,2),Block(48),Block(48),Block(48))
        self.cross=nn.Sequential(Conv(80,32,k=1),Block(32))
        self.final=nn.Sequential(Conv(48,16,k=1),Block(16),nn.Conv3d(16,1,1))
        self.match=nn.Sequential(Conv(48,32),nn.AdaptiveAvgPool3d(1),nn.Flatten(),nn.Linear(32,1))
    def forward(self,x):
        a=self.alpha(x)
        b=self.beta(a)
        c=self.gamma(b)
        bn=self.cross(torch.cat([b,F.interpolate(c,size=b.shape[2:],mode='nearest')],1))
        out=self.final(torch.cat([a,F.interpolate(bn,size=a.shape[2:],mode='nearest')],1))
        return out[:,0].flatten(2).float(),self.match(c).flatten().float()
def decode(pred,grid,frame,temp=1.):
    logits,match=pred
    ref,basis,length=frame
    prob=(logits/temp).softmax(-1)
    disp=prob@grid[2]
    loc=ref+disp@basis[:,:2]
    e=((grid[2][None,None]-disp[:,:,None]).square().sum(-1)*prob).sum(-1)
    return loc,match,e
def read(path,device):
    m=Link()
    with np.load(path,allow_pickle=False)as z:m.load_state_dict({k:torch.from_numpy(z[k])for k in z.files})
    return m.eval().to(device=device,memory_format=torch.channels_last_3d).requires_grad_(False)
@torch.inference_mode()
def predict(ct,model,pair,views=4,temp=1.,batch=24):
    device=next(model.parameters()).device
    a=image_tensor(ct,device)if isinstance(ct,np.ndarray)else ct
    grid=make_grid(device)
    if len(pair)<1 or pair.ndim!=3 or pair.shape[1:]!=(2,3) or not np.isfinite(pair).all():raise ValueError('Expected pairs of XYZ points')
    groups=[]
    for i in range(0,len(pair),batch):
        z=torch.as_tensor(pair[i:i+batch],device=device,dtype=torch.float32)
        runs=[]
        for v in range(views):
            flip=v%2
            angle=(v//2)*np.pi/(max(1,(views+1)//2)*2)
            frame=view_frame(z.flip(1)if flip else z,z.new_full((len(z),),angle))
            xx=features(a,frame,grid)
            with torch.autocast('cuda',dtype=torch.float16,enabled=device.type=='cuda'):
                result=model(xx)
            q,k,e=decode(result,grid,frame,temp)
            if flip:q,e=q.flip(1),e.flip(1)
            runs.append((q,k,e))
        pos,score,sig=[torch.stack(t)for t in zip(*runs)]
        mid=pos.mean(0)
        sd=(sig.mean(0)+(pos-mid).square().sum(-1).mean(0)).sqrt()
        mid[:,[0,-1]]=z
        sd[:,[0,-1]]=0
        groups.append((mid,score.mean(0),sd))
    q,k,e=[torch.cat(v).cpu().numpy() for v in zip(*groups)]
    q[:,[0,-1]]=pair
    return q,k,e
