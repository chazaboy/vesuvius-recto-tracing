"""Rectify a second narrow CT stack around the first estimate, in the same transverse frame."""
import torch
from torch import nn
from torch.nn import functional as F
from link_model import *
class LocalLink(Link):
    def __init__(self):
        super().__init__()
        self.alpha=nn.Sequential(Conv(8,16),Block(16))
def load_local(path,device):
    m=LocalLink()
    with np.load(path,allow_pickle=False)as z:m.load_state_dict({k:torch.from_numpy(z[k])for k in z.files})
    return m.eval().to(device=device,memory_format=torch.channels_last_3d).requires_grad_(False)
def window(device):
    a=torch.arange(-8,9,dtype=torch.float32,device=device)
    y,x=torch.meshgrid(a,a,indexing='ij')
    offsets=torch.tensor([[0,0,-1.25],[0,0,0],[0,0,1.25],[.55,0,0],[0,.55,0]],dtype=torch.float32,device=device)
    z=torch.stack([x,y,x*0.],-1)
    dot=(-(x*x+y*y)/8.).exp()
    return z[:,:,None,:]+offsets,dot,z[:,:,:2].reshape(-1,2)
def block(ct,frame,grid):
    q,basis,length=frame
    sh,dot,_=grid
    extent=ct.new_tensor([ct.size(4)-1,ct.size(3)-1,ct.size(2)-1])
    local=(sh.view(-1,3)@basis)*(2/extent)
    center=q*(2/extent)-1
    coords=local[:,None]+center[:,:,None]
    n=len(q)
    p=F.grid_sample(ct,coords.reshape(1,n*33,17,17*5,3),align_corners=True,padding_mode='border',mode='bilinear').reshape(n,33,17,17,5)
    dev,avg=torch.std_mean(p,(1,2,3,4),correction=0,keepdim=True)
    p=((p-avg)/dev.clamp_min(8.)).clamp(-4.,4.)
    t=torch.linspace(-1,1,33,device=q.device)
    marks=torch.stack((dot[None].expand(33,-1,-1),dot[None]*t[:,None,None]**8),-1)
    z=((length-96.)/50.)[:,None,None,None,None].expand(n,33,17,17,1)
    return torch.cat((p,marks[None].expand(n,-1,-1,-1,-1),z),-1).permute(0,4,1,2,3)
@torch.inference_mode()
def refine(ct,model,initial,views=4,temp=1.,batch=24):
    device=next(model.parameters()).device
    a=image_tensor(ct,device)if isinstance(ct,np.ndarray)else ct
    grid=window(device)
    if len(initial)<1 or initial.ndim!=3 or initial.shape[1:]!=(33,3)or not np.isfinite(initial).all():raise ValueError('Expected 33 samples per estimate')
    groups=[]
    for i in range(0,len(initial),batch):
        z=torch.as_tensor(initial[i:i+batch],device=device,dtype=torch.float32)
        runs=[]
        for v in range(views):
            flip=v%2
            angle=(v//2)*np.pi/(max(1,(views+1)//2)*2)
            q=z.flip(1)if flip else z
            _,directions,dist=view_frame(q[:,[0,-1]],q.new_full((len(q),),angle))
            frame=q,directions,dist
            xx=block(a,frame,grid)
            with torch.autocast('cuda',dtype=torch.float16,enabled=device.type=='cuda'):r=model(xx)
            loc,k,e=decode(r,grid,frame,temp)
            if flip:loc,e=loc.flip(1),e.flip(1)
            runs.append((loc,k,e))
        pos,score,sig=[torch.stack(t)for t in zip(*runs)]
        mid=pos.mean(0)
        sd=(sig.mean(0)+(pos-mid).square().sum(-1).mean(0)).sqrt()
        mid[:,[0,-1]]=z[:,[0,-1]]
        sd[:,[0,-1]]=0
        groups.append((mid,score.mean(0),sd))
    return tuple(torch.cat(v).cpu().numpy()for v in zip(*groups))
