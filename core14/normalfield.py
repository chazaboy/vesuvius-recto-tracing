"""Dense CT residual field around a provisional grid with the visible bank as a constraint."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage as nd
from field_sample import grid,extract
def block(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(8,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,1,1,bias=False),nn.GroupNorm(8,b),nn.SiLU())
class FieldNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(34,48)
        self.b=block(48,64,2)
        self.c=block(64,96,2)
        self.d=block(96,96)
        self.e=block(96+64,64)
        self.f=block(64+48,48)
        self.depth=nn.Conv2d(48,2,1)
    def forward(self,ct,valid,dist):
        def skip(a,b):return torch.cat([F.interpolate(a,size=b.shape[-2:],mode='bilinear',align_corners=True),b],1)
        features=torch.cat([ct*valid[:,None],valid[:,None].float(),(dist/45.).clamp_max(1.)[:,None],torch.exp(-dist[:,None]**2/60.)],1)
        a=self.a(features.contiguous(memory_format=torch.channels_last));b=self.b(a)
        c=self.c(b)
        x=self.e(skip(self.d(c)+c,b))
        y=self.f(skip(x,a))
        h=self.depth(y).float()
        return 10.*(h[:,0]*.2).tanh(),.3+F.softplus(h[:,1])
def load(file,device='cpu'):
    net=FieldNet()
    with np.load(file,allow_pickle=False)as z:net.load_state_dict({k:torch.from_numpy(z[k])for k in z.files},strict=True)
    return net.to(device,memory_format=torch.channels_last).eval().requires_grad_(False)
@torch.inference_mode()
def predict(net,values,mask,radius,views=8,batch=24):
    if values.ndim!=4 or values.shape[-1]!=31 or mask.shape!=values.shape[:-1]or radius.shape!=mask.shape:raise ValueError('Unregistered CT input')
    if views not in (1,2,4,8,16):raise ValueError('Invalid view count')
    device=next(net.parameters()).device
    means=[];deviations=[];dispersion=[]
    for i in range(0,len(values),batch):
        sl=slice(i,i+batch)
        a=(torch.from_numpy(values[sl]).to(device).float().permute(0,3,1,2)-128.)/48.
        v=torch.from_numpy(mask[sl]).to(device);d=torch.from_numpy(radius[sl]).to(device).float()
        res=[];scatter=[]
        for k in range(views):
            rot=k%4 if views>=4 else 2*k
            flip=k//4%2==1
            negative=k>=8
            def forward(b):return (b.flip(-1)if flip else b).rot90(rot,(-2,-1))
            def inverse(b):
                b=b.rot90(-rot,(-2,-1))
                return b.flip(-1)if flip else b
            out,s=net(forward(a.flip(1)if negative else a),forward(v),forward(d))
            res.append(inverse(-out if negative else out));scatter.append(inverse(s))
        mean=torch.stack(res)
        means.append(mean.mean(0).cpu().numpy())
        deviations.append(torch.stack(scatter).mean(0).cpu().numpy())
        dispersion.append(mean.std(0,unbiased=False).cpu().numpy())
    return tuple(np.concatenate(out)for out in (means,deviations,dispersion))
def frozen_scan(model,ct,origin,blocks,b,valid,hole,pitch,center=None,views=8):
    t=grid(b,valid,hole,pitch,center)
    x,m=extract(ct,origin,blocks,t)
    avg,sd,jitter=[q[0]for q in predict(model,x[None],m[None],t['dist'][None],views)]
    return t,avg,sd,jitter,m
def place(b,hole,t,z,support):
    ij=t['ij'].T
    xyz=b.copy()
    at=lambda a:nd.map_coordinates(a,ij,order=1,prefilter=False)
    w=at(support.astype('f4'))>.999
    n=np.stack([at(a)for a in t['n'].transpose(2,0,1)],-1)
    n/=np.maximum(.00001,np.linalg.norm(n,axis=-1,keepdims=True))
    delta=np.where(w,at(z),0)
    xyz[hole]=b[hole]+delta[:,None]*n
    return xyz,w
