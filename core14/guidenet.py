"""Independent guide-conditioned, 3D sheet membership estimator."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
def stage(a,b,step=1):
    return nn.Sequential(nn.Conv3d(a,b,3,padding=1,stride=step,bias=False),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv3d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
def geometry(z,r,d):
    # z[:,0] is an observed point, z[:,1] is a CT-only connecting ridge.
    cols=z.shape[-1]
    u=(torch.arange(r,device=z.device,dtype=torch.float32)-r//2)[None,:,None,None]
    v=(torch.arange(d,device=z.device,dtype=torch.float32)-d//2)[None,None,None,:]
    marker=z[:,0,None,:,None]
    seed=z[:,1,None,:,None]
    profiles=(-.125*(v-seed)**2).exp()
    first=(-.35*u.square()).exp()
    extra=profiles*first
    l=(-.10*v.square()).exp()
    return torch.stack(torch.broadcast_tensors(extra,first*l*marker,profiles,l,(u.abs()/12).clamp_max(2),first),1)
class Guide(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Sequential(nn.Conv3d(3,16,(5,5,3),stride=(2,2,1),padding=(2,2,1),bias=False),nn.GroupNorm(4,16),nn.SiLU())
        self.a=stage(22,16)
        self.b=stage(16,24,2)
        self.c=stage(24,40,2)
        self.d=stage(40,64,2)
        self.deep=stage(64,64)
        self.up2=stage(104,40)
        self.up1=stage(64,24)
        self.up0=stage(40,16)
        self.output=nn.Conv3d(16,3,1)
    def forward(self,x,z):
        def join(u,y):return torch.cat([F.interpolate(u,size=y.shape[-3:],mode='trilinear',align_corners=True),y],1)
        x=self.inp(x)
        g=geometry(z,x.shape[2],x.shape[-1])
        a=self.a(torch.cat([x,g.to(x.dtype)],dim=1))
        b=self.b(a)
        c=self.c(b)
        d=self.d(c)
        h=self.up2(join(d+self.deep(d),c))
        h=self.up1(join(h,b))
        return self.output(self.up0(join(h,a)))
def prepare(x):
    return torch.cat([(x[:,:1]-128.)/48.,x[:,1:]/127.5],1).contiguous(memory_format=torch.channels_last_3d)
def load(path,device='cuda'):
    m=Guide()
    with np.load(path,allow_pickle=False)as z:m.load_state_dict({k:torch.from_numpy(z[k])for k in z.files})
    return m.to(device,memory_format=torch.channels_last_3d).eval().requires_grad_(False)
@torch.inference_mode()
def predict(m,x,z,flips=((0,0,0),),amp=False):
    a=next(m.parameters()).device
    v=prepare(torch.as_tensor(x,device=a,dtype=torch.float32)[None])
    u=torch.as_tensor(z,device=a,dtype=torch.float32)[None]
    batch=[];guides=[];axes=[]
    for row,col,depth in flips:
        axis=[i+1 for i,f in enumerate([row,col,depth])if f]
        batch.append(v[0].flip(axis) if axis else v[0])
        h=u[0].clone()
        if col:h=h.flip(-1)
        if depth:h[1]*=-1
        guides.append(h)
        axes.append(axis)
    with torch.autocast(device_type=a.type,dtype=torch.bfloat16,enabled=amp):
        y=m(torch.stack(batch).contiguous(memory_format=torch.channels_last_3d),torch.stack(guides))
    probs=y.float().softmax(1)
    score=torch.stack([p.flip(ix)if ix else p for ix,p in zip(axes,probs)]).mean(0)
    return score.permute(1,2,3,0).contiguous().cpu().numpy()[:,:,8:-8]
