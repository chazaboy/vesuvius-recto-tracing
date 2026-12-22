"""Guide-conditioned prediction of recto depth. Only CT and an ordered four-point line at inference."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from io14 import ensure
import fixed14

MODES=('ct','density','direction')
INPUTS=16

def stage(i,o,stride=1):
    return nn.Sequential(nn.Conv3d(i,o,3,stride=stride,padding=1,bias=False),nn.GroupNorm(4,o),nn.SiLU(),
                         nn.Conv3d(o,o,3,padding=1,bias=False),nn.GroupNorm(4,o),nn.SiLU())
class Recto(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=stage(INPUTS,12)
        self.b=stage(12,20,2)
        self.c=stage(20,32,2)
        self.d=stage(32,48,2)
        self.core=stage(48,48)
        self.z2=stage(80,32)
        self.z1=stage(52,20)
        self.z0=stage(32,12)
        self.out=nn.Conv3d(12,1,1)
    def forward(self,a):
        def join(y,skip):
            return torch.cat([F.interpolate(y,size=skip.shape[-3:],mode='trilinear',align_corners=True),skip],1)
        a=self.inp(a)
        b=self.b(a)
        c=self.c(b)
        d=self.d(c)
        v=self.z2(join(self.core(d)+d,c))
        v=self.z1(join(v,b))
        v=self.z0(join(v,a))
        return self.out(v)[:,0,:,:,4:-4]
def load(file,device):
    model=Recto()
    with np.load(file,allow_pickle=False)as pack:model.load_state_dict({k:torch.from_numpy(pack[k])for k in pack.files})
    return model.to(device,memory_format=torch.channels_last_3d).eval().requires_grad_(False)

def depth_grid(device):return torch.arange(-64.,65.,2.,device=device)
def taps(device):return torch.arange(-72.,73.,device=device)
def uvw(pos,shape):
    return pos*pos.new_tensor([2./(d-1)for d in shape[::-1]])-1.
def sample(cubes,coords):
    """B x D x H x W uint8 inputs. Coordinates in x, y, z and in units of native voxels."""
    z=F.grid_sample(cubes[:,None].float(),uvw(coords,cubes.shape[-3:]),mode='bilinear',padding_mode='zeros',align_corners=True)[:,0]
    hi=coords.new_tensor([d-1 for d in cubes.shape[-3:][::-1]])
    support=((coords>=0.)&(coords<=hi)).all(-1)
    return torch.where(support,z,0.),support
def normalized(z,seen,augment):
    active=seen&(z>.5)
    sum_keep=lambda v:(active*v).sum((1,2,3),keepdim=True)
    n=active.sum((1,2,3),keepdim=True).clamp(min=1)
    delta=z-sum_keep(z)/n
    scale=(sum_keep(delta.square())/n).clamp_min(64.).sqrt()
    x=(delta/scale).clamp(-4.,4.)
    if augment:
        shape=(len(z),1,1,1)
        x=x*(.8+.4*torch.rand(shape,device=z.device))+.14*torch.randn(shape,device=z.device)
        x=x+.08*torch.randn_like(x)
    return torch.where(active,x,0.),active
def correlation(x,marks):
    # Use the local line as a reference intensity profile. A mean-subtracted
    # normal signature carries the sign of the physically sampled face.
    count,h,w,d=x.shape
    r=d//2
    rows=x[:,h//2,:,r-5:r+6]
    weight=.25+marks
    sig=(rows*weight[:,:,None]).sum(1)/weight.sum(1)[:,None]
    sig=F.normalize(sig-sig.mean(1,keepdim=True),dim=1,eps=.1)
    cc=F.conv3d(x[None],sig[:,None,None,None,:],padding=(0,0,5),groups=count)[0]
    mean=lambda u:F.avg_pool3d(u[:,None],(1,1,11),stride=1,padding=(0,0,5))[:,0]
    var=(mean(x.square())-mean(x).square()).clamp_min(.03)
    return cc/torch.sqrt(11.*var)
def axes(e,frame):
    # Project the six independent entries of p u u^T. The five direction
    # channels have zero isotropic component. Flip the frame with the chart.
    xx,yy,zz,xy,xz,yz=e.unbind(1)
    def project(i,j):
        a,b,c=[v[:,None,None,None]for v in frame[:,i].unbind(1)]
        p,q,r=[v[:,None,None,None]for v in frame[:,j].unbind(1)]
        return a*p*xx+b*q*yy+c*r*zz+(a*q+b*p)*xy+(c*p+a*r)*xz+(b*r+c*q)*yz
    a,b,c=[project(i,i)for i in range(3)]
    return torch.stack([xx+yy+zz,a-c,b-c,2*project(0,1),2*project(0,2),2*project(1,2)],1)
def fibers(field,q,b,n,inside,mode):
    xyz=q.clamp(0.,254.)*.5
    src=field.float()
    coded=torch.cat([src[:,:3]/255.,(src[:,3:]-128.)/254.],1)
    m=F.grid_sample(coded,uvw(xyz,field.shape[-3:]),mode='bilinear',align_corners=True)
    a=F.normalize(b[:,-1,0]-b[:,0,0],dim=1)
    t=F.normalize(b[:,0,-1]-b[:,0,0],dim=1)
    tensor=axes(m,torch.stack([a,t,n],1))*inside[:,None]
    if mode=='density':tensor[:,1:]=0
    return tensor

def features(cubes,b,n,marks,mode='ct',field=None,augment=False):
    """The external field contains only a separately inferred VILLA SD2 tensor, never surface labels."""
    ensure(mode in MODES,'Unknown CT input mode')
    B,H,W,_=b.shape
    q=b[:,:,:,None]+n[:,None,None,None,:]*taps(b.device)[:,None]
    z,support=sample(cubes,q)
    x,active=normalized(z,support,augment)
    v=x[...,::2]
    p=torch.cat([v[...,:1],x[...,1::2]],-1)
    r=torch.cat([x[...,1::2],v[...,-1:]],-1)
    profile=(p+2*v+r)*.25
    local=F.avg_pool3d(profile[:,None],(3,3,1),stride=1,padding=(1,1,0),count_include_pad=False)[:,0]
    cc=correlation(local,marks)
    seen=active[...,::2]
    distance=torch.arange(H,device=x.device)[None,:,None,None]-H//2
    depth=taps(x.device)[None,None,None,::2]
    line=(-distance.square().float()*.33).exp()
    anchor=line*(-depth.square()/12.).exp()
    coords=torch.broadcast_tensors(anchor,anchor*marks[:,None,:,None],(-depth.square()/240.).exp(),(distance.abs()/32).float(),profile)
    data=torch.stack([profile,(r-p)*.5,p+r-2*v,local,cc,seen.float(),*coords[:4]],1)
    if mode!='ct':
        ensure(field is not None and tuple(field.shape)==(B,6,128,128,128)and tuple(cubes.shape[1:])==(256,)*3,'SD2 requires registered 256-cubed CT blocks')
        aux=fibers(field,q[:,:,:,::2],b,n,support[...,::2],mode)
    else:aux=data.new_zeros((B,6,H,W,73))
    data=torch.cat([data,aux],dim=1)
    return data.contiguous(memory_format=torch.channels_last_3d),support[...,8:-8:2]

def assemble(plane,normal,points,device):
    rail=plane[len(plane)//2]
    keep=np.linalg.norm(rail[:,None,:]-points[None],axis=-1).min(1)<1.e-5
    ensure(keep.sum()==4,'Center-line registration error')
    return tuple(torch.as_tensor(a,dtype=torch.float32,device=device)[None]for a in (plane,normal,keep))
@torch.inference_mode()
def posterior(cubes,b,n,marks,model,mode='ct',field=None,views=4):
    flips=[(0,0,0),(1,1,0),(0,1,1),(1,0,1)]
    ensure(views in (1,2,4),'Unknown view count')
    # Reflection in the normal reverses the derivative, and changes two tensor
    # components. Merely flipping the volume without those signs is incorrect.
    x,ok=features(cubes,b,n,marks,mode,field)
    runs=[];rev=[]
    for row,col,z in flips[:views]:
        axes0=[u+2 for u,j in enumerate((row,col,z))if j]
        signs=torch.ones(INPUTS,device=x.device)
        if z:signs[1]=-1
        if col!=row:signs[13]=-1
        if row!=z:signs[14]=-1
        if col!=z:signs[15]=-1
        runs.append((x.flip(axes0)if axes0 else x)*signs[None,:,None,None,None])
        rev.append([a-1 for a in axes0])
    logits=model(torch.cat(runs).contiguous(memory_format=torch.channels_last_3d)).float()
    score=torch.stack([(v.flip(a)if a else v).masked_fill(~ok,-1.e4).softmax(-1)
                        for v,a in zip(logits.chunk(views),rev)]).mean(0)
    return score*ok
def decode(p,rule='peak'):
    ensure(rule in ('mean','peak','interval'),'Unknown ray decision')
    d=depth_grid(p.device)
    if rule=='mean':h=(p*d).sum(-1)
    else:
        r=F.avg_pool1d(p.reshape(-1,1,65),5,1,2).view_as(p)
        mode=d[(p if rule=='peak'else r).argmax(-1)]
        w=p*((d-mode[...,None]).abs()<=6.)
        h=(w*d).sum(-1)/w.sum(-1).clamp_min(1.e-7)
    confidence=(p*((d-h[...,None]).abs()<=4.)).sum(-1)
    return h.masked_fill(p.sum(-1)<.5,float('nan')),confidence
@torch.inference_mode()
def predict(ct,b,n,rail,model,mode='ct',field=None,rule='peak',views=4):
    device=next(model.parameters()).device
    vol=torch.as_tensor(np.ascontiguousarray(ct),device=device)[None]
    plane,axis,marks=assemble(b,n,rail,device)
    posterior0=posterior(vol,plane,axis,marks,model,mode,field,views)
    height,confidence=decode(posterior0,rule)
    heights=height[0].cpu().numpy()
    heights[len(b)//2,marks[0].bool().cpu().numpy()]=0.
    return heights,confidence[0].cpu().numpy()
