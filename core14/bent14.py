"""Apply the four-mark recto weights to a local surface frame made from CT alone."""
import numpy as np
import torch
from torch.nn import functional as F
import recto14 as model
from io14 import ensure
from front14 import norm
def scan(ct,guide,d,n,device,support=None):
    """Sample a moving frame in small consecutive segments. Absent context is explicitly masked."""
    parts=[];see=[]
    high=np.asarray(ct.shape[::-1])-1
    for j in range(0,len(guide),128):
        sl=slice(j,j+128)
        p=guide[sl];t=d[sl];u=n[sl]
        radius=64*abs(t)+72*abs(u)
        a=np.maximum(0,np.floor((p-radius).min(0)).astype(int)-1)
        b=np.minimum(high,np.ceil((p+radius).max(0)).astype(int)+1)
        ensure(((b-a)>1).all(),'No local samples')
        # The crop contains all eight neighbors of every available sample.
        ct0=np.ascontiguousarray(ct[tuple(slice(i,k+1)for i,k in zip(a[::-1],b[::-1]))])
        get=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
        q=get(p-a)[None,:,None]+torch.arange(-64.,65.,2.,device=device)[:,None,None,None]*get(t)[None,:,None]
        q=q+model.taps(device)[:,None]*get(u)[None,:,None]
        v,ok=model.sample(get(ct0)[None],q[None])
        if support is not None:
            # Reject any missing interpolation corner including chunk boundaries.
            base=torch.floor(q+get(a)).long().flip(-1)
            cover=torch.as_tensor(support,dtype=torch.bool,device=device)
            keep=ok[0]
            for k in np.ndindex(2,2,2):
                ij=(base+base.new_tensor(k)).div(128,rounding_mode='floor')
                ij=torch.minimum(ij.clamp_min(0),ij.new_tensor(support.shape)-1)
                keep&=cover[ij[...,0],ij[...,1],ij[...,2]]
            v=torch.where(ok,v,0.)
        parts.append(v[0]);see.append(ok[0])
    return torch.cat(parts,1),torch.cat(see,1)
def arrays(z,ok,marks):
    # The frozen model takes the same raw CT features in both frames.
    B,H,W,_=z.shape
    x,active=model.normalized(z,ok,False)
    v=x[...,::2]
    p=torch.cat([v[...,:1],x[...,1::2]],-1)
    r=torch.cat([x[...,1::2],v[...,-1:]],-1)
    profile=(p+2*v+r)*.25
    loc=F.avg_pool3d(profile[:,None],(3,3,1),stride=1,padding=(1,1,0),count_include_pad=False)[:,0]
    cc=model.correlation(loc,marks)
    seen=active[...,::2]
    dist=torch.arange(H,device=z.device)[None,:,None,None]-H//2
    depth=model.taps(z.device)[None,None,None,::2]
    anchor=(-dist.square().float()*.33).exp()*(-depth.square()/12.).exp()
    coords=torch.broadcast_tensors(anchor,anchor*marks[:,None,:,None],(-depth.square()/240.).exp(),(dist.abs()/32).float(),profile)
    f=torch.stack([profile,(r-p)*.5,p+r-2*v,loc,cc,seen.float(),*coords[:4]],1)
    return torch.cat([f,f.new_zeros((B,6,H,W,73))],1).contiguous(memory_format=torch.channels_last_3d),ok[...,8:-8:2]
def estimate(z,ok,net,half=False):
    marks=torch.zeros((len(z),25),device=z.device)
    marks[:,::8]=1.
    tensor,support=arrays(z,ok,marks)
    group=[];undo=[]
    for arc,col,rev in ((0,0,0),(1,1,0),(0,1,1),(1,0,1)):
        flip=[k+2 for k,i in enumerate((arc,col,rev))if i]
        v=tensor.flip(flip)if flip else tensor
        if rev:v[:,1].neg_()
        group.append(v);undo.append([k-1 for k in flip])
    with torch.autocast(device_type=z.device.type,dtype=torch.float16,enabled=half and z.is_cuda):
        q=net(torch.cat(group).contiguous(memory_format=torch.channels_last_3d)).float()
    scores=torch.stack([v.flip(d).masked_fill(~support,-1.e4).softmax(-1)
              for v,d in zip(q.chunk(4),undo)]).mean(0)*support
    return scores
class LocalModel:
    def __init__(self,net):
        self.net=net
        self.device=next(net.parameters()).device
    @torch.inference_mode()
    def response(self,ct,p,d,n,ok,cover,initialize,step,half):
        x,measured=scan(ct,p,d,n,self.device,cover)
        m=len(p);order=list(range(0,m-24,step))
        if order[-1]!=m-25:order.append(m-25)
        ensure(all(t%8==0 for t in order),'Start on marked columns')
        inside=torch.as_tensor(ok,device=x.device)
        measured&=inside[None,:,None]
        x=torch.where(measured,x,0.)
        h=torch.zeros((25,m,65),device=x.device)
        u=torch.arange(25,device=x.device)
        weight=torch.minimum(u+1,25-u).clamp_max(8)
        for pos in range(0,len(order),6):
            cols=order[pos:pos+6]
            get=lambda q:torch.stack([q[:,j:j+25]for j in cols])
            scores=estimate(get(x),get(measured),self.net,half)
            for j,a in zip(cols,scores):h[:,j:j+25]+=a[20:-20]*weight[None,:,None]
        h=h/h.sum(-1,keepdim=True).clamp_min(1.e-7)
        y=model.decode(h,'mean')[0].nan_to_num(0.)
        if initialize:y[12,::8]=0.
        return y.cpu().numpy().astype(float),len(order)*4
