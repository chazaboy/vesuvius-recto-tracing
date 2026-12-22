"""Independent bilateral SD2 fiber evidence for 256³ CT. Keep the density-only comparison."""
import math,itertools
import numpy as np
import torch
import torch.nn.functional as F
import guidenet,span14,sheet
from io14 import ensure
from tracking import local_peak

VARIANTS=('ct','presence','axis')
@torch.inference_mode()
def field(ct,provider):
    """A 2-voxel lattice, CT sample centers 0,2,...254. Unsigned moments commute with axis reversal."""
    ensure(ct.shape==(256,)*3 and ct.dtype==np.uint8,'Provide a complete 256-cubed uint8 scan')
    net,decode=provider
    device=next(net.parameters()).device
    dtype=torch.float32
    out=torch.zeros((6,128,128,128),device=device,dtype=dtype)
    den=torch.zeros_like(out[0])
    coord=torch.arange(0,128,2,device=device)
    w=torch.minimum(coord+1,128-coord).clamp(max=24).float()/24
    weight=w[:,None,None]*w[None,:,None]*w[None,None,:]
    raw=torch.from_numpy(ct.copy()).to(device=device,dtype=dtype)
    for start in itertools.product((0,64,128),repeat=3):
        sub=raw[tuple(slice(s,s+128)for s in start)].contiguous()
        mu=sub.mean(dtype=torch.float64)
        a=sub-mu.to(dtype=dtype)
        a=a/torch.sqrt(a.square().mean(dtype=torch.float64)).clamp(min=1.e-6).to(dtype)
        with torch.autocast('cuda',enabled=device.type=='cuda',dtype=torch.bfloat16):
            vals=net(a[None,None])[0,:,::2,::2,::2].float().sigmoid()
        u=decode(vals[:6].movedim(0,-1).contiguous())
        p=vals[6]*weight
        x,y,z=u.unbind(-1)
        # Six independent entries of p*u*u^T, in XYZ coordinates.
        mat=torch.stack((x*x,y*y,z*z,x*y,x*z,y*z))
        loc=tuple(slice(q//2,q//2+64)for q in start)
        out[(slice(None),*loc)]+=mat*p
        den[loc]+=weight
    out/=den.clamp(min=1.e-10)
    ensure(torch.isfinite(out).all().item()and den.min().item()>0,'Missing axial estimates')
    # Use the same compact representation during training and inference.
    out[:3]=torch.clamp((out[:3]*255.).round(),0,255)
    out[3:]=torch.clamp((out[3:]*254.).round()+128.,0,255)
    return out.to(torch.uint8)

def unpack(y):
    out=y.to(torch.float32,copy=True)
    out[:3]/=255.
    out[3:].sub_(128.).div_(254.)
    return out
def features(bank,q,z,block):
    """Sample only at the coarser transverse and guide positions, expand to image spacing later.
    bank is [1,6,128*N,128,128]. q is [B,R,C,K,3] in native XYZ, without origin.
    """
    B,R,C,K,_=q.shape
    inside=(q.amin(-1)>=0)&(q.amax(-1)<=255)
    q=q.clamp(0.,254.)*.5
    q[...,2]+=128.*block[:,None,None,None]
    scale=q.new_tensor([2./127.,2./127.,2./(bank.shape[2]-1)])
    grid=q*scale-1
    y=F.grid_sample(bank,grid.reshape(1,B*R,C,K,3),mode='bilinear',align_corners=True)
    m=y.reshape(6,B,R,C,K).permute(1,0,2,3,4)*inside[:,None]
    return project(m,z)
def project(m,z):
    B,_,R,C,K=m.shape
    p=m[:,:3].sum(1)
    # Use the observed ridge, across ±4 native voxels either side of the guide.
    # References are on opposing depth flanks. Each is normalized by its mass.
    t=m[:,:,R//2-2:R//2+3,:,K//2-20:K//2+21].mean(2)
    depth=torch.arange(-20.,21.,device=m.device)[None,None]-z[:,1,:,None]
    def axis(d):
        w=(-.5*((depth-d)/3.)**2).exp()
        r=(t*w[:,None]).sum((-2,-1))
        return r/r[:,:3].sum(-1,keepdim=True).clamp(min=.04*w.sum((-2,-1))[:,None])
    delta=axis(5.)-axis(-5.)
    # The trace of the symmetric tensor product doubles off-diagonal terms.
    delta=delta*delta.new_tensor([1.,1.,1.,2.,2.,2.])
    align=(m*delta[:,:,None,None,None]).sum(1)
    align=torch.minimum(p,torch.maximum(-p,align))
    return torch.stack([p,align],1)
def expand(t):
    size=(2*t.shape[2]-1,2*t.shape[3]-1,t.shape[4])
    return F.interpolate(t,size=size,mode='trilinear',align_corners=True)
def assemble(base,t,kind):
    if kind=='ct':return base
    p=t[:,0];q=t[:,1]if kind=='axis'else torch.zeros_like(p)
    v=base.clone()
    v[:,1]=2.*(p-q)
    v[:,2]=2.*(p+q)
    return v
def votes(model,x,z):
    inputs=[];conditioning=[];axes=[]
    for row,col,depth in sheet.MIRRORS:
        flips=[i+1 for i,v in enumerate((row,col,depth))if v]
        q=x[0].flip(flips)if flips else x[0]
        t=z[0].clone()
        if col:t=t.flip(-1)
        if depth:
            q=q[[0,2,1]]
            t[1]*=-1
        inputs.append(q);conditioning.append(t);axes.append(flips)
    score=model(torch.stack(inputs).contiguous(memory_format=torch.channels_last_3d),torch.stack(conditioning))
    y=score.float().softmax(1)
    avg=torch.stack([p.flip(a)if a else p for a,p in zip(axes,y)]).mean(0)
    return avg.permute(1,2,3,0).contiguous()[:,:,8:-8].cpu().numpy()
@torch.inference_mode()
def predict(ct,b,n,rail,model,bank,kind='axis',fused=False):
    ensure(kind in VARIANTS,'Unknown side-information mode')
    device=next(model.parameters()).device
    if fused:
        import rapid14 as fast
        v,ok=fast.sample(ct,b,n,72)
        guide=fast._markers(v,b,n,rail)
        a=torch.zeros((1,3,*v.shape),device=device)
        a[0,0]=(torch.as_tensor(v,device=device,dtype=torch.float32)-128.)/48.
    else:
        v,guide,ok=span14.sampling(ct,b,n,rail)
        a=guidenet.prepare(torch.as_tensor(v,device=device,dtype=torch.float32)[None])
    z=torch.as_tensor(guide,device=device,dtype=torch.float32)[None]
    if kind!='ct':
        ensure(tuple(bank.shape)==(1,6,128,128,128),'Wrong SD2 lattice')
        q=b[:,:,None]+np.arange(-72.,73.)[:,None]*n
        xyz=torch.as_tensor(q,device=device,dtype=torch.float32)[None]
        t=features(bank,xyz,z,torch.zeros(1,device=device,dtype=torch.long))
        a=assemble(a,expand(t),kind)
    p=votes(model,a,z)
    ensure(np.isfinite(p).all(),'Nonfinite prediction')
    h=local_peak(np.where(ok,sheet.utility(p,2.),-100.),guide[1])
    h=np.where(ok.any(-1),h,np.nan)
    p[~ok]=0
    return h,p
