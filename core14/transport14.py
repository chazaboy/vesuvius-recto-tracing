"""Follow the dominant CT tangent on each transverse section before a second depth pass."""
from scipy import ndimage as nd
import numpy as np
import torch
import fixed14,recto14 as net
from io14 import ensure
def drift(x,support):
    """Axes are transverse row at pitch two, along-guide column and native depth."""
    ensure(x.ndim==3 and x.shape[::2]==(65,145)and x.shape==support.shape,'Expected registered CT profiles')
    weight=nd.gaussian_filter(support.astype('f4'),(.7,.45,1.4))
    s=nd.gaussian_filter(np.where(support,x,0.).astype('f4'),(.7,.45,1.4))/np.maximum(weight,1.e-6)
    live=(weight>.995)&support
    r,z=np.gradient(s,2.,1.,axis=(0,2))
    def energy(p):return nd.gaussian_filter(np.where(live,p,0.),(3.,2.2,7.))
    a,b,c=energy(r*r),energy(r*z),energy(z*z)
    # Ratio of transverse to depth components of the dominant gradient,
    # regularized close to equal eigenvalues and when there is little CT signal.
    diff=c-a
    gap=np.hypot(diff,2.*b)
    slope=np.clip(-2.*b/np.maximum(gap+diff+.03*(a+c)+.1,.1),-1.,1.)
    slope*=np.clip(2.*gap/(a+c+.1),0.,1.)
    h=np.zeros(x.shape[:2],'f4')
    col=np.arange(x.shape[1])
    def at(j,v):
        u=(v+72.).clip(0.,143.)
        i=u.astype(int)
        return (1.-u+i)*slope[j,col,i]+(u-i)*slope[j,col,i+1]
    for m in [1,-1]:
        for j in range(32,32+32*m,m):
            v=h[j]
            x0=at(j,v)
            x1=at(j+m,v+2*m*x0)
            h[j+m]=nd.gaussian_filter1d(v+m*(x0+x1),.52,mode='nearest')
    return h
def tests():
    r,k,d=np.indices((65,21,145),dtype='f4')
    stats=[]
    for t in [-.67,-.24,0.,.37,.72]:
        p=(d-72.-t*2*(r-32.))
        z=115.+51.*np.cos(p*.33)+11.*np.sin(p*.57+.03*k)
        true=t*2*(r[...,0]-32)
        active=np.ones_like(z,bool)
        h=drift(z,active)
        flip=drift(z[::-1,::-1,::-1],active)
        f=float(abs(h+flip[::-1,::-1]).max())
        e=float(abs(h-true).max())
        ensure(e<4. and f<.01 and not h[32].any(),'Tangent sign, scale or reflection')
        stats.append([t,e,f])
    ensure(not drift(z,np.zeros_like(active)).any(),'No CT support')
    return stats
@torch.inference_mode()
def trial(ct,rail,model):
    dev=next(model.parameters()).device
    b,n=fixed14.plane(ct,rail)
    base,axis,marks=net.assemble(b,n,rail,dev)
    vol=torch.as_tensor(np.ascontiguousarray(ct),device=dev)[None]
    z,valid=net.sample(vol,base[...,None,:]+axis[:,None,None,None,:]*net.taps(dev)[:,None])
    offset=drift(z[0].cpu().numpy(),valid[0].cpu().numpy())
    def estimate(g):
        p=net.posterior(vol,g,axis,marks,model)
        out=net.decode(p,'mean')[0][0].cpu().numpy()
        out[32,marks[0].bool().cpu().numpy()]=0
        return out
    plain=estimate(base)
    tilted=base+torch.as_tensor(offset,device=dev)[None,:,:,None]*axis[:,None,None]
    alt=estimate(tilted)+offset
    alt=np.where(np.isfinite(alt),alt,plain)
    alpha=np.clip(np.abs(offset)/24.,0.,1.)
    return b,n,dict(primary=plain,flow=offset,follow=alt,blend=(alt+plain)*.5,adapt=plain+(alt-plain)*alpha)
