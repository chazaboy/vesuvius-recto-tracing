"""One resident native CT cube for a full three-pass sheet. No cache shared across regions."""
import numpy as np
import torch
import bent14,recto14
from io14 import ensure

class Resident:
    """Keep the *same* crop-relative sampling coordinates on every advance.

    The origin and shape in grid_sample affect rounding. Slicing an already uploaded
    cube by the same bounds keeps those quantities intact. Use a fresh instance for
    every grow call, even if a caller recycles a NumPy buffer for the next crop.
    """
    def __init__(self, volume, model, precision):
        self.net=model.net
        self.device=model.device
        ensure(self.device.type=='cuda' and precision in ('single','mixed'),'A CUDA model is required')
        ensure(isinstance(volume,np.ndarray) and volume.dtype==np.uint8 and volume.ndim==3 and
               0<volume.size<=512**3,'Use one complete CT crop of at most 512 cubed voxels')
        self.source=volume
        self.cube=torch.as_tensor(np.ascontiguousarray(volume),device=self.device).float()
        self.precision=precision
        self.axis=torch.arange(-64.,65.,2.,device=self.device)[:,None,None,None]
        self.depth=recto14.taps(self.device)[:,None]
        self.count=0
        self.sampled=0
    def scan(self,p,d,n):
        parts=[];masks=[]
        high=np.asarray(self.source.shape[::-1])-1
        for j in range(0,len(p),128):
            sl=slice(j,j+128)
            u=p[sl];t=d[sl];w=n[sl]
            radius=64*abs(t)+72*abs(w)
            lo=np.maximum(0,np.floor((u-radius).min(0)).astype(int)-1)
            hi=np.minimum(high,np.ceil((u+radius).max(0)).astype(int)+1)
            ensure(((hi-lo)>1).all(),'No local samples')
            sub=self.cube[tuple(slice(a,b+1)for a,b in zip(lo[::-1],hi[::-1]))]
            self.sampled+=sub.numel()
            a,b,c=torch.as_tensor(np.stack((u-lo,t,w)).astype('f4'),device=self.device).unbind()
            q=a[None,:,None]+self.axis*b[None,:,None]
            q=q+self.depth*c[None,:,None]
            fields,ok=recto14.sample(sub[None],q[None])
            parts.append(fields[0]);masks.append(ok[0])
        return torch.cat(parts,1),torch.cat(masks,1)
    @torch.inference_mode()
    def response(self,ct,p,d,n,ok,cover,initialize,step,half):
        ensure(ct is self.source and cover is None and not half,'A single fully measured source is required')
        x,support=self.scan(p,d,n)
        width=len(p)
        order=list(range(0,width-24,step))
        ensure(len(order) and (width-25)%8==0 and step%8==0,'Inconsistent column count')
        if order[-1]!=width-25:order.append(width-25)
        support&=torch.as_tensor(ok,device=self.device)[None,:,None]
        x=torch.where(support,x,0.)
        h=torch.zeros((25,width,65),device=self.device)
        t=torch.arange(25,device=self.device)
        weight=torch.minimum(t+1,25-t).clamp_max(8)
        for start in range(0,len(order),6):
            cols=order[start:start+6]
            def batch(a):return torch.stack([a[:,j:j+25]for j in cols])
            q=bent14.estimate(batch(x),batch(support),self.net,self.precision=='mixed')
            for k,v in zip(cols,q,strict=True):h[:,k:k+25]+=v[20:-20]*weight[None,:,None]
        h=h/h.sum(-1,keepdim=True).clamp_min(1.e-7)
        y=recto14.decode(h,'mean')[0].nan_to_num(0.)
        if initialize:y[12,::8]=0.
        self.count+=1
        return y.cpu().numpy().astype(float),len(order)*4
    def receipt(self):
        return dict(precision=self.precision,advances=self.count,source_bytes=self.cube.numel(),
                    transient_ct_bytes_comparison=self.sampled,resident_bytes=4*self.cube.numel())
