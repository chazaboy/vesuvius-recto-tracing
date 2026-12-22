import numpy as np
from scipy import ndimage as nd
def local_peak(energy,seed,repair=6):
    idx=energy.argmax(-1)
    if repair:
        hood=nd.median_filter(idx,3,mode='nearest')
        diff=abs(idx-hood)>repair
        if diff.any():
            ok=abs(np.arange(energy.shape[-1])-hood[diff,None])<=repair//2
            best=np.where(ok,energy[diff],-np.inf)
            idx[diff]=np.where(best.max(-1)>-95,best.argmax(-1),idx[diff])
    def at(k):return np.take_along_axis(energy,k[...,None],axis=-1)[...,0]
    m=at(idx);a=at(np.maximum(idx-1,0));b=at(np.minimum(idx+1,energy.shape[-1]-1))
    cur=2*m-a-b
    delta=.5*(b-a)/np.maximum(cur,1e-5)
    valid=(idx>0)&(idx<energy.shape[-1]-1)&(m>=a)&(m>=b)&(cur>1e-5)
    h=idx.astype(float)+np.where(valid,np.clip(delta,-.48,.48),0)-energy.shape[-1]//2
    h[len(h)//2]=seed
    return h
