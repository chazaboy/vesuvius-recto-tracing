"""Recover missed material while locking uncertain layer contacts and all seeds."""
import numpy as np
from scipy import ndimage as nd
from resettle import sample,shift
def settle(mesh,profile,*,contact=.12,limit=3.,strength=1.):
    n,v,f=profile
    base=shift(mesh,profile,limit=limit,retain=True)
    a=f.shape[2]//2
    risk=np.ones(v.shape,'f4')
    risk[v]=f[2,:,a-2:a+3].max(-1)
    caution=nd.maximum_filter(risk,(3,3))
    scale=np.clip(2.*(1.-caution/contact),0.,1.)*strength
    guarded=mesh+(base-mesh)*scale[...,None]
    # Limit displacement of each immediate edge, not just movement along the normal.
    for _ in range(3):
        diff=guarded-mesh;diff[~v]=0
        speed=np.zeros_like(scale)
        for k in [0,1]:
            lens=np.linalg.norm(np.diff(diff,axis=k),axis=-1)
            s0=[slice(None)]*2;s1=s0.copy();s0[k]=slice(0,-1);s1[k]=slice(1,None)
            for s in (s0,s1):
                b=speed[tuple(s)]
                np.maximum(b,lens,out=b)
        guarded=mesh+diff/np.maximum(1.,speed/.85)[...,None]
    return guarded
