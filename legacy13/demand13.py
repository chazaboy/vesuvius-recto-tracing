"""Deterministic depth selection for a single view. No labels, training or cross-window state."""
import numpy as np
from fast12 import fast_views
from mask_normalize import normalize
from inkrefresh.continuous import _normal

def active(scores,mask=None):
    s=np.asarray(scores)
    if s.ndim not in (2,3) or min(s.shape[-2:])<=48 or not np.isfinite(s).all():
        raise ValueError('invalid scores')
    if s.ndim==3:s=s.max(0)
    if mask is not None and (mask.dtype!=bool or mask.shape!=s.shape):raise ValueError('unregistered mask')
    cut=np.s_[24:-24,24:-24]
    x=s[cut]
    if mask is not None:x=x[mask[cut]]
    z=204 if x.dtype==np.uint8 else .8
    hits=int((x>z).sum())
    return bool(x.size>=4096 and hits*100>=x.size),int(x.size),hits

class DemandReader:
    def __init__(self,reader,mode='rc13'):
        self.reader=reader
        if mode not in ('rc11','rc12','D3o','D6_v2','rc13'):raise ValueError('unknown mode')
        self.mode=mode;self.calls=0;self.windows=0;self.fired=0
        self.trace=[]
    def __call__(self,a,valid=None,both=False):
        if a.ndim!=3 or len(a)not in (21,25) or a.dtype!=np.uint8: raise ValueError('expected native 21 or 25 planes')
        if valid is not None:
            if valid.dtype!=bool or a.shape[1:]!=valid.shape:raise ValueError('mask')
            if not valid.any():return np.zeros(((2,)if both else())+valid.shape,'f4')
            a=np.where(valid[None],np.maximum(a,1),np.uint8(0))
        def infer(x,rotate=False):
            if valid is not None:x=np.where(valid[None],np.maximum(x,1),np.uint8(0))
            if rotate:x=np.ascontiguousarray(np.rot90(x,1,(1,2)))
            f=_normal(x)if valid is None else normalize(x)
            y=np.stack([self.reader.forward_normalized(x) for x in ((f,f[::-1])if both else (f,))])
            self.calls+=len(y)
            if rotate:y=np.rot90(y,-1,(1,2))
            return y
        z=len(a)//2
        center=infer(a[z-8:z+9])
        want,n,h=active(center,valid)
        self.windows+=1
        fire=self.mode=='D6_v2'or(self.mode=='rc13'and want)
        if fire:
            inputs=fast_views(a,'D6_v2')
            if not np.array_equal(inputs[1],a[z-8:z+9]):raise ValueError('center mismatch')
            emitted=[center if i==1 else infer(t)for i,t in enumerate(inputs)]
            result=np.mean(emitted,axis=0,dtype='f4')
            self.fired+=1
        elif self.mode in ('D3o','rc12'):
            result=np.mean([infer(a[z-9:z+8],self.mode=='rc12'),center,infer(a[z-7:z+10],self.mode=='rc12')],axis=0,dtype='f4')
        else:result=center
        self.trace.append([fire,n,h])
        if valid is not None:result[:,~valid]=0
        return result if both else result[0]
