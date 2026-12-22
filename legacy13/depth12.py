"""One direction per call. Destructive clipping or invented measurements are forbidden."""
import numpy as np
from mask_normalize import normalize
from baseline12 import views

class Preview:
    def __init__(self,reader,arm):
        self.reader=reader
        self.arm=arm
        self.calls=0

    @staticmethod
    def tiles(a,arm):
        if a.ndim!=3 or a.dtype!=np.uint8 or len(a)%2!=1:raise ValueError('odd native ZYX uint8 expected')
        z=len(a)//2
        if arm=='rc11' and z>=8:return [(a[z-8:z+9],0)]
        if arm=='rc12' and z>=9:
            return [(a[z-8+i:z+9+i],int(i!=0))for i in (-1,0,1)]
        if arm not in ('D3o','D6','D6_v2'):raise ValueError('arm or z support')
        return [(b,0) for b in views(a,arm,native=True,out_z=17)]

    def __call__(self,a,valid=None,both=False):
        if valid is not None:
            if valid.shape!=a.shape[1:] or valid.dtype!=bool:raise ValueError('mask mismatch')
            if not valid.any():return np.zeros(((2,)if both else ())+valid.shape,'f4')
            a=np.where(valid[None],np.maximum(a,1),np.uint8(0))
        inputs=self.tiles(a,self.arm)
        out=[]
        for b,turn in inputs:
            if turn:b=np.ascontiguousarray(np.rot90(b,1,(1,2)))
            if valid is not None:
                v=np.rot90(valid) if turn else valid
                b=np.where(v[None],np.maximum(b,1),np.uint8(0))
                f=normalize(b)
                r=np.stack([self.reader.forward_normalized(x) for x in ((f,f[::-1]) if both else (f,))])
            else:
                from inkrefresh.continuous import _normal
                f=_normal(b)
                r=np.stack([self.reader.forward_normalized(x)for x in ((f,f[::-1])if both else(f,))])
            self.calls+=len(r)
            out.append(np.rot90(r,-1,(1,2))if turn else r)
        mean=np.mean(out,axis=0,dtype='f4')
        if valid is not None:mean[:,~valid]=0
        return mean if both else mean[0]
