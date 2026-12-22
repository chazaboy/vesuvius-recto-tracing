"""Select already scheduled model batches for exact review of requested pixels."""
import numpy as np
from .io import need

def native_profiles(volume,mask):
    """Prepare a 21-layer stack on a native, unscaled, unpadded chart.

    For the specific 25-layer recipe in which zero is reserved for the
    unmeasured background and a valid zero maps to one. Never use this to
    change measured intensities for a different sampling convention.
    """
    need(isinstance(volume,np.ndarray) and volume.dtype==np.uint8 and volume.ndim==3
         and volume.shape[0]==25 and isinstance(mask,np.ndarray)
         and mask.shape==volume.shape[1:] and mask.dtype==bool,"Expected 25 native planes and a mask")
    out=np.zeros((21,*mask.shape),dtype=np.uint8)
    np.maximum(volume[2:23],1,out=out,where=mask[None])
    return out

def requested(shape,boxes,valid=None):
    """Turn half-open (x0,y0,x1,y1) boxes in chart pixels into a union."""
    h,w=shape
    out=np.zeros(shape,bool)
    for rect in boxes:
        need(len(rect)==4 and all(type(k) is int or isinstance(k,np.integer) for k in rect),"Expected four integer bounds")
        l,t,r,b=map(int,rect)
        need(0<=l<r<=w and 0<=t<b<=h,"Invalid review box")
        out[t:b,l:r]=True
    if valid is not None:
        need(valid.dtype==bool and valid.shape==shape,"Expected a matching Boolean measurement mask")
        out&=valid
    return out

def batches(origins,edge,target,batch_size):
    """Keep whole original batches and window order, including near the image edge.

    Origins are (x,y). The reader must be deterministic on its batch. Each
    output must be a weighted combination at the same pixels in each tile.
    No speedup is assumed for a reader with global spatial dependencies.
    """
    need(target.dtype==bool and target.ndim==2 and type(edge) is int and edge>0 and
         type(batch_size) is int and batch_size>0,"Invalid batch parameters")
    h,w=target.shape
    keep=[]
    for j in range(0,len(origins),batch_size):
        use=False
        for x,y in origins[j:j+batch_size]:
            need(all(type(v) is int or isinstance(v,np.integer) for v in (x,y))
                 and 0<=x<=w-edge and 0<=y<=h-edge,"Out-of-bounds tile")
            x,y=int(x),int(y)
            if target[y:y+edge,x:x+edge].any():use=True
        if use:keep.append(tuple(range(j,min(len(origins),j+batch_size))))
    return keep
