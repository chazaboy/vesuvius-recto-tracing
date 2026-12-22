"""Propose whole, internally enclosed gaps. Coordinates are native voxels."""
import numpy as np
from scipy import ndimage as nd
from fair import seed,tangents,geometry_check,enclosed,quadvalid
from collision import reject_contacts

def repair(x,v,h,field):
    if np.any(h & ~enclosed(v)) or np.any(v&h):
        raise ValueError("Only enclosed, unmeasured positions")
    oo=x.copy()
    hh,n=nd.label(h)
    keep=np.zeros_like(v)
    if not n:return oo,keep
    # Normal and broad supports are never derived from a second surface.
    base=seed(x,v,h)
    ring=nd.binary_dilation(h,np.ones((3,3)))&v&nd.binary_erosion(v|h)
    hidden=x.copy();hidden[ring]=-1
    broad=seed(hidden,v&~ring,h|ring)
    y,z=np.where(h)
    normal=tangents(base,y,z)[-1]
    profile=np.arange(-12,13,1,dtype=float)
    values=field.at(base[h][:,None,:]+normal[:,None,:]*profile[None,:,None])
    present=np.isfinite(values).all(1)
    values=np.nan_to_num(values,nan=0.)
    # Localise the closest evidence and downweight competing maxima.
    conf=values*np.exp(-profile**2/32.)
    pos=(conf*profile).sum(1)/np.maximum(conf.sum(1),.01)
    peak=values[:,8:17].max(1)
    second=np.max(values[:,[0,1,2,3,21,22,23,24]],axis=1)
    trust=peak*np.clip(1.-second*.7,.1,1.)*present
    target=np.zeros(v.shape); target[h]=np.clip(pos,-3,3)
    weight=np.zeros(v.shape);weight[h]=trust
    delta=target*weight
    kernel=np.array([[0,.25,0],[.25,0,.25],[0,.25,0]])
    # Measured neighbours stay fixed at zero.
    for _ in range(4):
        delta[h]=((target*weight+.55*nd.convolve(delta,kernel,mode='constant'))/(weight+.75))[h]
    oo[h]=(base[h]+normal*delta[h,None]).astype('f4')
    legal=geometry_check(oo,v,h)[0]
    error=np.linalg.norm(broad-base,axis=2)
    ctr=np.zeros(v.shape); ctr[h]=peak
    unobserved=np.zeros(v.shape,bool);unobserved[h]=~present
    for k,box in enumerate(nd.find_objects(hh),1):
        roi=tuple(slice(max(0,i.start-2),min(n,i.stop+2)) for i,n in zip(box,v.shape))
        q=hh[roi]==k; nn=q.sum()
        if nn>240 or legal[roi][q].any() or unobserved[roi][q].any():continue
        edge=nd.binary_dilation(q,np.ones((3,3)))&ring[roi]
        if edge.sum()<4: continue
        e=error[roi][edge]
        if np.percentile(e,95)>4 or e.max()>7 or error[roi][q].max()>5:continue
        # Require independent local support on both banks and reject smooth
        # continuations through large voids in the mask.
        yy,xx=np.where(edge)
        iy,ix=np.where(q)
        if not (yy.min()<iy.max() and yy.max()>iy.min() and xx.min()<ix.max() and xx.max()>ix.min()):continue
        density=ctr[roi][q]
        if density.mean()<.40 or weight[roi][q].mean()<.26 or np.mean(density<.1)>.35:continue
        weak=q&(ctr[roi]<.15)
        if nd.distance_transform_edt(weak).max()>1.5:continue
        if not (quadvalid(v[roi]|q)&~quadvalid(v[roi])).any():continue
        keep[roi][q]=True
    # An output must lie on at least one face and never crowd a separate face.
    while keep.any():
        q=quadvalid(v|keep)
        support=np.zeros_like(v)
        for i in (0,1):
            for j in (0,1):
                support[i:i+q.shape[0],j:j+q.shape[1]] |= q
        bad=keep&(~support|geometry_check(oo,v,keep)[0]|reject_contacts(oo,v,keep)[0])
        if not bad.any():break
        keep&=~np.isin(hh,np.unique(hh[bad]))
    oo[~keep]=x[~keep]
    return oo,keep

def apply(x,yx,before,after,reverse=False):
    """Guarded forward/reverse sparse edit with exact before-value checks."""
    if reverse: before,after=after,before
    yx=np.asarray(yx)
    if yx.ndim!=2 or yx.shape[1]!=2 or yx.dtype.kind not in 'iu' or np.any(yx<0) or np.any(yx>=x.shape[:2]) or len(np.unique(yx,axis=0))!=len(yx): raise ValueError('invalid coordinates')
    idx=tuple(yx.T)
    if not np.array_equal(x[idx],before) or not np.isfinite(after).all() or after.shape!=before.shape: raise ValueError('stale or malformed edit')
    out=x.copy();out[idx]=after
    return out
