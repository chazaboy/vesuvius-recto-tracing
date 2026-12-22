"""Whole-component proposals with orthogonal interpolation checks, for 20-voxel TIFXYZ."""
import numpy as np
from scipy import ndimage as nd
from fair import enclosed,seed,quadvalid,geometry_check
from collision import reject_contacts
from patches import repair as previous

def crossing(x,valid,h,axis):
    # Two independent Hermite estimates. Only measured vertices supply slopes.
    if axis:x,valid,h=x.transpose(1,0,2),valid.T,h.T
    y,z=np.where(h)
    w=h.shape[1]
    idx=np.arange(w)
    l=np.maximum.accumulate(np.where(valid,idx,-1),1)[y,z]
    r=np.minimum.accumulate(np.where(valid,idx,w)[:,::-1],1)[:,::-1][y,z]
    if np.any((l<1)|(r>=w-1)|(r-l>14)):return None
    if not(valid[y,l-1]&valid[y,r+1]).all():return None
    a=x[y,l];b=x[y,r]
    u=a-x[y,l-1];v=x[y,r+1]-b
    span=(r-l)[:,None]
    t=(z-l)[:,None]/span
    model=a+(b-a)*t*t*(3-2*t)+span*t*(1-t)*((1-t)*u-t*v)
    if axis:
        model=model[np.lexsort((y,z))]
    return model

def proposal(x,valid,h,field):
    """Return positions, accepted mask and a geometry-only flag. Never infer a sheet ID."""
    if x.shape!=valid.shape+(3,) or h.shape!=valid.shape or not (h<=enclosed(valid)).all():raise ValueError('invalid enclosed hole mask')
    prior,accepted=previous(x,valid,h,field)
    labels,n=nd.label(h)
    result=x.copy();keep=np.zeros_like(valid);geom=keep.copy()
    for index,box in enumerate(nd.find_objects(labels),1):
        region=tuple(slice(max(0,s.start-5),min(m,s.stop+5))for s,m in zip(box,valid.shape))
        hole=labels[region]==index
        if hole.sum()>240:continue
        v=valid[region];g=x[region]
        p=crossing(g,v,hole,0);q=crossing(g,v,hole,1)
        if p is None or q is None:continue
        guided=bool(accepted[region][hole].all())
        if guided:b=prior[region].copy()
        else:
            if hole.sum()>49:continue
            b=seed(g,v,hole)
        # Agreement of the opposite-bank interpolants with a separate 2-D fit.
        # No fallback to a partial repair when any position disagrees.
        diff=np.maximum(np.linalg.norm(p-b[hole],axis=1),np.linalg.norm(q-b[hole],axis=1))
        if not np.isfinite(diff).all() or diff.max()>(6 if guided else 3.5):continue
        if not guided:
            # Remove the first measured ring, predict it from a second ring,
            # require a closed measured collar and an accurate back-test.
            ring=nd.binary_dilation(hole,np.ones((3,3)))&~hole
            if not v[ring].all() or not nd.binary_erosion(v|hole,np.ones((3,3)))[ring].all():continue
            masked=g.copy();masked[ring]=-1
            broad=seed(masked,v&~ring,hole|ring)
            if np.linalg.norm(broad[hole|ring]-b[hole|ring],axis=1).max()>3.5:continue
            if geometry_check(b,v,hole)[1]:continue
        result[region][hole]=b[hole]
        keep[region][hole]=True
        geom[region][hole]=not guided
    if keep.any():
        bad=keep&(geometry_check(result,valid,keep)[0]|reject_contacts(result,valid,keep)[0])
        if bad.any():keep&=~np.isin(labels,np.unique(labels[bad]))
    result[~keep]=x[~keep]
    return result,keep,geom&keep
