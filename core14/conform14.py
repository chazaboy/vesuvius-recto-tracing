"""Densify a repaired patch without discarding its two-dimensional support."""
import numpy as np
from scipy import ndimage as nd
from io14 import ensure
from refine14 import grid,extract,verify
from normalfield import place
from fastfield import estimates
import stability14
from relax import quality
def dense(g):
    """Interpolating cubic spline through every knot, including the measured boundary."""
    ensure(g.shape==(13,13,3)and np.isfinite(g).all(),'Use a complete 13 x 13 patch')
    pad=np.pad(g.astype('f8'),((2,2),(2,2),(0,0)),mode='reflect',reflect_type='odd')
    ij=np.mgrid[0:121,0:121]*.1+2.
    a=np.stack([nd.map_coordinates(k,ij,order=3,mode='nearest')for k in pad.transpose(2,0,1)],-1)
    a[::10,::10]=g
    return a
def reconstruct(data,model,b,h,*,method='field'):
    """20-voxel input, 2-voxel output. The initial proposal b must include all inferred nodes."""
    ensure(h.dtype==bool and h.shape==(13,13) and h.any()and nd.label(h)[1]==1,'One 13 x 13 patch with a single gap is required')
    ensure(b.shape==(13,13,3)and np.isfinite(b).all()and (b>=0).all(),'Fill every coarse node first')
    ensure(method in ('field','knots','cubic'),'Unknown reconstruction')
    ensure(np.max(abs(np.argwhere(h)-6))<=4,'Gap outside central 9 x 9 nodes')
    base=dense(b)
    v=~h
    scale,curvature=stability14.influence(b,v,h,20.)
    details=dict(rule=method,roughness=curvature,changed=0,stable=True,applied=False)
    measured=np.zeros((121,121),bool)
    if method=='cubic'or scale.max()<.0001:return base,b,measured,details
    work=grid(b,v,h,20.)
    images,m=extract(*data,work)
    ensure(m.any(),'No CT support around gap')
    avg,sd=next(estimates(model,[(work,images,m,h)],16))
    z=nd.gaussian_filter(avg,1.6)
    prop,found=place(b,h,work,z,m)
    if not verify(prop,v,h,20.):
        details.update(stable=False)
        return base,b,measured,details
    knots,log=stability14.blend(b,v,h,20.,prop,verify)
    details.update(stable=log['geometry'],changed=log['changed'],observed=int(found.sum()),applied=True)
    answer=dense(knots)
    if not log['geometry']or method=='knots':return answer,knots,measured,details
    # Reuse the same 31-plane CT field, taper to the edge, and project updates
    # back to the affine subspace of grids that agree with *all* corrected knots.
    ij=np.mgrid[0:121,0:121]*.5-5
    safe=nd.map_coordinates(m.astype('f4'),ij,order=1,prefilter=False)>.9999
    def up(x):return nd.map_coordinates(x,ij,order=1,prefilter=False)
    measured=safe
    ramp=np.clip(np.minimum(ij,50.-ij).min(0)/5.,0.,1.)
    centers=np.zeros_like(h,dtype='f4')
    centers[h]=scale
    weight=nd.map_coordinates(centers,np.mgrid[0:121,0:121]*.1,order=1,prefilter=False)
    delta=np.stack([up(z*component)for component in work['n'].transpose(2,0,1)],axis=-1)
    shift=delta*(safe*weight*ramp)[...,None]
    extra=shift-dense(shift[::10,::10])
    updated=answer+extra
    updated[::10,::10]=knots
    good,flipped,flag=quality(updated)
    _,old,oldflag=quality(answer)
    if np.any(flipped&~old)or not (updated>=0).all():
        details.update(detail_accepted=False)
        return answer,knots,measured,details
    details.update(detail_accepted=True,subgrid_motion=float(np.linalg.norm(extra,axis=2).max()),flags=int(flag.sum()))
    return updated,knots,measured,details
