"""Sample a native-depth CT profile at each supported surface vertex."""
import numpy as np
from scipy import ndimage as nd
from io14 import ensure
RADIUS=40
def sample(obj,cubes,mesh,marks):
    """Inputs are local ZYX. Cubes must be complete. Padding never supplies signal."""
    shape=mesh.shape[:2]
    live=np.isfinite(mesh).all(-1)
    ij=np.array(np.where(live)).T
    ensure(ij.size>0 and len(obj.starts)==len(cubes),'Missing geometry or CT')
    assigned=obj.support(mesh[live])
    ensure((assigned>=0).all(),'Inadequate CT margin at an exported point')
    z=np.arange(-RADIUS,RADIUS+1,dtype='f4')
    result=np.zeros((*shape,len(z)),np.uint8)
    support=np.zeros_like(result,bool)
    direction=np.asarray(obj.ax[2],'f4')
    for i,ct in enumerate(cubes):
        ensure(ct.shape==(256,)*3 and ct.dtype==np.uint8,'Expected verified native CT cubes')
        sel=ij[assigned==i]
        for j in range(0,len(sel),4096):
            at=tuple(sel[j:j+4096].T)
            center=(mesh[at]-obj.starts[i]).astype('f4')
            p=center[:,None]+direction*z[:,None]
            ok=((p>=0)&(p<=255)).all(-1)
            result[at]=nd.map_coordinates(ct,np.moveaxis(p,-1,0),order=1,mode='constant',prefilter=False)
            support[at]=ok
    ensure(np.array_equal(support[...,RADIUS],live),'Center support')
    yx=((marks-obj.center)@obj.ax[:2].T+obj.shift)*.5
    ensure(np.isfinite(yx).all()and yx.min()>=0 and np.all(yx<np.asarray(shape)-1),'Bad projected marks')
    h,w=np.ogrid[:shape[0],:shape[1]]
    dist=np.full(shape,np.inf,'f4')
    templates=[]
    for y,x in yx:
        dx=(h-y)**2+(w-x)**2
        area=(dx<16)&live
        ensure(area.any(),'Mark in a hole')
        weights=np.exp(-dx[area]/5)[:,None]*support[area]
        values=weights*result[area]
        denom=weights.sum(0)
        p=values.sum(0)/np.maximum(1.e-8,denom)
        templates.append(np.where(denom>=.2,p,np.nan))
        np.minimum(dist,dx,out=dist)
    templates=np.stack(templates)
    count=np.isfinite(templates).sum(0)
    profile=np.nansum(templates,0)/np.maximum(count,1)
    # Use surrounding evidence only to condition the correction, never to assign support.
    h=np.where(live,(mesh-obj.center)@obj.ax[2],0.)
    weights=nd.gaussian_filter(live.astype('f4'),1.5)
    m=nd.gaussian_filter(h,1.5)/np.maximum(weights,1.e-5)
    r,c=np.gradient(m,2.)
    return dict(raw=result,support=np.packbits(support,axis=-1),dist=np.sqrt(dist),
       gradient=np.hypot(r,c).astype('f4'),profile=profile.astype('f4'),profile_ok=count>0)
def active(pack):
    return np.unpackbits(pack['support'],axis=-1,count=2*RADIUS+1).astype(bool)
