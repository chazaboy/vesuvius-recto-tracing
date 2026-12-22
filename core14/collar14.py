"""Native coordinate sampling for repaired 20-pitch patches with preserved surrounding mesh."""
import numpy as np
from scipy import ndimage as nd
from io14 import ensure

def native_grid(g,step,shift,lo=-192,hi=192):
    """Absolute xyz, right-handed normal and support on an input vertex grid centred at UV zero."""
    ensure(step in (2,4,20) and g.shape[2:]==(3,) and g.shape[0]==g.shape[1] and g.shape[0]%2==1,'Use an odd square local mesh of XYZ triples')
    ensure(shift in (0,.5),'Declare integer or half-pixel sampling')
    q=(np.arange(lo,hi,dtype='f8')+shift)/step+len(g)//2
    k=np.floor(q).astype(int)
    ensure(len(k)>0 and k[0]>=0 and k[-1]+1<len(g),'Outside native grid')
    w=(q-k).astype('f4')
    a=g[k[:,None],k[None,:]]
    b=g[k[:,None],k[None,:]+1]
    c=g[k[:,None]+1,k[None,:]]
    d=g[k[:,None]+1,k[None,:]+1]
    okay=(np.minimum(np.minimum(a,b),np.minimum(c,d))>0).all(2)
    x=w[None,:,None];y=w[:,None,None]
    top=(b-a)/step;bottom=(d-c)/step
    left=(c-a)/step;right=(d-b)/step
    dx=top*(1-y)+bottom*y;dy=left*(1-x)+right*x
    # Use double precision for the absolute positions used to sample CT.
    z=a.astype('f8')+(b-a)*x+(c-a)*y+((d-b)-(c-a))*x*y
    n=np.cross(dx,dy)
    area=np.linalg.norm(n,axis=2)
    valid=okay&(area>.4)&(area<2.1)&np.isfinite(z).all(2)
    return z,n/np.maximum(area[...,None],1.e-7),valid

def attach(outer,step,shift,dense=None):
    ensure(step in (4,20)and outer.shape==(400//step+1,400//step+1,3),'Supply 400 x 400 exterior with native 4 or 20 voxel pitch')
    if dense is None:return native_grid(outer,step,shift)
    ensure(dense.shape==(121,121,3)and np.isfinite(dense).all()and (dense>0).all(),'Expected a complete finite dense proposal')
    t=np.arange(-200,201,step)
    keep=np.maximum(abs(t[:,None]),abs(t[None,:]))>=80
    ensure((outer[~keep]==-1).all(),'Remove every private vertex within the central 160 x 160 patch first')
    a=outer.copy()
    i,j=np.where(~keep)
    a[i,j]=dense[(120+t[i])//2,(120+t[j])//2]
    xyz,axis,valid=native_grid(a,step,shift)
    # Use the 2-voxel interpolant for the interior. Keep exact knots on the common perimeter.
    z,n,v=native_grid(dense,2,shift,-80,80)
    rows=np.s_[112:272,112:272]
    xyz[rows]=z;axis[rows]=n;valid[rows]=v
    return xyz,axis,valid
def planes(data,xyz,axis,valid,offset=0.,sign=1):
    """21 measured, equally spaced planes. sign is +1 for increasing depth along the UV cross product."""
    ct,origin,support=data
    ensure(ct.ndim==3 and ct.dtype==np.uint8 and np.isfinite(offset)and abs(offset)<=5 and sign in (-1,1),'Check CT, offset and normal orientation')
    ensure(xyz.shape==axis.shape==valid.shape+(3,) and valid.dtype==bool,'Position and normal maps differ')
    good=valid&np.isfinite(xyz).all(2)&(abs(np.linalg.norm(axis,axis=-1)-1)<1.e-4)
    axis=axis.astype('f8',copy=False)
    local=xyz-np.asarray(origin)+float(offset)*axis
    for edge in (-10.,10.):
        pos=local[good]+edge*axis[good]
        ij=np.floor(pos[:,::-1]).astype('i4')
        good[good]=(ij>=0).all(1)&(ij+1<ct.shape).all(1)
    if support is not None:
        ensure(support.dtype==bool and tuple(support.shape)==tuple((np.array(ct.shape)+127)//128),'Block support shape mismatch')
        for which in np.ndindex(2,2,2):
            pos=local[good]+np.where(which,10.,-10.)*np.abs(axis[good])
            indices=(np.floor(pos).astype('i4')+which)[:,::-1]//128
            good[good]=support[tuple(indices.T)]
    out=np.zeros((21,*good.shape),'u1')
    if good.any():
        x=local[good,::-1].T
        n=axis[good,::-1].T
        for k,r in enumerate(out):
            p=x+(k-10)*sign*n
            r[good]=ct.samples(p,'u1')if hasattr(ct,'samples')else nd.map_coordinates(ct,p,order=1,prefilter=False)
    return out,good
