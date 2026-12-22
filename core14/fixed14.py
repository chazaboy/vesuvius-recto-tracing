"""Common regular rays for the public four-point comparison, without a reference mesh.
Accumulate each pair of trilinear contributions in single precision, as in the v5 benchmark.
"""
import numpy as np
def corners(ct,p):
    edge=np.asarray(ct.shape[::-1])-1
    inside=np.logical_and(0.<=p,p<=edge).all(-1)
    q=np.where(inside[...,None],p,0.)
    a=np.minimum(np.floor(q).astype(int),edge-1)
    x,y,z=a.T
    u,v,w=(q-a).T
    value=np.zeros(len(a),'f4')
    for dz,dy in np.ndindex(2,2):
        t=ct[z+dz,y+dy,x]*(1.-u)+ct[z+dz,y+dy,x+1]*u
        value+=((w if dz else 1.-w)*(v if dy else 1.-v))*t
    value[~inside]=np.nan
    return value
def plane(ct,rail):
    a=np.asarray(rail,dtype=np.float64)
    if ct.ndim!=3 or ct.dtype!='u1' or min(ct.shape)<2:
        raise ValueError('Expected 3D uint8 CT with at least two samples per axis')
    if a.shape!=(4,3)or not np.isfinite(a).all():
        raise ValueError('Supply four ordered XYZ guide points')
    if np.any(a<0)or np.any(a>np.asarray(ct.shape[::-1])-1):
        raise ValueError('Input marks outside the scan')
    lengths=np.linalg.norm(np.diff(a,axis=0),axis=-1)
    direction=a[-1]-a[0]
    if lengths.min()<1 or lengths.max()>32 or np.linalg.norm(direction)<12:
        raise ValueError('Need well separated marks, preferably 16 voxels apart')
    direction/=np.linalg.norm(direction)
    pieces=[np.linspace(a[k],a[k+1],int(np.ceil(d*.5))+1)[:-1]for k,d in enumerate(lengths)]
    guide=np.concatenate(pieces+[a[-1:]],axis=0)
    sample=(guide[:,None,:]+(np.array(list(np.ndindex((3,)*3)))-1)*3).reshape(-1,3)
    derivatives=np.stack([corners(ct,sample+b)-corners(ct,sample-b)for b in 2.*np.eye(3)],1)
    cross=derivatives[np.isfinite(derivatives).all(1)]@(np.eye(3)-np.outer(direction,direction))
    energy,axes=np.linalg.eigh(cross.T@cross)
    if energy[-1]<1.e-6:raise ValueError('No CT evidence for the initial orientation')
    axis=axes[:,-1]
    if axis[np.argmax(abs(axis))]<0:axis=-axis
    t=np.cross(direction,axis)
    t/=np.linalg.norm(t)
    return guide+np.arange(-64.,65.,2.)[:,None,None]*t,axis

def propose(ct,b,n,rail,short_net,wide_net):
    import wide14,span14,pairfield14
    field=pairfield14.Field(b)
    local,alarm,calls=wide14.profile(ct,b,n,rail,short_net,record=field)
    p,z,ok=span14.potentials(ct,b,n,rail,wide_net)
    h=pairfield14.combine(field,p,z,ok,local)
    differences=np.where(np.isfinite(local),abs(h-local),np.inf)
    changes=np.maximum(alarm,differences)
    p[~ok]=0.
    return h,changes,calls+1,p
