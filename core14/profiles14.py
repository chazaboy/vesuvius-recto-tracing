"""Native CT at proposed (not reference) positions. XYZ for geometry and ZYX for CT."""
import numpy as np
from scipy import ndimage as nd
def unit(q):
    m=np.linalg.norm(q,axis=-1,keepdims=True)
    return q/np.maximum(m,1.e-6)
def frame(g,sel):
    y,x=np.where(sel)
    if min(y.min(),x.min())<=0 or y.max()>=len(g)-1 or x.max()>=g.shape[1]-1:raise ValueError('Incomplete knot support')
    a=(g[y,x+1]-g[y,x-1])*.5
    b=(g[y+1,x]-g[y-1,x])*.5
    normal=unit(np.cross(a,b))
    u=unit(a)
    v=np.cross(normal,u)
    return np.stack([u,v,normal],axis=1).astype('f4')
def patches(ct,origin,c,m,measured=None,step=1.5):
    z,y,x=np.mgrid[-16:17,-7:8,-7:8].astype('f4')
    coords=np.stack([x*step,y*step,z],-1).reshape(-1,3)
    assert np.linalg.norm(coords,axis=-1).max()<23.
    centers=(c-origin).astype('f4')
    low=np.floor(centers-23).astype(int)[:,::-1]
    high=np.floor(centers+23).astype(int)[:,::-1]+1
    available=(low>=0).all(1)&(high<np.array(ct.shape)).all(1)
    if measured is not None:
        for j in np.ndindex(2,2,2):
            available[available]=measured[tuple(np.where(j,high[available],low[available]).T//128)]
    result=np.zeros((len(c),33,15,15),'u1')
    keys=np.flatnonzero(available)
    for start in range(0,len(keys),64):
        ii=keys[start:start+64]
        q=centers[ii,None,:]+coords@m[ii]
        result[ii]=nd.map_coordinates(ct,q[...,::-1].transpose(2,0,1),order=1,prefilter=False).reshape(-1,33,15,15)
    return result,available
