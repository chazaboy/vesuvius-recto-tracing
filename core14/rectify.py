"""Native-pitch transverse volumes with a sparse guide, in local coordinates."""
import numpy as np
from scipy import ndimage as nd
def densify(g):
    if g.ndim!=3 or g.shape[-1]!=3 or g.shape[0]%2!=1:raise ValueError('Invalid base grid')
    q=np.empty((2*g.shape[0]-1,2*g.shape[1]-1,3),g.dtype)
    q[::2,::2]=g
    q[1::2,::2]=(g[:-1]+g[1:])*.5
    q[:,1::2]=(q[:,:-2:2]+q[:,2::2])*.5
    return q
def raw(ct,f,g,n):
    """No labels. Interpolate physical XY coordinates before sampling CT."""
    a=densify(g)
    grid=(a[...,None,:]+np.arange(-32,33)[:,None]*n)[...,::-1].transpose(3,0,1,2)
    def sample(v):return nd.map_coordinates(v,grid,order=1,prefilter=False,mode='constant')
    v=sample(ct)
    h=np.zeros((2,)+v.shape,dtype='u1') if f is None else np.stack([sample(t)for t in f])
    return np.concatenate([v[None],h])
def guides(rail,g,n,profile):
    row=len(g)//2
    distance=np.linalg.norm(g[row,:,None,:]-rail[None],axis=-1)
    anchors=distance.min(-1)<1.e-5
    if int(anchors.sum())!=len(rail):raise ValueError('Marks do not match the guide')
    observed=(profile[row]-g[row])@n
    return np.stack([anchors,np.nan_to_num(observed)],axis=0).astype('f4')
