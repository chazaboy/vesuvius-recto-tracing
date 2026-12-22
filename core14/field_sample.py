"""Rectify a physical neighborhood on a seed surface. No access to a hidden answer."""
from scipy import ndimage as nd
import numpy as np
from profiles14 import unit
N=25
stride=4.
height=15
def grid(proposal,known,hole,pitch,center=None):
    if proposal.shape!=(*known.shape,3)or known.dtype!=bool or hole.dtype!=bool or (known&hole).any():raise ValueError('Require hidden target positions')
    if center is None:center=np.array(known.shape)//2
    valid=known|hole
    loc=np.argwhere(hole)
    if not len(loc)or np.max(abs(loc-center))*pitch>93:raise ValueError('Select a local region with at least 7 voxels of visible support')
    if not np.isfinite(proposal[valid]).all()or (proposal[valid]<0).any():raise ValueError('Expected finite provisional coordinates')
    ix=nd.distance_transform_edt(~valid,return_distances=False,return_indices=True)
    q=proposal[tuple(ix)].astype('f8')
    y,x=np.mgrid[-N-1:N+2,-N-1:N+2]
    step=stride/pitch
    uv=np.stack([y,x])*step+np.asarray(center)[:,None,None]
    # Reflect coordinates about the end point only for interpolation, not extrapolation.
    padded=np.pad(q,((2,2),(2,2),(0,0)),mode='reflect',reflect_type='odd')
    data=np.stack([nd.map_coordinates(z,uv+2.,order=3,mode='nearest')for z in padded.transpose(2,0,1)],-1)
    inside=nd.map_coordinates(valid.astype('f4'),uv,order=1,prefilter=False)>.9999
    b=data[1:-1,1:-1].copy()
    u=(data[1:-1,2:]-data[1:-1,:-2])/(2*stride)
    v=(data[2:,1:-1]-data[:-2,1:-1])/(2*stride)
    n=np.cross(u,v)
    area=np.linalg.norm(n,axis=-1)
    usable=nd.minimum_filter(inside,3)[1:-1,1:-1]&(area>.25)&(area<2.1)
    axis=unit(n)
    anchors=np.zeros_like(usable)
    ji=np.rint((np.argwhere(known)-center)*pitch/stride).astype(int)+N
    ji=ji[((ji>=0)&(ji<=2*N)).all(1)]
    anchors[tuple(ji.T)]=True
    dist=nd.distance_transform_edt(~anchors)*stride
    return dict(xyz=b,n=axis,good=usable,dist=dist,ij=(loc-center)*pitch/stride+N,uv=uv[:,1:-1,1:-1])
def extract(ct,origin,support,tile):
    n=tile['n'];q=tile['xyz']-origin
    ok=tile['good'].copy()
    lo=np.floor(q-height*abs(n)).astype('i4')[:,:,::-1]
    hi=np.floor(q+height*abs(n)).astype('i4')[:,:,::-1]+1
    ok&=(lo>=0).all(-1)&(hi<np.asarray(ct.shape)).all(-1)
    if support is not None:
        for side in np.ndindex(2,2,2):
            idx=np.where(side,hi[ok],lo[ok])//128
            ok[ok]=support[tuple(idx.T)]
    pos=q[ok,None]+n[ok,None]*np.arange(-height,height+1)[:,None]
    a=np.zeros((*ok.shape,2*height+1),'u1')
    a[ok]=nd.map_coordinates(ct,pos[...,::-1].transpose(2,0,1),order=1,prefilter=False)
    return a,ok
