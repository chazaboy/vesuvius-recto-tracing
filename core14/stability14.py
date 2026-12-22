"""Retain subvoxel-smooth grid estimates near a visible bank. Use the native CT prediction elsewhere."""
import numpy as np
from scipy import ndimage as nd
def roughness(grid,visible,hole,pitch):
    if grid.shape!=visible.shape+(3,)or visible.shape!=hole.shape or (hole&visible).any()or not hole.any():raise ValueError('Unregistered missing area')
    # Compare adjacent 20-voxel chords even on finer grids.
    k=max(1,int(round(20./pitch)))
    radius=nd.distance_transform_edt(~hole)
    points=np.argwhere(visible&(radius*pitch<=120.))
    values=[]
    for offset in ([0,k],[k,0]):
        a=points-offset;b=points+offset
        inbounds=(a>=0).all(1)&(b<np.array(visible.shape)).all(1)
        a,b,p=a[inbounds],b[inbounds],points[inbounds]
        keep=visible[tuple(a.T)]&visible[tuple(b.T)]
        if not keep.any():continue
        i,j,h=[grid[tuple(r[keep].T)].astype(float)for r in (a,b,p)]
        span=np.linalg.norm(i-j,axis=-1)*.5
        trusted=(span>=10)&(span<=32)
        residual=np.linalg.norm(.5*(i+j)-h,axis=-1)
        values.extend((residual[trusted]*(20./span[trusted])**2).tolist())
    if len(values)<16:return None
    return float(np.median(values))
def influence(grid,visible,hole,pitch):
    m=roughness(grid,visible,hole,pitch)
    if m is None:return np.zeros(int(hole.sum())),None
    # Leave estimates unchanged if short-range chord errors are below half a native sample.
    # On a wide void the protected margin extends three 20-voxel intervals inward.
    w=np.clip((m-.5)*2.,0.,1.)
    center=np.clip((nd.distance_transform_edt(hole)[hole]*pitch-60.)/120.,0.,1.)
    return np.maximum(center,w),m
def blend(grid,visible,hole,pitch,proposal,validity):
    alpha,m=influence(grid,visible,hole,pitch)
    b=grid.copy()
    b[hole]=grid[hole]+(proposal[hole]-grid[hole])*alpha[:,None]
    stable=bool(validity(b,visible,hole,pitch))
    if not stable:b=grid.copy()
    return b,dict(midpoint=m,changed=int(np.sum(np.linalg.norm(b[hole]-grid[hole],axis=-1)>.001)),geometry=stable,weight=float(alpha.mean()))
