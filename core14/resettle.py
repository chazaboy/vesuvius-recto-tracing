"""Move a traced surface toward the *local* core of predicted paper.
The normal search is deliberately bounded. Unknown input remains unknown."""
import numpy as np
from scipy import ndimage as nd
def normals(g):
    finite=np.isfinite(g).all(-1)
    if not finite.any():raise ValueError('Empty surface')
    nearest=nd.distance_transform_edt(~finite,return_distances=False,return_indices=True)
    y=nd.gaussian_filter(g[tuple(nearest)],(1.,1.,0),mode='nearest')
    n=np.cross(np.gradient(y,axis=1),np.gradient(y,axis=0))
    return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1.e-9),finite
def sample(mesh,fields,reach=5):
    normal,ok=normals(mesh)
    if fields.ndim!=4 or fields.shape[0]!=3 or fields.dtype!=np.uint8:raise ValueError('Expected three occupancy fields')
    loc=mesh[ok,None]+normal[ok,None]*np.arange(-reach,reach+1)[:,None]
    points=loc[...,::-1].transpose(2,0,1)
    a=np.stack([nd.map_coordinates(f,points,output='f4',order=1,prefilter=False)/255 for f in fields])
    return normal,ok,a
def shift(mesh,profile,*,limit=3.,blur=.65,retain=True):
    n,v,a=profile
    reach=(a.shape[-1]-1)//2
    z=np.arange(-reach,reach+1)
    core=a[0]+.45*a[1]-.16*a[2]
    score=core-z**2*.45/(limit*limit)
    peak=score.argmax(-1)
    i=np.arange(len(peak))
    y=score[i,peak];l=score[i,np.maximum(peak-1,0)];r=score[i,np.minimum(peak+1,2*reach)]
    sub=np.clip((r-l)*.5/np.maximum(1.e-4,2*y-l-r),-.5,.5)
    correction=np.clip(peak-reach+sub,-limit,limit)
    if retain:correction*=1.-.85*a[1,:,reach]
    delta=np.zeros_like(v,dtype=float);delta[v]=correction
    delta=nd.gaussian_filter(delta,blur)
    q=mesh.copy()
    delta[len(v)//2,::8]=0.
    q[v]+=n[v]*delta[v,None]
    return q
