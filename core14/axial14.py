"""Sample the texture-tracked surface in its own frame. The axial field provider is separate."""
import numpy as np
from scipy import ndimage as nd
from io14 import ensure
OFF=np.arange(-24,25,dtype='f4')
def unit(a):return a/np.maximum(1.e-8,np.linalg.norm(a,axis=-1,keepdims=True))
def frame(grid):
    good=np.isfinite(grid).all(2)
    ensure(grid.shape==(129,41,3) and good[:,24].all(),'Expected a measured center line')
    if not good.all():
        corner=nd.distance_transform_edt(~good,return_indices=True,return_distances=False)
        fill=grid[tuple(corner)]
    else:fill=grid
    along,across=np.gradient(nd.gaussian_filter(fill,(2,2,0)),axis=(0,1))
    along=unit(along);n=unit(np.cross(along,across))
    across=unit(np.cross(n,along))
    good=good&(np.linalg.norm(n,axis=-1)>.99)
    return fill,good,along,across,n
def profile(ct,grid,measure,decode):
    """Use independent, overlapping 128-cubes on the supplied CT crop only.
    'grid' is XYZ in crop coordinates. Each local field returns 6 encoded axis
    planes plus presence as probabilities. Average the axes as outer products.
    """
    pos,good,t,b,n=frame(grid)
    xyz=(pos[:,:,None,:]+OFF[:,None]*n[:,:,None,:]).astype('f4')
    valid=good[...,None]&np.all((xyz>=0)&(xyz<np.array(ct.shape[::-1])-1),axis=-1)
    ensure(ct.dtype==np.uint8 and ct.ndim==3 and min(ct.shape)>=128,'Need a full measured uint8 CT box')
    density=nd.map_coordinates(ct,np.moveaxis(xyz[...,::-1],-1,0),order=1,prefilter=False,output='f4')
    size=density.shape
    weight=np.zeros(size,'f4');features=np.zeros((*size,5),'f4')
    for row in [20,64,108]:
        origin=np.clip(np.rint(pos[row,20]).astype(int)-64,0,np.array(ct.shape[::-1])-128)
        slab=ct[tuple(slice(u,u+128)for u in origin[::-1])]
        raw=measure(slab)
        ensure(raw.shape==(7,128,128,128)and np.isfinite(raw).all(),'Invalid axial field')
        local=(xyz-origin).astype('f4')
        margin=np.minimum(local,127-local).min(-1)
        ok=(margin>=4)&valid
        i,j,k=np.nonzero(ok)
        q=local[ok][:,::-1].T
        u=np.stack([nd.map_coordinates(x,q,order=1,prefilter=False)for x in raw],axis=-1)
        axis=decode(u[:,:6])
        p=u[:,6]
        comp=lambda v:(axis*v[i,j]).sum(-1)
        at,ab,an=map(comp,(t,b,n))
        m=np.minimum((margin[ok]-3.)/18.,1.)
        weight[ok]+=m
        features[ok]+=(m*p)[:,None]*np.stack([np.ones_like(p),at*at,ab*ab,an*an,2*at*ab],-1)
        del raw
    features/=np.maximum(weight[...,None],1.e-6)
    valid&=weight>0
    ensure(np.isfinite(features).all(),'Non-finite response')
    return dict(ct=density.astype('f2'),fiber=features.astype('f2'),valid=valid)
