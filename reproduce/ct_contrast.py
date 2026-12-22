"""CT-only local contrast for an unlabelled proposal at a cube center."""
import numpy as np
from scipy import ndimage as nd

RADIUS=10
SIDE=21


def measure(cube):
    """One trilinearly recentered ZYX cube, uint8 level-zero CT.

    The cube must be complete, including interpolation support. No known
    normal, reference position, competing point or mesh is used.
    """
    a=np.asarray(cube)
    if a.shape!=(SIDE,)*3 or a.dtype!=np.uint8:
        raise ValueError('Expected a complete, measured uint8 21-cubed CT neighborhood')
    data=a.astype(float)
    smooth=nd.gaussian_filter(data,1.,mode='nearest')
    # Dominant direction of the local 3D structure tensor.
    gradients=np.stack(np.gradient(smooth),axis=-1).reshape(-1,3)
    coords=np.indices(data.shape).reshape(3,-1).T-RADIUS
    weights=np.exp(-np.sum(coords**2,axis=1)/(2.*2.5**2))
    tensor=gradients.T@(gradients*weights[:,None])
    _,eigenvectors=np.linalg.eigh(tensor)
    n=eigenvectors[:,2]
    basis=np.eye(3)[np.argmin(abs(n))]
    x=np.cross(n,basis)
    x/=np.linalg.norm(x)
    y=np.cross(n,x)
    u,v=np.mgrid[-4:5:2,-4:5:2].reshape(2,25)
    sites=RADIUS+u[:,None]*x+v[:,None]*y
    depth=np.array([-4.,-3.,-2.,2.,3.,4.])
    p=sites[:,None,:]+depth[None,:,None]*n
    if p.min()<0 or p.max()>SIDE-1:raise RuntimeError('Unmeasured profile requested')
    values=nd.map_coordinates(data,np.moveaxis(p,-1,0),order=1,prefilter=False)
    diff=values[:,:3].mean(1)-values[:,3:].mean(1)
    return dict(contrast=float(abs(np.median(diff))),brightness=int(a[RADIUS,RADIUS,RADIUS]))


def choose(a,b):
    """Return 0 for first, 1 for second, or -1 when unresolved."""
    one,two=a['contrast'],b['contrast']
    if not np.isfinite([one,two]).all():raise ValueError('Nonfinite score')
    return -1 if max(one,two)<24. or abs(one-two)<10. else int(two>one)

