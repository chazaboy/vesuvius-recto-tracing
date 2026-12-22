"""Geometry-only completion of enclosed gaps in a gridded 3-D surface."""
import numpy as np
from scipy import ndimage as nd, sparse
from scipy.sparse.linalg import spsolve
CROSS=nd.generate_binary_structure(2,1)
def enclosed(valid):
    return nd.binary_fill_holes(valid,structure=CROSS)&~valid
def graph(xyz,valid,holes):
    domain=valid|holes
    index=np.full(valid.shape,-1,dtype='i')
    index[domain]=np.arange(domain.sum())
    yy,xx=np.nonzero(domain)
    edges=[]
    for y,x in [(0,1),(1,0)]:
        ok=(yy+y<len(domain))&(xx+x<domain.shape[1])
        a=index[yy[ok],xx[ok]]
        b=index[yy[ok]+y,xx[ok]+x]
        edges.append((a[b>=0],b[b>=0]))
    i,j=np.concatenate(edges,axis=1)
    adj=sparse.csr_matrix((np.ones(len(i)),(i,j)),shape=(len(yy),len(yy)))
    adj=adj+adj.T
    deg=adj.sum(axis=1).A1
    return sparse.diags(deg)-adj,deg
def seed(xyz,valid,holes,penalty=.02):
    """Minimum squared Laplacian on complete stencils, no unconstrained boundary continuation."""
    if not holes.any():return xyz.copy()
    if (valid&holes).any():raise ValueError('Only missing sites may be filled')
    roi=nd.binary_dilation(holes,iterations=2)
    v=valid&roi
    domain=v|holes
    unknown=holes[domain]
    L,d=graph(xyz,v,holes)
    if (d[unknown]!=4).any():raise ValueError('Touching non-enclosed mask')
    if penalty is None:H=L
    else:
        W=L[d==4]
        H=W.T@W+penalty*L
    row=H.tocsr()[unknown]
    a=xyz.copy()
    a[holes]=spsolve(row[:,unknown].tocsc(),-row[:,~unknown]@xyz[v])
    if not np.isfinite(a[holes]).all():raise ArithmeticError('Singular gap')
    return a
def tangents(a,y,x):
    u=(a[y,x+1]-a[y,x-1])/2
    v=(a[y+1,x]-a[y-1,x])/2
    n=unit(np.cross(u,v))
    return u,v,n
def unit(n):
    return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
def quadvalid(v):
    return v[1:,1:]&v[1:,:-1]&v[:-1,1:]&v[:-1,:-1]
def quadstats(a):
    a0,a1,a2,a3=a[:-1,:-1],a[:-1,1:],a[1:,1:],a[1:,:-1]
    c1=np.cross(a1-a0,a2-a0)
    c2=np.cross(a2-a0,a3-a0)
    area=.5*(np.linalg.norm(c1,axis=2)+np.linalg.norm(c2,axis=2))
    edges=np.stack([np.linalg.norm(p-q,axis=2) for p,q in [(a0,a1),(a1,a2),(a2,a3),(a3,a0)]])
    return area,edges.min(0),edges.max(0),(unit(c1)*unit(c2)).sum(2),unit(c1+c2)
def area(a,v,microns=9.362):
    return float(quadstats(a)[0][quadvalid(v)].sum()*microns**2*1e-8)
def geometry_check(a,valid,h,pitch=20):
    qa=quadvalid(valid|h)&~quadvalid(valid)
    s,em,ex,cos,n=quadstats(a)
    diag=(cos>=.7)&(em>.59*pitch)&(ex<1.48*pitch)&(s>.45*pitch**2)&(s<1.70*pitch**2)
    bad=qa&~diag
    # Adjacent quads have to face the same side.
    allq=quadvalid(valid|h)
    for ax in [0,1]:
        pair=allq&np.roll(allq,1,axis=ax)&((n*np.roll(n,1,axis=ax)).sum(2)<.55)
        if ax==0:pair[0,:]=False
        else:pair[:,0]=False
        bad|=(pair|np.roll(pair,-1,axis=ax))&qa
    b=np.zeros_like(valid)
    for dy in (0,1):
        for dx in (0,1):b[dy:dy+len(bad),dx:dx+bad.shape[1]]|=bad
    return b&h,int(bad.sum()),int(qa.sum())
