"""Robust bending-energy regularization of provisional, uniformly spaced TIFXYZ samples.
Missing sites remain missing. Every original operator mark is a hard constraint.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
def links(idmap,offsets,weights):
    h,w=idmap.shape
    mi=np.min(offsets,0);ma=np.max(offsets,0)
    rows=[idmap[s-mi[0]:h+s-ma[0],u-mi[1]:w+u-ma[1]]for s,u in offsets]
    table=np.stack(rows,-1).reshape(-1,len(weights))
    good=table[(table>=0).all(-1)]
    ns=len(weights)
    return sparse.csr_matrix((np.tile(weights,len(good)),good.ravel(),np.arange(len(good)+1)*ns),shape=(len(good),int(idmap.max()+1)))
def quality(mesh,spacing=2.):
    v=np.isfinite(mesh).all(-1)
    p=np.where(v[...,None],mesh,0.)
    a,b,c,d=p[:-1,:-1],p[:-1,1:],p[1:,1:],p[1:,:-1]
    good=v[:-1,:-1]&v[:-1,1:]&v[1:,1:]&v[1:,:-1]
    e=np.stack([np.linalg.norm(q-w,axis=-1)for q,w in [(a,b),(b,c),(c,d),(d,a)]])
    n=np.cross(b-a,d-a);m=np.cross(d-c,b-c)
    denom=np.linalg.norm(n,axis=-1)*np.linalg.norm(m,axis=-1)
    normalized=(n*m).sum(-1)/np.maximum(1.e-9,denom)
    bad=good&((e.max(0)>2*spacing)|(normalized<=0))
    distorted=good&((normalized<.5)|(e.min(0)<.5*spacing)|(e.max(0)>1.65*spacing))
    return good,bad,distorted
def protect(mesh,flags,hint=None,*,spacing=2.,iterations=3):
    if mesh.ndim!=3 or mesh.shape[-1]!=3 or mesh.shape[:2]!=flags.shape or flags.dtype!=bool:raise ValueError('Unregistered mesh')
    ok=np.isfinite(mesh).all(-1)
    if hint is None:
        hint=np.zeros_like(ok);hint[len(ok)//2,::8]=True
    if hint.shape!=ok.shape or hint.dtype!=bool:raise ValueError('Boolean operator marks required')
    if iterations<1 or spacing<=0 or not ok.any():raise ValueError('Need measured locations')
    keep=hint[ok]
    original=mesh[ok].astype(float)
    bias=original.mean(0)
    base=original-bias
    ids=np.full(ok.shape,-1,dtype=int);ids[ok]=np.arange(len(base))
    horizontal=links(ids,[(0,0),(0,1),(0,2)],[1.,-2.,1.])
    vertical=links(ids,[(0,0),(1,0),(2,0)],[1.,-2.,1.])
    twist=links(ids,[(0,0),(1,0),(0,1),(1,1)],[1.,-1.,-1.,1.])
    energy=3.5*(horizontal.T@horizontal+vertical.T@vertical+2.*(twist.T@twist))
    axes=[links(ids,[(0,0),q],[-1.,1.])for q in [(0,1),(1,0),(1,1),(1,-1)]]
    edges=sparse.vstack(axes,format='csr')
    length=np.concatenate([np.full(m.shape[0],spacing*(1. if i<2 else np.sqrt(2)))for i,m in enumerate(axes)])
    # Constraining edge lengths improves angular and aspect stability. No use of
    # a second grid or a CT-posterior from the benchmark.
    regular=energy+.8*(edges.T@edges)
    p=base.copy()
    for i in range(iterations):
        d=np.linalg.norm(p-base,axis=1)
        w=(1./np.sqrt(1.+(d/(1.3*spacing))**2))*np.where(flags[ok],.22,1.)
        tangent=edges@p
        arc=np.linalg.norm(tangent,axis=1)
        tangent*=np.minimum(2.,length/np.maximum(.001,arc))[:,None]
        lhs=regular+sparse.diags(w)
        right=w[:,None]*base+.8*(edges.T@tangent)
        if (~keep).any():
            reduced=lhs[~keep][:,~keep].tocsc()
            target=right[~keep]-lhs[~keep][:,keep]@base[keep]
            p[~keep]=splu(reduced,permc_spec='MMD_AT_PLUS_A').solve(target)
    output=mesh.copy()
    output[ok]=p+bias;output[ok&hint]=mesh[ok&hint]
    if not np.array_equal(np.isfinite(output),np.isfinite(mesh)):raise ArithmeticError('Coverage changed')
    # This is an inspection mask. Keep both the full grid and flagged points.
    risk=np.zeros_like(ok)
    risk[ok]=np.linalg.norm(output[ok]-mesh[ok],axis=-1)>2*spacing
    _,_,warning=quality(output,spacing)
    for j in (0,1):
        for i in (0,1):risk[j:j+len(warning),i:i+warning.shape[1]]|=warning
    return output,ok&~risk
