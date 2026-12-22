"""Local CT gradients and a constrained fit of edge lengths. All coordinates in absolute XYZ."""
import numpy as np
from scipy import ndimage as nd
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-7)
def dot(a,b):return np.sum(a*b,axis=-1)
def normals(a):
    v,u=np.gradient(a,axis=(0,1))
    return unit(np.cross(u,v))
def edges(shape):
    i=np.arange(np.prod(shape)).reshape(shape)
    return np.r_[i[:-1].ravel(),i[:,:-1].ravel()],np.r_[i[1:].ravel(),i[:,1:].ravel()]
def operator(shape,mask):
    m=mask.ravel();i,j=edges(shape);f=m[i]|m[j];p=i[f];q=j[f]
    r=np.arange(len(p))
    A=sp.coo_matrix((np.repeat([-1.,1.],len(p)),(np.r_[r,r],np.r_[p,q])),shape=(len(p),len(m))).tocsr()
    return A[:,m],p,q
def observed(data,x,r=5,sigma=3.):
    """Soft local structure tensor from central differences of native CT, excluding missing tiles."""
    ct,org,support=data
    c=x[:,::-1]-np.asarray(org)[::-1]
    n0=np.rint(c).astype('i4')
    lo=n0-r-1;hi=n0+r+1
    valid=np.all((lo>=0)&(hi<ct.shape),1)
    if support is not None:
        for side in np.ndindex(2,2,2):
            valid[valid]=support[tuple((np.where(side,hi[valid],lo[valid])//128).T)]
    offsets=np.mgrid[-r:r+1,-r:r+1,-r:r+1].reshape(3,-1).T.astype('i4')
    d2=np.sum(offsets**2,axis=1)
    offsets=offsets[d2<=(r+.5)**2]
    b=n0[valid]
    stride=np.array([ct.shape[1]*ct.shape[2],ct.shape[2],1],'i8')
    vec=[];o=offsets@stride
    flat=np.ascontiguousarray(ct).reshape(-1)
    for i in range(0,len(b),256):
        rows=b[i:i+256]
        sub=c[valid][i:i+256]-rows
        w=offsets.astype('f4')[None]-sub[:,None].astype('f4')
        weights=np.exp(-np.sum(w*w,axis=-1,dtype='f4')/(2*sigma*sigma))
        weights/=np.maximum(weights.sum(1,keepdims=True),1.e-6)
        at=(rows@stride)[:,None]+o
        A=[flat[at+s].astype('f4')-flat[at-s]for s in stride[::-1]]
        g=np.stack(A,axis=-1)
        vec.append(g.transpose(0,2,1)@(g*weights[...,None]))
    out=np.zeros((len(x),3,3))
    if vec:out[valid]=np.concatenate(vec)
    return out,valid
def integrate(data,start,mask,steps=1,alpha=.018,blur=.75,r=5):
    a=start.astype('f8')
    n=normals(a)
    b=a.copy()
    band=nd.binary_dilation(mask,iterations=3)
    B,i,j=operator(mask.shape,mask)
    R=(B.T@B).tocsc()
    old=np.zeros(mask.sum())
    base=a.reshape(-1,3);edges=base[j]-base[i];normal=n.reshape(-1,3)
    for s in range(steps):
        G,v=observed(data,b[band],r)
        if not v.all():raise ValueError('incomplete gradient support')
        tensor=np.zeros((*mask.shape,3,3))
        tensor[band]=G
        y=nd.gaussian_filter(tensor,(blur,blur,0,0))
        l,U=np.linalg.eigh(y)
        u=U[...,2]
        f=dot(u,n);u=np.where((f<0)[...,None],-u,u).reshape(-1,3)
        w=(np.clip((l[...,2]-l[...,1])/np.maximum(l[...,2],1.)*2.,0.,1.)*np.clip((abs(f)-.45)*2.,0.,1.)).ravel()
        ref=unit(u[i]+u[j])
        d=dot(ref,(normal[i]+normal[j])*.5)
        target=np.clip(-dot(ref,edges)/np.maximum(.5,d),-3.5,3.5)
        weights=np.sqrt(w[i]*w[j])
        D=sp.diags(weights)
        t=spsolve(B.T@D@B+.05*R+.2*(R@R)+alpha*sp.eye(len(old)),B.T@(weights*target))
        old=t if not s else .3*old+.7*t
        old=np.clip(old,-7.,7.)
        b[mask]=a[mask]+old[:,None]*n[mask]
    return b
def tangential(grid,mask,stiff=.03,damping=.2):
    """Match edge lengths interpolated from the measured rim without affecting normal heights."""
    a=grid.astype('f8')
    v,u=np.gradient(a,axis=(0,1));n=unit(np.cross(u,v))
    basis=np.stack([unit(u),unit(np.cross(n,u))],axis=2).reshape(-1,2,3)
    T,i,j=operator(mask.shape,mask)
    R=T.T@T
    w=~nd.binary_dilation(mask)
    F,p,q=operator(mask.shape,~w)
    L=F.T@F
    x=a.reshape(-1,3);delta=x[j]-x[i];m=mask.ravel()
    lengths=np.stack([np.linalg.norm(c,axis=-1)for c in (u,v)],2)
    fallback=np.where(w[...,None],lengths,0).reshape(-1,2)
    fallback[~w.ravel()]=spsolve(L.tocsc(),F.T@(fallback[p]-fallback[q]))
    direction=(abs(j-i)>1).astype(int)
    expected=.5*(fallback[i,direction]+fallback[j,direction])
    e=unit(delta)
    r=np.arange(len(i))
    b=np.zeros((2*len(i),2))
    b[:len(i)]=-np.einsum('nij,nj->ni',basis[i],e)
    b[len(i):]=np.einsum('nij,nj->ni',basis[j],e)
    W=sp.hstack([sp.coo_matrix((z,(np.r_[r,r],np.r_[i,j])),shape=(len(i),len(m))).tocsr()[:,m]for z in b.T],format='csr')
    V=sp.kron(sp.eye(2),damping*R+.1*(R@R)+stiff*sp.eye(R.shape[0]))
    d=spsolve((W.T@W+V).tocsc(),W.T@(expected-np.linalg.norm(delta,axis=1)))
    motion=np.einsum('ni,nij->nj',d.reshape(2,-1).T,basis[m])
    result=a.copy()
    result[mask]+=motion
    return result
def refine(data,base,current,visible,hole):
    """A second estimate for an enclosed gap on a measured pitch-4 mesh. Return unchanged on weak support."""
    from refine14 import verify
    from io14 import ensure
    ensure(not (visible&hole).any() and hole.any() and np.array_equal(base[visible],current[visible]),'Invalid measured rim')
    loc=np.argwhere(hole)
    bounds=np.array(hole.shape)
    lo=np.maximum(0,loc.min(0)-11)
    hi=np.minimum(bounds,loc.max(0)+12)
    cut=tuple(slice(a,b)for a,b in zip(lo,hi))
    h=hole[cut]
    status=dict(tensor=False)
    if (not (h|visible[cut]).all() or (loc.min(0)-lo<5).any() or (hi-loc.max(0)<6).any()
        or np.ptp(loc,axis=0).max()>44):
        return current,dict(status,reason='Require 5 measured rings and span up to 45 nodes')
    if not (np.isfinite(base[cut]).all() and (base[cut]>0).all()):
        return current,dict(status,reason='Invalid rim')
    try:raw=integrate(data,base[cut],h,3,.005)
    except ValueError as exc:
        if str(exc)!='incomplete gradient support':raise
        return current,dict(status,reason='Incomplete native gradient samples')
    with np.errstate(invalid='raise',divide='raise'):
        try:
            candidate=tangential(.5*current[cut].astype('f8')+.5*raw,h)
        except (FloatingPointError,ArithmeticError):return current,dict(status,reason='Singular local metric')
    check=candidate[h]-current[cut][h]
    status.update(peak_delta=float(np.max(np.linalg.norm(check,axis=1)))if np.isfinite(check).all()else None)
    if not np.isfinite(candidate[h]).all() or (candidate[h]<=0).any() or not verify(candidate,~h,h,4.):
        return current,dict(status,reason='Local geometry check')
    out=current.copy()
    patch=out[cut]
    patch[h]=candidate[h]
    ensure(np.array_equal(out[~hole],current[~hole]),'Measured vertex moved')
    return out,dict(status,tensor=True,reason='Native CT and edge lengths')
