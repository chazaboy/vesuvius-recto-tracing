"""Blind-to-solver surface adjudication. Only the scoring pass opens reference meshes."""
from pathlib import Path
from types import SimpleNamespace
import ctypes as c
import sys
import numpy as np
from scipy import ndimage as nd
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from covered_area import geometry,corners,length,check,dot,unit

class Hits:
    """Load a locally built copy of normal_hits.cpp. See that file for compilation."""
    def __init__(self,library):
        self.library=c.CDLL(str(Path(library).resolve(strict=True)))
        self.run=self.library.normal_hits
        self.run.argtypes=[c.c_int,c.c_void_p,c.c_void_p,c.c_int,c.c_void_p,c.c_void_p,c.c_void_p,c.c_double,c.c_void_p]
        self.run.restype=c.c_int
    def __call__(self,faces,flags,points,norms,other=None,limit=64.):
        pts=np.ascontiguousarray(points,dtype='f8')
        n=np.ascontiguousarray(np.broadcast_to(norms,pts.shape),dtype='f8')
        tri=np.ascontiguousarray(faces,dtype='f8')
        flags=np.ascontiguousarray(flags,dtype='u1')
        shape=pts.shape[:-1]
        z=np.full(shape,np.nan) if other is None else np.ascontiguousarray(other,dtype='f8')
        check(pts.ndim>=2 and pts.shape[-1]==3 and z.shape==shape and tri.shape==(len(flags),3,3)
           and flags.ndim==1 and np.isfinite(pts).all() and np.isfinite(tri).all(),'Unexpected ray arrays')
        check(np.all(abs(length(n)-1.)<1.e-6)and 0.<limit<1024,'Unit normals and bounded depth required')
        check(pts.size//3<=12000000 and len(flags)<=4000000,'Batch size')
        out=np.empty((*shape,6),dtype='f8')
        ptr=lambda x:x.ctypes.data
        error=self.run(len(flags),ptr(tri),ptr(flags),z.size,ptr(pts),ptr(n),ptr(z),limit,ptr(out))
        check(error==0,'Intersection routine rejected shape or ran out of memory')
        near,far,multi,cos,contact,warn=out.transpose(-1,*range(out.ndim-1))
        return SimpleNamespace(near=near,far=far,all=np.isfinite(near),unique=(multi==0)&np.isfinite(near),
            cos=cos,contact=contact<=4.+1.e-8,warn=warn!=0,other=contact)
def surface(g,flags=None,alternate=False):
    a=np.asarray(g,dtype='f8')
    q=corners(a)
    keep,_,_,u,v=geometry(q,alternate)
    tri=np.concatenate((u[keep],v[keep]))
    risk=np.zeros(len(tri),bool)
    if flags is not None:
        check(flags.shape==g.shape[:2],'Warning shape')
        risk=np.tile(corners(flags[...,None]).any((-1,-2))[keep],2)
    return tri,risk
def inside(g,shape):
    return ((g>=0.)&(g<=(np.asarray(shape)[::-1]-1))).all(-1)
def domain(hits,grid,other,axis,pitch,shape,limit,far,alternate=False):
    """axis 0 means marks on the center row, axis 1 the center column."""
    check(axis in (0,1)and pitch>0 and grid.shape[2:]==(3,),'Domain metadata')
    q=corners(grid.astype('f8'))
    valid,n,w,a,b=geometry(q,alternate)
    off=abs((np.indices(w.shape).transpose(1,2,0)+.5-np.asarray(grid.shape[:2])//2)*2.)
    radius=off.max(-1)
    valid&=inside(q,shape).all(-1)&(radius<limit)&(off[...,axis]>16.)
    check(not (valid&(w<=0)).any(),'Physical area')
    points=np.concatenate([q[valid],a[valid].mean(1,keepdims=True),b[valid].mean(1,keepdims=True)],1)
    def raw(t):
        return np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    normal=unit(raw(a[valid])+raw(b[valid]))[:,None,:]
    side=np.zeros(len(points),bool)
    d=np.full(points.shape[:-1],np.nan)
    if other is not None:
        bmesh=surface(other,None,alternate)
        o=hits(*bmesh,points[:,4:],normal)
        good=o.unique&(abs(o.near)>=12.)&(abs(o.near)<=56.)&(o.cos>=.7)
        side=good.all(1)&(o.near[:,0]*o.near[:,1]>0.)
        d[side,4:]=o.near[side]
    return SimpleNamespace(index=np.flatnonzero(valid),shape=valid.shape,points=points,normal=normal,
       distance=d,side=side,area=w[valid]*(pitch*.001)**2,far=radius[valid]>far,alternate=alternate)
def evaluate(hits,ref,g,flags=None):
    t,mark=surface(g,flags,ref.alternate)
    h=hits(t,mark,ref.points,ref.normal,ref.distance)
    present=h.all.all(1)
    seen=h.unique.all(1)
    norm=(h.cos[:,4:]>=.70).all(1)
    aligned=seen&norm
    good=aligned&(h.far<=4.+1.e-8).all(1)
    best=aligned&(h.far<=2.+1.e-8).all(1)
    contact=h.contact[:,4:].any(1)&ref.side
    both=h.contact[:,4:].all(1)&ref.side
    extreme=(h.far>8.+1.e-8).any(1)
    flags=h.warn.any(1)
    large=(h.other[:,4:]<=8.+1.e-8).any(1)&ref.side
    check(not(good&contact).any()and not(good&extreme).any(),'A and B classifications conflict')
    return dict(present=present,seen=seen,aligned=aligned,good=good,exact2=best,contact=contact,both=both,
                near_b8=large,side_rays=h.all[:,4:].all(1)&ref.side,ambiguous=(h.all&~h.unique).any(1),
                extreme=extreme,flags=flags,safe=seen&~flags,safe_good=good&~flags,
                safe_contact=contact&~flags,safe_extreme=extreme&~flags)
def largest(ref,keep):
    grid=np.zeros(ref.shape,bool)
    grid.flat[ref.index[keep]]=True
    label,n=nd.label(grid)
    if not n:return 0.
    return float(np.bincount(label.flat[ref.index[keep]],weights=ref.area[keep])[1:].max())
def summarize(ref,methods):
    groups={}
    count=lambda mask:int(mask.sum())
    for name,m in [('all',np.ones(len(ref.side),bool)),('far',ref.far)]:
        def value(t):return float(ref.area[m&t].sum())
        common=np.logical_and.reduce([r['seen']for r in methods.values()])
        total=dict(sites=1,cells=count(m),area=value(m),dual=value(ref.side),shared=value(common),
                   shared_dual=value(common&ref.side),largest=largest(ref,m))
        rows={}
        for k,z in methods.items():
            data=rows[k]={field:value(mask)for field,mask in z.items()}
            data.update(cells=count(m&z['good']),largest=largest(ref,m&z['good']),
                largest_safe=largest(ref,m&z['safe_good']),dual=value(ref.side&z['seen']),
                unique_b=value(z['seen']&z['contact']),good_dual=value(ref.side&z['good']),
                shared_good=value(common&z['good']),shared_extreme=value(common&z['extreme']),
                shared_contact=value(common&z['contact']))
        pairs={}
        for j,k in enumerate(methods):
            for b in list(methods)[j+1:]:
                l=methods[k];r=methods[b];visible=l['seen']&r['seen']
                item=dict(common=value(visible),dual=value(visible&ref.side))
                for nk,side in [(k,l),(b,r)]:
                    item[nk]={f:value(visible&side[f])for f in ('good','exact2','extreme','contact','both','near_b8')}
                pairs[k+'|'+b]=item
        groups[name]=dict(total=total,methods=rows,pairs=pairs)
    return groups
def compare(hits,grid,other,axis,pitch,shape,limit,far,methods,alternate=False):
    ref=domain(hits,grid,other,axis,pitch,shape,limit,far,alternate)
    masks={k:evaluate(hits,ref,*data)for k,data in methods.items()}
    return summarize(ref,masks),ref,masks
def selftest(hits):
    y,x=np.indices((97,97))
    a=np.stack((32+2*x,32+2*y,np.full_like(x,128)),-1).astype('f8')
    b=a+[0,0,24]
    c=a+[0,0,-4]
    small=a[:45].copy()
    small[16:19,17:20]=np.nan
    warning=np.zeros(a.shape[:2],bool)
    warning[:49]=True
    failed=np.full((3,3,3),np.nan)
    m=dict(A=(a,warning),B=(b,None),C=(c,None),Partial=(small,None),Empty=(failed,None))
    for alt in (False,True):
        result,ref,data=compare(hits,a,b,0,10.,(256,)*3,80,48,m,alt)
        all0=result['all'];t=all0['total']
        check(t['cells']==80*64 and abs(t['area']-2.048)<1.e-9 and t['area']==t['dual'],'Area or line exclusion')
        check(data['C']['good'].all()and not data['C']['exact2'].any()and not data['Empty']['seen'].any(),'Limits')
        check(data['A']['good'].all()and data['B']['both'].all()and not data['B']['good'].any(),'A and B')
        check(abs(all0['methods']['A']['largest']-1.024)<1.e-9 and abs(all0['methods']['A']['safe']-1.024)<1.e-9,
            'Connectivity or warnings')
        # Half-open cell ranges y in [8,40), x in [8,88). The crop removed rows only.
        ij=np.stack(np.unravel_index(ref.index,ref.shape),1)
        hole=((ij[:,0]>=15)&(ij[:,0]<19)&(ij[:,1]>=16)&(ij[:,1]<20))
        expected=(ij[:,0]<40)&~hole
        check(expected.sum()==80*32-4*4 and np.array_equal(data['Partial']['good'],expected),'Incomplete cells')
        tri,flag=surface(a)
        part,ref2=surface(b)
        both=hits(np.r_[tri,part],np.r_[flag,ref2],ref.points,-ref.normal,-ref.distance)
        check(both.all.all()and not both.unique.any()and both.contact[:,4:].all(),'Multiple intersections')
        r=hits(tri,flag,ref.points[::11]+ref.normal[::11]*64.,ref.normal[::11])
        check((r.near==-64.).all(),'Exactly on the boundary')
    # Independent Möller-Trumbore check vs earlier fixed-normal rasterization on an irregular chart.
    from pair_grade import intersect
    rng=np.random.default_rng(3588)
    aa=a.copy();aa[...,2]+=np.sin(x/4)*2+np.cos(y/3)*3+rng.uniform(-.2,.2,x.shape)
    tri,flags=surface(aa)
    axis=unit(np.array([.25,.11,.93]))
    loc=aa[10:-10:3,10:-10:3]+rng.uniform(-6.,6.,(26,26,3))
    h=hits(tri,flags,loc,axis)
    z,_,_=intersect(tri,loc,axis)
    check(h.unique.all()and np.isfinite(z).all()and np.max(abs(h.near-z))<1.e-5,'Fixed-normal parity')
    print('PASS reversed normals, ±64, four corners, both diagonals, exact tie, missing data, warning, two layers, reference intersection',flush=True)
if __name__=='__main__':
    selftest(Hits(sys.argv[1]))
