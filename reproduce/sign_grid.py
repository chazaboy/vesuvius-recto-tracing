"""Coordinate-only utilities for previously published signs. Never read a transcription."""
from pathlib import Path
import hashlib,json,math,itertools
from types import SimpleNamespace
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import numpy as np
REV='fdda70352fccc602afb8103811f32ec115f10de3'
def ensure(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def surface(root,doc):
    files=doc['files']
    src={k:root/doc.get('storage',{}).get(k,k)for k in files}
    for f,h in files.items():ensure(sha(src[f])==h,'Changed grid '+f)
    meta=read(src['meta.json'])
    a,b=meta['scale']
    ensure(0<a<=1. and abs(a-b)<1.e-8,'Invalid TIFXYZ scale')
    xyz=np.stack([np.asarray(Image.open(src[k+'.tif']),dtype='f8')for k in 'xyz'],-1)
    v=np.isfinite(xyz).all(2)&(xyz>=0.).all(2)&(xyz!=0.).any(2)
    ensure(list(v.shape)==doc['grid']and v.any(),'Grid registration')
    z=np.where(v[...,None],xyz,0.)
    t=np.cross(np.gradient(z,axis=1),np.gradient(z,axis=0))
    length=np.linalg.norm(t,axis=-1)
    stable=nd.binary_erosion(v,nd.generate_binary_structure(2,1),border_value=1)&(length>1.e-6)
    return SimpleNamespace(p=z,n=t/np.maximum(length[...,None],1.e-8),v=v,normal=stable,scale=a,dim=doc['shape'])
def lift(s,yx,strict=True):
    shape=yx.shape[:-1]
    a=np.asarray(yx,dtype=float).reshape(-1,2)
    h,w=s.v.shape
    q=a*s.scale
    ok=((a>=0.)&(a<np.array(s.dim))&(q>=0.)&(q<=[h-1,w-1])).all(1)
    b=np.clip(np.floor(q).astype(int),0,[h-2,w-2])
    u=q-b
    p=np.zeros((len(a),3));d=np.zeros_like(p)
    valid=s.normal if strict else s.v
    for i,j in np.ndindex((2,2)):
        ix=(b[:,0]+i,b[:,1]+j)
        wt=(1.-abs(i-u[:,0]))*(1.-abs(j-u[:,1]))
        ok&=valid[ix]
        p+=wt[:,None]*s.p[ix]
        d+=wt[:,None]*s.n[ix]
    length=np.linalg.norm(d,axis=1)
    if strict:ok&=length>.65
    n=d/np.maximum(length[:,None],1.e-8)
    return (np.where(ok[:,None],p,-1).reshape(*shape,3),np.where(ok[:,None],n,0.).reshape(*shape,3),ok.reshape(shape))
def audit(s):
    h,w=s.v.shape
    sample=np.argwhere(s.normal)[::max(1,int(s.normal.sum()/2048))]
    a=sample/s.scale+np.array([.176,.432])
    p,_,v=lift(s,a)
    ensure(v.sum()>=12,'No measurable surface checks')
    q=np.stack([nd.map_coordinates(s.p[...,j],(a*s.scale).T,order=1,prefilter=False)for j in range(3)],-1)
    mismatch=np.max(abs(p[v]-q[v]))
    ensure(mismatch<1.e-7,'Grid convention')
    shifted,_,other=lift(s,a+8.)
    distance=np.linalg.norm(shifted[v&other]-p[v&other],axis=1)
    ensure(len(distance)>5 and np.median(distance)>4.,'Unable to detect an eight-pixel shift')
    lo=np.array([[-.01,0.],[0.,-.01],[(h-1)/s.scale+.01,0.],[0.,(w-1)/s.scale+.01]])
    ensure(not lift(s,lo)[2].any(),'Grid boundary clipping')
    normal=99.
    # Independent tangent orientation in the original ZYX convention.
    zyx=s.p[...,::-1]
    z=np.cross(np.gradient(zyx,axis=0),np.gradient(zyx,axis=1))[...,::-1]
    z/=np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1.e-8)
    normal=float(abs(s.n[s.normal]-z[s.normal]).max())
    ensure(normal<1.e-7,'Transposed chart')
    return dict(compared=int(v.sum()),max_abs=float(mismatch),offset_median=float(np.median(distance)),normal=normal)
def scan(s,center):
    y,x=np.mgrid[-192:192,-192:192]
    uv=np.stack([y,x],-1)+center
    p,n,v=lift(s,uv)
    return dict(p=p,n=n,v=v,yx=uv)
def guide(s,c):
    lines=[]
    for ax,b in itertools.product((0,1),(0,-32,32)):
        a=np.array([-24,-8,8,24])
        q=np.stack((np.full(4,b),a),1)
        p,n,v=lift(s,c+(q[:,::-1]if ax else q),False)
        d=np.linalg.norm(np.diff(p,axis=0),axis=1)
        valid=v.all()and d.min()>=1. and d.max()<=32 and np.linalg.norm(p[-1]-p[0])>=12.
        lines.append(p.tolist()if valid else None)
    return lines
def core(lo):
    return {'/'.join(map(str,q))for q in itertools.product(*(range(v//128,(v+255)//128+1)for v in lo[::-1]))}
def blocks(q,n):
    if not len(q):return set()
    # Cover 25 normal samples and all trilinear corners. A ray spans at most two chunks per axis.
    a=np.floor(q-12*abs(n)).astype(int)//128
    b=(np.floor(q+12*abs(n)).astype(int)+1)//128
    keys=set()
    for side in np.ndindex(2,2,2):
        c=np.where(side,a,b)
        codes=(c[:,0]*4096+c[:,1])*4096+c[:,2]
        for t in np.unique(codes):keys.add(f'{t%4096}/{(t//4096)%4096}/{t//4096**2}')
    return keys
def record(s,shape,key,j,box):
    a,b,c,d=box
    yx=np.array([(a+c-1)//2,(b+d-1)//2])
    q=scan(s,yx)
    p,n,v=q['p'],q['n'],q['v']
    v&=((p-12*abs(n)>=0)&(p+12*abs(n)<np.asarray(shape[::-1])-1.)).all(-1)
    main=blocks(p[v],n[v])
    marks=guide(s,yx)
    center=v[192,192]
    org=np.rint(p[192,192]).astype(int)-128
    if org.min()<0 or np.any(org+256>np.array(shape[::-1])):center=False
    if center:
        for i,line in enumerate(marks):
            if line and not ((np.asarray(line)-org>=5)&(np.asarray(line)-org<250)).all():marks[i]=None
    else:marks=[None]*6
    core_ct=core(org)if any(marks)else set()
    y,x=np.mgrid[:16,:16]
    sample=np.stack((a+(y+.5)*(c-a)/16,b+(x+.5)*(d-b)/16),-1)
    pos,_,ok=lift(s,sample)
    item=dict(uid=f'{key}-{j:03d}',canvas=key,index=j,box=box,yx=yx.tolist(),valid=int(v.sum()),lines=marks,
           center=p[192,192].tolist()if center else None,origin=org.tolist()if center else None,
           core=sorted(core_ct),render=sorted(main))
    trace=dict(center=p[192,192],normal=n[192,192],samples=pos[ok],
               span=max(c-a,d-b)/16,active=bool(center and ok.sum()>=128))
    return item,trace
def related(a,b):
    if not (a['active']and b['active']):return False,False
    d=b['center']-a['center']
    gap=np.linalg.norm(d)
    close=bool(gap<96.)
    if gap>20*max(a['span'],b['span']):return False,close
    if min(abs(d@a['normal']),abs(d@b['normal']))>8.:return False,close
    def cover(u,v):
        dist=cKDTree(v['samples']).query(u['samples'])[0]
        return np.mean(dist<=v['span'])
    return bool(max(cover(a,b),cover(b,a))>=.35),close
def group(rows,traces):
    parent={k:k for k in traces}
    def find(k):
        while parent[k]!=k:k=parent[k]
        return k
    by={r['uid']:r for r in rows}
    pairs=[];near=[]
    for a,b in itertools.combinations(sorted(traces),2):
        if by[a]['roll']!=by[b]['roll']or by[a]['canvas']==by[b]['canvas']:continue
        overlap,close=related(traces[a],traces[b])
        if close:near.append([a,b])
        if overlap:
            pairs.append([a,b])
            u,v=sorted((find(a),find(b)))
            parent[v]=u
    for r in rows:r['representative']=find(r['uid'])
    return dict(duplicates=pairs,near=near)
