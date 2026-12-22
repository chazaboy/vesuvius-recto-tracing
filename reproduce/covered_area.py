"""Distinct, complete reference quads reached from several four-mark strips.

The metric measures geometric alignment to a specified source. It never estimates
competing-layer contacts in the absence of a separate comparison mesh.
"""
from pathlib import Path
from time import perf_counter
import argparse,itertools,json,sys,math
import numpy as np
from scipy import ndimage as nd
from PIL import Image
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'core14'),str(D.parent/'legacy13')]
import fixed14
from pair_grade import digest,check,surface,intersect
import hashlib,zlib
from types import SimpleNamespace

METHODS=['RC11','RC12','RC13','Wide','Relay','First','Plain','Mass','Axis','RC14','Native']
REVIEW=METHODS[:6]
BANDS=('full','outer','central')
def read(p):return json.loads(p.read_bytes())
def lock(p,doc):
    p.parent.mkdir(parents=True,exist_ok=True)
    s=(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if not p.exists():
        with p.open('xb')as f:f.write(s)
    check(p.read_bytes()==s,'Different existing measurement '+p.name)
def checked(p,h):
    check(digest(p)==h,'Unexpected '+p.name)
    return read(p)
def inputs(root):
    f=D/'replication_sites.json'
    reg=checked(f,'37e4f1583b5b8c9fe97b6f305735b8a58378728e1f41932ed1ab4092cd32de7d')
    crop=checked(root/'crops.json',reg['inputs'])
    g=root/'geometry';e=root/'edits'
    sealed=read(g/'sealed.json');review=read(e/'sealed.json')
    geometry=checked(g/'config.json',sealed['config']);edit=checked(e/'config.json',review['config'])
    check(geometry['methods']==METHODS and edit['methods']==REVIEW and edit['proposals']==7 and
          edit['geometry']==digest(g/'sealed.json')and edit['inputs']==reg['inputs'],'Unmatched experiments')
    check(len(crop)==9 and set(crop)==set(reg['sites'])and len(sealed['traces'])==99,'Input sets')
    logs={};ranks={}
    for k,sites in reg['sites'].items():
        check(len(sites)==len(crop[k])==6,'Site count')
        check(all(p['roll']==k==q['roll']and p['id']==q['id']for p,q in zip(sites,crop[k])),'Site order')
        names=[n for p in sites for n in p['blocks']]
        check(len(set(names))==len(names),'Overlapping CT across scenes')
        for m in METHODS:
            p=g/k/m
            items=checked(p/'timing.json',sealed['traces'][k+'/'+m])
            check(len(items)==36 and all(i['t']<=60 for i in items),'Constrain all claims to complete geometry trials')
            logs[k,m]=items
        ranking=checked(e/k/'ranking.json',review['objects'][k])
        for m in REVIEW:
            u=ranking['rows'][m];idx=sorted(range(36),key=lambda j:(-u['items'][j]['score'],j))[:7]
            check(idx==u['selected']==[a['slot']for a in u['proofs']] and
               all(a['edited']and a['t']+u['previous']<=60 for a in u['proofs']),'Expected seven timely edits')
            ranks[k,m]=u
    sig=dict(source=digest(f),tracing=edit['geometry'],revision=digest(e/'sealed.json'),inputs=reg['inputs'],
             area=digest(Path(__file__)),rays=digest(Path(fixed14.__file__)),triangles=digest(D/'pair_grade.py'))
    return SimpleNamespace(root=root,log=logs,ranks=ranks,inputs=crop,atlas=reg['sites'],signature=sig)

def crop(root,r):
    lo=np.array(r['origin'])[::-1]
    a=np.zeros((256,)*3,'u1')
    count=0
    for key,s in r['blocks'].items():
        q=np.array(list(map(int,key.split('/'))))*128
        start=np.maximum(q,lo);stop=np.minimum(q+128,lo+256)
        check((stop>start).all(),'Unmeasured core')
        f=root/'ct'/r['roll']/(key.replace('/','-')+'.z')
        raw=zlib.decompress(f.read_bytes())
        check(len(raw)==128**3 and hashlib.sha256(raw).hexdigest()==s,'Invalid input CT')
        rect=lambda org:tuple(slice(i,j)for i,j in zip(start-org,stop-org))
        a[rect(lo)]=np.frombuffer(raw,'u1').reshape((128,)*3)[rect(q)]
        count+=int(np.prod(stop-start))
    check(count==a.size,'Missing measurement')
    return a

def length(q):return np.linalg.norm(q,axis=-1)
def dot(u,v):return np.sum(u*v,axis=-1)
def unit(v):return v/np.maximum(length(v)[...,None],1.e-12)

def corners(g):
    return np.stack((g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]),axis=-2)
def geometry(q,other):
    order=([0,1,3],[2,3,1])if other else([0,1,2],[0,2,3])
    u,v=[q[...,idx,:]for idx in order]
    norm=lambda t:np.cross(t[...,1,:]-t[...,0,:],t[...,2,:]-t[...,0,:])
    n1,n2=norm(u),norm(v)
    valid=(length(np.roll(q,-1,axis=-2)-q)<=4.).all(-1)&(dot(n1,n2)>0)&(length(n1)>1.e-6)&(length(n2)>1.e-6)
    return valid,unit(np.stack((n1,n2),-2)),(length(n1)+length(n2))*.5,u,v

def reference(env,r,site,other):
    folder=env.root/'surfaces'/site['key']
    faces,name=surface(env.root,dict(name=site['key'],hashes=site['primary']),r)
    meta=read(folder/'meta.json')
    check(name==site['scan']and meta['voxel_size_um']==site['pitch'],'Unverified registration')
    a=np.stack([np.asarray(Image.open(folder/(key+'.tif')))for key in 'xyz'],-1)
    points=corners(a.astype(float)-r['origin'])
    valid,n,area,t1,t2=geometry(points,other)
    inside=((points>=0)&(points<=255)).all((-2,-1))
    keep=valid&inside
    if other:
        # The canonical filter and the alternate triangulation share all four valid corners.
        faces=np.concatenate([t[valid&((points+r['origin'])>0).all((-1,-2))]for t in [t1,t2]],0)
    probes=np.concatenate([points[keep],t1[keep].mean(1,keepdims=True),t2[keep].mean(1,keepdims=True)],1)
    return SimpleNamespace(shape=keep.shape,pitch=site['pitch'],faces=faces,index=np.flatnonzero(keep),normals=n[keep],
                area=area[keep]*(site['pitch']*.001)**2,points=probes)

def project(ref,b,n):
    mid=b[32]
    # Along the guide, successive control columns do not have to be equally spaced.
    transverse=(b[33,0]-b[32,0])*.5
    longitudinal=unit(np.cross(n,transverse))
    if (mid[-1]-mid[0])@longitudinal<0:longitudinal=-longitudinal
    grid=mid@longitudinal
    if (np.diff(grid)<=1.e-7).any():return None
    check(np.allclose(b,mid+np.arange(-64,65,2)[:,None,None]*transverse)and
          abs(dot(n,transverse))<1.e-8 and abs(length(transverse)-1.)<1.e-8,'Parallel rays')
    uv=ref.points@longitudinal
    select=(uv.min(1)>=grid[0]-1.e-7)&(uv.max(1)<=grid[-1]+1.e-7)&(abs(ref.normals@n)>=.5).all(1)
    idx=np.where(select)[0]
    p=ref.points[idx]
    col=np.searchsorted(grid,uv[idx],side='right').clip(1,len(grid)-1)-1
    f=np.clip((uv[idx]-grid[col])/(grid[col+1]-grid[col]),0.,1.)
    g=mid[col]+f[...,None]*(mid[col+1]-mid[col])
    y=(p-g)@transverse
    h=(p-g)@n
    ok=(abs(h)<=64.).all(1)&(abs(y)<=64.+1.e-7).all(1)&((y.min(1)>=2.-1.e-7)|(y.max(1)<=-2.+1.e-7))
    idx=idx[ok];p=p[ok];y=y[ok];h=h[ok];f=f[ok];col=col[ok]
    ans=intersect(ref.faces,p-h[...,None]*n,n)[0]if len(h)else np.empty_like(h)
    unique=(abs(ans-h)<.04).all(1)
    idx=idx[unique];y=y[unique]
    t=(y*.5+32).clip(0.,64.)
    row=np.minimum(np.floor(t).astype(int),63)
    small=(abs(y)<=24.+1.e-7).all(1)
    # Choose the inside quad also on the positive edge of the nominal v5 strip.
    row=np.where(small[:,None]&(row==44),43,row)
    return SimpleNamespace(idx=idx,band=np.stack([np.ones(len(idx),bool),(abs(y)>=26.-1.e-7).all(1),small]),
      row=row,col=col[unique],fx=f[unique],fy=t-row,h=h[unique],normal=ref.normals[idx])

def evaluate(g,b,n,p,other):
    check(g.shape==b.shape,'Grid shape')
    usable,normal,_,_,_=geometry(corners(g),other)
    index=p.row,p.col
    observed=usable[index].all(1)
    x=p.fx;y=p.fy
    if other:
        high=x+y>1
        weights=[np.maximum(0.,1-x-y),np.minimum(x,1-y),np.maximum(0.,x+y-1),np.minimum(1-x,y)]
    else:
        high=y>x
        weights=[1-np.maximum(x,y),np.maximum(x-y,0.),np.minimum(x,y),np.maximum(y-x,0.)]
    pred=corners(((g-b)@n)[...,None])[index][...,0]
    vals=(np.stack(weights,-1)*pred).sum(-1)
    matched=(abs(vals-p.h)<=4.+1.e-8).all(1)
    est=normal[p.row[:,-2:],p.col[:,-2:],high[:,-2:].astype(int)]
    agree=(abs(dot(est,p.normal))>=.7).all(1)
    return observed,observed&matched&agree

def output(env,r,m,slot,b,n):
    k=r['roll']
    j=slot%6;code=env.log[k,m][slot]
    check((r['id'],j)==(code['id'],code['trace']),'Order')
    p=env.root/'geometry'/k/m/(str(r['id'])+'-'+str(j)+'.npy')
    check(digest(p)==code['hash'],'Changed estimate')
    h=np.load(p,allow_pickle=False)
    if m=='Native':h=np.pad(h,((20,20),(0,0)),constant_values=np.nan)
    z=b+h[...,None]*n
    ok=((z>=0)&(z<=255)).all(-1)
    return np.where(ok[...,None],z,np.nan)

def revision(env,r,m,slot,original):
    k=r['roll']
    p=env.root/'edits'/k/(m+'-'+str(slot)+'.npz')
    u=env.ranks[k,m];rec=u['items'][slot]
    check(digest(p)==rec['digest'],'Proposed strip changed')
    with np.load(p,allow_pickle=False)as z:
        measured=z['measured']
        check(np.array_equal(z['before'],np.where(measured[...,None],original+r['origin'],-1.).astype('f4'))
           and np.array_equal(np.isfinite(original).all(-1),measured),'Original mesh registration')
        proposed=z['after']
    if slot in u['selected']:
        loc=env.root/'edits'/k/m/str(slot)/'revision.tifxyz'
        actual=np.stack([np.asarray(Image.open(loc/(axis+'.tif')))for axis in 'xyz'],-1)
        check(np.array_equal(actual,proposed),'Saved proposal differs')
    return np.where(measured[...,None],proposed-r['origin'],np.nan)

def pack(env,r,site,folder,i,other):
    ct=crop(env.root,r)
    ref=reference(env,r,site,other)
    keys=METHODS+['edit'+k for k in REVIEW]
    candidates=np.zeros((3,6,len(ref.area)),bool)
    codes=np.zeros((len(keys),2,6,len(ref.area)),bool)
    skip=[]
    for j,marks in enumerate(r['marks']):
        b,n=fixed14.plane(ct,np.asarray(marks)-r['origin'])
        prepared=project(ref,b,n)
        if prepared is None:
            skip.append(j)
            continue
        candidates[:,j,prepared.idx]=prepared.band
        for km,m in enumerate(METHODS):
            origin=output(env,r,m,i*6+j,b,n)
            def attach(idx,actual):
                a,c=evaluate(actual,b,n,prepared,other)
                codes[idx,0,j,prepared.idx]=a
                codes[idx,1,j,prepared.idx]=c
            attach(km,origin)
            if m in REVIEW:attach(keys.index('edit'+m),revision(env,r,m,i*6+j,origin))
    used=np.any(candidates[0],axis=0)
    saved=dict(area=ref.area[used],shape=ref.shape,positions=ref.index[used],
               codes=codes[...,used],eligible=candidates[...,used],skipped=np.array(skip,dtype=int))
    with folder.open('xb')as f:np.savez_compressed(f,**saved)
    with np.load(folder,allow_pickle=False)as z:
        check(all(np.array_equal(z[k],v)for k,v in saved.items()),'Quad readback')
    return digest(folder)

def run(env,folder,other):
    lock(folder/'inputs.json',dict(env.signature,alternate=other))
    rows={}
    t=perf_counter()
    for k,items in env.inputs.items():
        for i,r in enumerate(items):
            p=folder/(str(r['id'])+'.npz')
            receipt=p.with_suffix('.json')
            if not receipt.exists():
                s=pack(env,r,env.atlas[k][i],p,i,other)
                lock(receipt,dict(file=s,inputs=digest(folder/'inputs.json')))
            obj=read(receipt)
            check(obj['file']==digest(p)and obj['inputs']==digest(folder/'inputs.json'),'Partial output changed')
            rows[str(r['id'])]=obj['file']
        print(k,len(rows),round(perf_counter()-t,1),flush=True)
    lock(folder/'sealed.json',dict(signature=digest(folder/'inputs.json'),files=rows))

def tests():
    y,x=np.mgrid[-32:33,-12:13]
    b=np.stack([128+2*x,128+2*y,100+0*y],-1).astype(float)
    n=np.array([0.,0.,1.])
    yy,xx=np.mgrid[-10:11,-9:10]
    base=np.stack([128+2*xx,128+2*yy,100+0*yy],-1).astype(float)
    q=corners(base).reshape(-1,4,3)
    for other in (False,True):
        good,norm,area,u,v=geometry(q,other)
        check(good.all()and np.all(area==4.),'Flat area')
        p=np.concatenate([q,u.mean(1,keepdims=True),v.mean(1,keepdims=True)],1)
        r=SimpleNamespace(points=p,normals=norm,faces=np.concatenate([u,v]))
        x=project(r,b,n)
        check(len(x.idx)==324 and x.band[-1].all()and not x.band[1].any(),'Known uniform grid')
        for delta,expected in [(0.,True),(4.,True),(4.2,False),(-4.2,False)]:
            seen,hits=evaluate(b+delta*n,b,n,x,other)
            check(seen.all()and np.all(hits==expected),'Signed error')
        folded=b.copy();folded[:,2]=folded[:,0]
        check(project(r,folded,n)is None,'Doubled-back guide')
        r.faces=np.concatenate([r.faces,r.faces+n*17])
        check(len(project(r,b,n).idx)==0,'Duplicate A intersection')
    print('Area, signs, guide exclusion, folds and duplicate-ray checks passed',flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['test','measure'])
    p.add_argument('--alternate',action='store_true')
    p.add_argument('--root',type=Path)
    a=p.parse_args()
    tests()
    if a.phase=='test':return
    env=inputs(a.root)
    run(env,a.root/('area_other'if a.alternate else'area_main'),a.alternate)
if __name__=='__main__':main()
