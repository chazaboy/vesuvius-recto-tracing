"""Rebuild registered ATLAS holes, solve on masked inputs and grade in a separate process."""
from pathlib import Path
import argparse,sys,json,hashlib,re,os,time,zlib
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import rc14
import numpy as np
from scipy import ndimage as nd
from PIL import Image
import collar14,tifxyz_infill
from io14 import ensure,read,sha
if not __debug__:raise RuntimeError('Checks are required. Do not use optimized Python.')
CT='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
MESH='https://dl.ash2txt.org/datasets/surfaces/ATLAS-15k_surfaces_cleaned/'
DATA=read(D/'gap_inputs.json')
SITES=[v for f in DATA['rolls'].values()for v in f['sites']]
def digest(blob):return hashlib.sha256(blob).hexdigest()
def getfile(path,url,sig,network,compressed=False):
    maximum=128**3
    if path.exists():
        ensure(path.is_file()and path.stat().st_size<=maximum+10000,'Unexpected size')
        blob=path.read_bytes()
        if compressed:
            dec=zlib.decompressobj()
            blob=dec.decompress(blob,maximum+1)
            ensure(dec.eof and not dec.unused_data,'Invalid compressed tile')
        ensure(digest(blob)==sig,'Changed source '+str(path))
    else:
        ensure(network,'Missing cached file '+str(path))
        import requests
        with requests.get(url,stream=True,headers={'Accept-Encoding':'identity'},timeout=(12,60))as response:
            response.raise_for_status()
            blob=response.raw.read(maximum+1,decode_content=True)
        ensure(len(blob)<=maximum and digest(blob)==sig,'Atlas or CT mismatch '+url)
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb')as f:f.write(zlib.compress(blob,1)if compressed else blob)
    return blob
def reference(root,r,fetch=False):
    k,name=r['roll'],r['key']
    handle=root/'refs'/name
    for n,s in r['references'].items():
        ensure(n in ('x.tif','y.tif','z.tif','mask.tif','meta.json'),'Check manifest')
        u=MESH+k+'/'+DATA['rolls'][k]['scan']+'/'+name+'/'+n
        getfile(handle/n,u,s,fetch)
    meta=read(handle/'meta.json')
    ensure(meta['grid_step_vx']==2 and meta['uuid']==name and meta['surface_side']=='recto','Wrong reference')
    def image(n):
        with Image.open(handle/(n+'.tif'))as f:return np.array(f)
    xyz=np.stack([image(c)for c in 'xyz'],-1)
    ensure(xyz.dtype==np.float32 and np.array_equal(image('mask')>0,(xyz>0).all(-1)),'Coordinates or support changed')
    return xyz
def blank(g):
    y,x=np.array(g.shape[:2])//2
    assert (g[y-60:y+61,x-60:x+61]>0).all()
    H=(np.abs(np.arange(-100,101))<40)
    ii,jj=np.indices((201,201))
    box=(ii-100+y>=0)&(ii-100+y<len(g))&(jj-100+x>=0)&(jj-100+x<g.shape[1])
    take=box&~(H[:,None]&H[None,:])
    outer=np.full((201,201,3),-1,'f4')
    outer[take]=g[y+ii[take]-100,x+jj[take]-100]
    outer[~(outer>0).all(2)]=-1
    grid=outer[40:161:2,40:161:2]
    hole=grid[...,0]<0
    assert hole.sum()==1521 and hole[11:50,11:50].all()and (outer[61:140,61:140]==-1).all()
    return outer
def tile(root,r,b,fetch):
    k=r['roll'];s=DATA['rolls'][k]
    ensure(re.fullmatch('[0-9]+/[0-9]+/[0-9]+',b),'Check CT id')
    url=CT+k+'/volumes/'+s['scan']+'.zarr/0/'+b
    val=getfile(root/'ct'/k/(b.replace('/','-')+'.z'),url,s['tiles'][b],fetch,True)
    ensure(len(val)==128**3,'Wrong CT size')
    return val
def check(r):
    ensure(re.fullmatch('PHerc[0-9]{4}',r['roll'])and re.fullmatch(r['roll']+'-x[0-9]+-y[0-9]+-z[0-9]+',r['key']),'Invalid location')
    ensure(re.fullmatch('[a-zA-Z0-9.-]+',DATA['rolls'][r['roll']]['scan']),'Invalid scan')
    ensure(1<=len(r['ct'])<=320,'Expected a single crop')
def prepare(root,r,fetch):
    a=blank(reference(root,r,fetch));path=root/'blind'/(r['key']+'.npy')
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb')as f:np.save(f,a,allow_pickle=False)
    ensure(sha(path)==r['sha'] and np.array_equal(np.load(path,allow_pickle=False),a),'Mismatch in masked input')
    for b in r['ct']:tile(root,r,b,fetch)
    print('Prepared',r['key'],len(r['ct']),'blocks',flush=True)
def load_ct(root,r,info):
    k=r['roll'];ids=r['ct']
    ijk=np.array([list(map(int,s.split('/')))for s in ids]);shape=np.ptp(ijk,axis=0)+1
    assert np.prod(shape)<=320
    a=np.zeros(tuple(shape*128),'u1')
    origin=ijk.min(0)
    support=np.zeros(shape,bool)
    def install(t):
        b,index=t
        if info['tiles'][b]is None:return
        data=tile(root,r,b,False)
        assert len(data)==128**3 and hashlib.sha256(data).hexdigest()==info['tiles'][b]
        a[tuple(slice(i*128,i*128+128)for i in index)]=np.frombuffer(data,'u1').reshape((128,)*3)
        support[tuple(index)]=True
    with ThreadPoolExecutor(3)as w:list(w.map(install,zip(ids,ijk-origin)))
    return a,origin[::-1]*128,support
def load(root,r):
    f=root/'blind'/(r['key']+'.npy');assert sha(f)==r['sha']
    q=np.load(f,allow_pickle=False)
    assert q.shape==(201,201,3) and (q[61:140,61:140]==-1).all()
    outer=q[::2,::2].copy()
    g=outer[20:81,20:81].copy();h=(g<0).all(2)
    assert h.sum()==1521 and h[11:50,11:50].all()and(g[~h]>0).all()
    return g,h,outer

class View:
    def __init__(self,data):
        self.val,self.origin,self.mask=data
        self.full=self.mask.all()
    def check(self,xy,limit=False):
        if not np.isfinite(xy).all():raise ValueError('bad probe')
        vox=xy.reshape(-1,3)[:,::-1]
        lo=np.floor(vox.min(0)).astype(int)
        hi=np.floor(vox.max(0)).astype(int)+2
        if (lo<0).any()or(hi>self.val.shape).any():raise ValueError('outside saved CT')
        if limit and np.prod(hi-lo)*self.val.itemsize>128*2**20:raise ValueError('PPT safety limit 128 MiB')
        if not self.full:
            bounds=tuple(slice(a//128,(b-1)//128+1)for a,b in zip(lo,hi))
            if not self.mask[bounds].all():
                p=np.floor(vox).astype('i4')
                buckets=p//128
                if not self.mask[tuple(buckets.T)].all():raise ValueError('missing support')
                edge=((p+1)%128==0).any(1)
                u=p[edge]
                for q in np.ndindex(2,2,2):
                    if not self.mask[tuple(((u+q)//128).T)].all():raise ValueError('missing interpolation support')
    def sample(self,xyz):
        pos=xyz-self.origin
        self.check(pos,True)
        return nd.map_coordinates(self.val,np.moveaxis(pos[...,::-1],-1,0),order=1,output='f4',prefilter=False)

def upstream(code,method):
    if method not in ('Mend','PPT','PPT-wide'):return
    name='mend' if method=='Mend'else 'papyrus-profile-transport'
    spec=DATA['source'][name]
    ensure(code is not None,'Use --external with a verified checkout of '+spec['project']+' at '+spec['rev'])
    p=code.resolve()
    for fn,h in spec['hashes'].items():ensure(sha(p/fn)==h,'Upstream mismatch '+fn)
    sys.path.insert(0,str(p))
    if method=='Mend':
        from recto import guard,solver,volume
        def solve(g,h,data):
            ct,org,mask=data
            a,b=volume.bounds(g[~h]);l=(a-org)[::-1];u=(b-org)[::-1]
            ensure((l>=0).all()and(u<=ct.shape).all()and mask[tuple(slice(i//128,(j+127)//128)for i,j in zip(l,u))].all(),'Missing Mend context')
            sub=np.ascontiguousarray(ct[tuple(slice(i,j)for i,j in zip(l,u))]);sub.setflags(write=False)
            g.setflags(write=False)
            prop=guard.propose(g,sub,a)
            if solver.HARD.intersection(prop.flags):return None
            return prop.points
        return solve
    import wide,transport
    def solve(g,h,data):
        samp=View(data)
        try:
            if method=='PPT-wide':b=wide.polish(wide.extend(g,~h,h,samp,24),~h,h)
            else:b=transport.reconstruct(g,~h,h,samp)
        except ValueError:return
        result=g.copy();result[h]=b[h]
        return result
    return solve
def quality(dense):
    p=dense[20:101,20:101].astype('f8')
    a,b,c,d=p[:-1,:-1],p[:-1,1:],p[1:,1:],p[1:,:-1]
    n=np.cross(b-a,d-a);m=np.cross(d-c,b-c)
    return int(np.count_nonzero(((n*m).sum(2)<=0)|(np.minimum(np.linalg.norm(n,axis=2),np.linalg.norm(m,axis=2))<.4)))
def fit(method,g,h,data,field,solver):
    if solver:return solver(g.copy(),h.copy(),data)
    prop=tifxyz_infill.repair(g,tifxyz_infill.Config(max_nodes=2500))
    if not np.array_equal(h,prop.inferred):return
    b=prop.xyz
    if method in ('RC14','RC14-depth'):
        import fastfield,stability14,tensor14,refine14
        weights,_=stability14.influence(b,~h,h,4.)
        if weights.max()>.0001:
            new,_=fastfield.adjust(field,*data,b,~h,h,4.)
            b,_=stability14.blend(b,~h,h,4.,new,refine14.verify)
        if method=='RC14':b,_=tensor14.refine(data,prop.xyz,b,~h,h)
    return b
def infer_one(a,r,field,solver,readers):
    t=time.perf_counter()
    g,h,outer=load(a.root,r)
    data=load_ct(a.root,r,DATA['rolls'][r['roll']])
    saved=g.copy()
    b=fit(a.method,g,h,data,field,solver)
    rec=dict(site=r['key'],roll=r['roll'],method=a.method,declined=b is None)
    out={}
    if b is not None:
        ensure(np.array_equal(g,saved)and np.array_equal(b[~h],g[~h])and np.isfinite(b).all()and (b>0).all(),'Invalid repair')
        outer[20:81,20:81]=b
        p,n,v=collar14.native_grid(outer,4,0.)
        i,j=np.mgrid[0:121,0:121]*.5
        dense=np.stack([nd.map_coordinates(x,[i,j],order=1,prefilter=False)for x in b.transpose(2,0,1)],-1)
        ensure(np.array_equal(dense[::2,::2],b),'Interpolation mismatch')
        ct,v=collar14.planes(data,p,n,v)
        ensure(ct.shape==(21,384,384)and not ct[:,~v].any(),'Unsupported CT')
        rec.update(measured=int(v.sum()),inner=int(v[112:272,112:272].sum()),bad=quality(dense),raw=digest(ct.tobytes()))
        out.update(dense=dense[21:100,21:100].copy(),valid=v)
        if readers and v.any():
            import ink14
            s,m=ink14.inference(ct,v,readers,ink14.NAMES,'both')
            ensure(s.shape==(2,384,384)and np.isfinite(s).all()and not s[:,~v].any(),'Invalid scores')
            out.update(scores=s);rec['passes']=int(m.sum())
    entry=a.out/(r['key']+'.npz')
    with entry.open('xb')as dst:np.savez(dst,**out)
    with np.load(entry,allow_pickle=False)as z:
        ensure(set(z.files)==set(out)and all(np.array_equal(z[k],v)for k,v in out.items()),'Readback failed')
    rec['archive']=sha(entry);rec['seconds']=time.perf_counter()-t
    return rec
def infer(a,items):
    from contextlib import nullcontext
    a.out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    solver=upstream(a.external,a.method)
    readers=field=None
    scope=nullcontext()
    if a.method in ('RC14','RC14-depth')or a.weights:
        import torch
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.deterministic=True
        scope=torch.inference_mode()
    with scope:
        if a.method in ('RC14','RC14-depth'):
            import refine14
            field=refine14.read_model(a.device)
        if a.weights:
            import ink14
            readers=ink14.engines(ink14.checkpoints(a.weights,ink14.NAMES),a.device,True)
        seal=dict(setup=time.perf_counter()-started,method=a.method,readers=bool(readers),rows=[])
        totals={}
        for r in items:
            rec=infer_one(a,r,field,solver,readers)
            k=r['roll']
            totals[k]=totals.get(k,0.)+rec['seconds']
            rec['elapsed']=totals[k]
            seal['rows'].append(rec)
            print(r['key'],a.method,round(rec['seconds'],3),'s',rec.get('measured',0),'measured',flush=True)
        with (a.out/'complete.json').open('x')as f:json.dump(seal,f,allow_nan=False,indent=1)
def grade(a):
    seal=read(a.out/'complete.json');rows=seal['rows']
    table={r['key']:r for r in SITES}
    ensure(rows and len(set(b['site']for b in rows))==len(rows),'Repeated or empty selection')
    for rec in rows:
        check(table[rec['site']])
        ensure(rec['archive']==sha(a.out/(rec['site']+'.npz'))and rec['method']==seal['method'],'Modified output')
    totals={};verified=0
    for rec in rows:
        r=table[rec['site']];k=r['roll']
        ref=reference(a.root,r);cy,cx=np.asarray(ref.shape[:2])//2
        target=ref[cy-39:cy+40,cx-39:cx+40].astype('f8')
        expected=r['check'][rec['method']]
        ok=(rec.get('raw')==expected.get('raw')and rec['declined']==(expected['count']==0))
        verified+=int(ok)
        n=far=whole=full=joint=n2=0
        if not rec['declined']:
            with np.load(a.out/(rec['site']+'.npz'),allow_pickle=False)as z:
                dist=np.linalg.norm(z['dense']-target,axis=-1)
                ensure(dist.shape==(79,79)and np.isfinite(dist).all(),'Dense coordinates')
                v=z['valid'];ensure(v.shape==(384,384)and v.sum()==rec['measured'],'Support')
                if seal['readers']and v.any():
                    s=z['scores'];ensure(s.shape==(2,384,384)and not s[:,~v].any()and np.isfinite(s).all(),'Reader map')
                    joint=1
                n2=int((dist<=4).sum());dist=dist[1::2,1::2];n=int((dist<=4).sum());far=int((dist>8).sum())
                full=int(n==1521)
                whole=int(full and rec['bad']==0 and v[112:272,112:272].all())
        for lim in (5,60,None):
            if lim and rec['elapsed']>lim:continue
            t=totals.setdefault(str(lim or 'all'),np.zeros(7,'i8'))
            t+=[1,n,far,n2,full,whole,joint*whole]
        print(k,r['key'],'right',n,'far',far,'complete',whole,'reader+complete',joint*whole,'same CT',ok)
    print('Verified CT hashes or matched refusals',verified,'/',len(rows))
    print('Time / sites, right, >8, right at pitch 2, all nodes, +support and cells, +Readers')
    for k,v in totals.items():print(k,*v.tolist())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=['prepare','infer','grade'])
    p.add_argument('--root',type=Path,required=True,help='Local data cache')
    p.add_argument('--out',type=Path,help='Fresh output directory for inference, existing directory for grading')
    p.add_argument('--site',type=int,action='append',help='One or more zero-based sites, default all')
    p.add_argument('--fetch',action='store_true',help='Allow prepare to download missing registered public sources')
    p.add_argument('--method',choices=['Infill','RC14','RC14-depth','Mend','PPT','PPT-wide'],default='RC14')
    p.add_argument('--external',type=Path,help='Trusted checkout of the external solver, if used')
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    p.add_argument('--weights',type=Path,help='Add all four pinned Readers and both orders to the replay')
    a=p.parse_args()
    if a.step!='prepare'and (a.fetch or not a.out):p.error('infer / grade need --out and cannot fetch')
    if a.step=='grade':return grade(a)
    wanted=set(a.site or range(len(SITES)))
    if not wanted.issubset(set(range(len(SITES)))):p.error('Invalid site')
    items=[r for i,r in enumerate(SITES)if i in wanted]
    for r in items:check(r)
    if a.step=='prepare':
        for r in items:prepare(a.root,r,a.fetch)
    else:infer(a,items)
if __name__=='__main__':main()
