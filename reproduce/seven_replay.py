"""Replay seven-mark unrolling with a held-out reference band. This is an accuracy replay."""
import json,sys,types,itertools,argparse,os,time
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import gap_replay as raw
from gap_replay import ensure,np,nd,sha,read
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
import torch
import seven_loader as lib,turn_replay as turns
import front14 as front,march14,ink14
from mask_normalize import normalize
ARM=['VILLA','v5','RC14','VILLA_all','mounted','arc']
def write(f,d):
    with f.open('x')as h:json.dump(d,h,indent=1,allow_nan=False)
def allkeys(row):
    coords=np.array([list(map(int,q.split('/')))for q in row['ct']])
    keys=['/'.join(map(str,key))for key in itertools.product(*(range(a,b+1)for a,b in zip(coords.min(0),coords.max(0))))]
    ensure(len(keys)<=320,'Oversized crop')
    return dict(row,ct=keys)
def data():
    for roll,extra in lib.DOC['corners'].items():
        tiles=raw.DATA['rolls'][roll]['tiles']
        ensure(not set(extra)&set(tiles),'Repeated native CT block')
        tiles.update(extra)
    for i,name,axis,sig in lib.DOC['sites']:
        r=raw.SITES[i];raw.check(r)
        ensure(r['key']==name,'Unexpected site')
        yield allkeys(dict(r,id=i,axis=axis,marks=sig))
def prepare(a,r):
    z=raw.reference(a.root,r,a.fetch)
    if r['axis']:z=z.transpose(1,0,2)
    y,x=np.array(z.shape[:2])//2
    points=z[y,x-90:x+91:30].astype('f8')
    ensure(points.shape==(7,3) and (points>0).all(),'Seven distinct measurements required')
    p=a.root/'seeds'/f"{r['id']:03}.json"
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():write(p,points.tolist())
    ensure(sha(p)==r['marks']and np.array_equal(read(p),points),'Different seeds')
    for b in r['ct']:raw.tile(a.root,r,b,a.fetch)
    print('prepared',r['id'],len(r['ct']),flush=True)
def load(root,row):
    p=root/'seeds'/f"{row['id']:03}.json"
    ensure(sha(p)==row['marks'],'Different seeds')
    ct,org,support=raw.load_ct(root,row,raw.DATA['rolls'][row['roll']])
    return ct,support,org,np.array(read(p))-org
def sequential(net,slab,tracks,ensemble):
    # Same three V5 calls and mirror operations. Batch sequentially for a 16 GB GPU.
    from surface_context_data import planes
    from surface_spatial_net import reflect_columns
    assert ensemble==3
    # Upstream's along-guide mixing radii sum to five columns.
    # Give each chunk eight columns of context and keep its center only.
    out=np.empty((slab.shape[0],slab.shape[1],slab.shape[2]-20,3),'f4')
    def run(z):return net(z)[0,:,:3].softmax(dim=1)
    for lo in range(0,slab.shape[1],16):
        hi=min(slab.shape[1],lo+16)
        left=max(0,lo-8)
        cols=np.arange(left,min(slab.shape[1],hi+8))
        z=torch.from_numpy(planes(slab,tracks,columns=cols))[None].to(next(net.parameters()).device)
        m=run(z)
        m=m+run(z.flip(-1)).flip(-1)
        m=m+run(reflect_columns(z)).flip(0)
        out[:,lo:hi]=(m[lo-left:hi-left,:,:,10:-10]/3).permute(2,0,3,1).cpu().numpy()
        del z,m
    return out
def bound(fun,**extra):
    f=types.FunctionType(fun.__code__,dict(fun.__globals__,**extra),fun.__name__,fun.__defaults__,fun.__closure__)
    f.__kwdefaults__=fun.__kwdefaults__
    return f
def memory_profile(ct,p,width):
    # Upstream profile arithmetic verbatim, normalising only queried vectors.
    # comparisons=False skips its unrelated independent surface baseline.
    import surface_grow as sg
    seeds=[]
    def keep(vol,anchors,w,step):
        g,n=sg.seed_grid(vol,anchors,w,step)
        seeds.extend([g,n])
        return g,n
    class Profiles:
        def __init__(self,windows):self.windows=windows
        def __getitem__(self,idx):return sg.normalized(self.windows[idx])
    def stream(vol,positions):
        if positions.ndim!=4 or len(positions)<=4:return sg.sample(vol,positions)
        out=np.empty(positions.shape[:-1],'f4')
        for i in range(0,len(positions),4):
            out[i:i+4]=sg.sample(vol,positions[i:i+4])
        return out
    u=bound(s.grow,sample=stream,seed_grid=keep,normalized=Profiles)(ct,p,width,2,comparisons=False)
    base,n=seeds
    slab,tracks=bound(s.v5.trace_inputs,sample=stream)(ct,u,base,n,width,2)
    return u,base,n,slab,tracks
def v5fit(ct,p,net,width=160,check=False):
    u,base,n,slab,tracks=memory_profile(ct,p,width)
    classes=sequential(net,slab,tracks,s.cfg.ensemble)
    h=s.v5.decode(classes,*s.v5.context_arrays(slab,tracks),s.cfg)
    result=s.v5.mesh_from_offsets(ct,base,n,h)
    if check:
        v,b,_,w=s.grow(ct,p,width,2,comparisons=True)
        assert all(np.array_equal(left,right,equal_nan=True)for left,right in ((u,v),(base,b),(n,w)))
        x,y=s.v5.trace_inputs(ct,v,b,w,width,2)
        assert np.array_equal(slab,x,equal_nan=True)and np.array_equal(tracks,y,equal_nan=True)
        scores=s.v5.potential(net,x,y,s.cfg.ensemble)
        g=s.v5.track_surface(ct,v,b,w,width,2,model=net,decoder=s.cfg)
        print('v5 sample check',float(abs(scores-classes).max()),float(np.nanmax(abs(g-result))),flush=True)
        assert np.allclose(scores,classes,atol=1.e-4)and np.allclose(g,result,equal_nan=True,atol=.002,rtol=0)
    return result
def villa_extend(vol,marks,tab,threshold):
    dense=CubicSpline(np.arange(7),marks,bc_type='natural')(np.arange(181)/30.)
    f=front.frame(vol,dense)[1][::30]
    grids=[];weights=[];confs=[]
    for sign in (-1,1):
        g,p,keep=lib.predict(tab,vol,marks,sign*f)
        if threshold:
            reach=np.ones(keep.shape[1],bool)
            for i in range(1,len(p)):
                reach=tab[0]._reach_row(p[i]>tab[1].trace.confidence_threshold,reach)
                if not reach.any():
                    keep[i:]=False;break
            keep=tab[0].connected_keep(np.where(keep,p,0.),tab[1].trace.confidence_threshold)
        else:keep[:]=True
        # Re-sample on a common 2-voxel raster by bilinear interpolation.
        # Missing corners are never filled across.
        assert g.shape[1:]==(37,3)
        yy,xx=np.mgrid[:81,:181]
        uv=np.stack([yy/10,xx/5])
        v=nd.map_coordinates(keep.astype('f4'),uv,order=1,prefilter=False)>.999999
        q=np.stack([nd.map_coordinates(m,uv,order=1,prefilter=False)for m in g.transpose(2,0,1)],-1)
        q[~v]=np.nan
        grids.append(q)
        pad=np.zeros((9,37),'f4');pad[:len(p)]=p
        confs.append(pad)
    result=np.concatenate([grids[0][:0:-1],grids[1]])
    return result,dict(confidence=np.stack(confs))
def predict(method,models,ct,mask,p):
    if method.startswith('VILLA'):return villa_extend(ct,p,models['sheet'],method=='VILLA')
    if method=='v5':
        return v5fit(ct,p,models['v5']),{}
    line=CubicSpline(np.arange(7),p,bc_type='natural')(np.linspace(0.,6.,24))
    fn=march14.run if method=='arc'else front.run
    q,f,r,n=fn(ct,line,models[method],width=160,support=mask,half=True)
    return q,dict(flags=f)
def local(g,v,center=None,size=384):
    cy,cx=np.array(v.shape)//2 if center is None else center
    r=size//2
    y,x=np.mgrid[-r-2:r+2,-r-2:r+2].astype('f4')*.5
    uv=np.stack([y+cy,x+cx])
    ok=nd.map_coordinates(v.astype('f4'),uv,order=1,prefilter=False)==1.
    base=np.stack([nd.map_coordinates(z,uv,order=1,prefilter=False)for z in np.moveaxis(g,-1,0)],-1)
    u=(base[2:-2,4:]-base[2:-2,:-4])*.25
    w=(base[4:,2:-2]-base[:-4,2:-2])*.25
    n=np.cross(u,w);area=np.linalg.norm(n,axis=-1)
    lengths=[np.linalg.norm(t,axis=-1)for t in [u,w]]
    valid=(nd.minimum_filter(ok,5)[2:-2,2:-2]&(area>.45)&(area<1.7)
        &(np.minimum(*lengths)>.57)&(np.maximum(*lengths)<1.52))
    n/=np.maximum(area[...,None],1.e-5)
    q=base[2:-2,2:-2].copy();q[~valid]=-1
    return q,n,valid
def batch(engine,tiles):
    # Four spatial flips exactly as in the previous first-read surveys.
    groups=[np.stack(tiles)]
    for a in [(2,),(3,),(2,3)]:groups.append(np.flip(groups[0],axis=a))
    o=engine.run(np.concatenate(groups))
    p,q,r,z=np.split(o,4)
    return (p+q[:,::-1]+r[:,:,::-1]+z[:,::-1,::-1])*.25
def raster(g):
    v=np.isfinite(g).all(-1)
    return local(np.where(v[...,None],g,-1.).astype('f8'),v)
def view(g,ct,mask,reader):
    q,n,v=raster(g)
    low=np.floor(q-10*abs(n)).astype('i4')[...,::-1]
    high=np.floor(q+10*abs(n)).astype('i4')[...,::-1]+1
    v&=np.all((low>=0)&(high<ct.shape),axis=-1)
    for side in np.ndindex(2,2,2):
        coords=np.where(side,high[v],low[v])
        v[v]=mask[tuple(coords.T//128)]
    vol=np.zeros((21,384,384),'u1')
    if v.any():
        pt=q[v];normal=n[v]
        for i in range(21):
            vol[i,v]=np.maximum(nd.map_coordinates(ct,(pt+(i-10)*normal)[:,::-1].T,order=1,prefilter=False),1)
    probs=np.zeros((2,384,384),'u1')
    if v.any()and reader is not None:
        y=normalize(vol[2:19])
        f=batch(reader,[y[::-1],y])
        assert np.isfinite(f).all()
        probs[:,v]=(np.clip(f[:,v],0,1)*255).astype('u1')
    return dict(valid=v,plane=vol[10],scores=probs)
def ground(root,row):
    z=raw.reference(root,row).astype('f8')
    if row['axis']:z=z.transpose(1,0,2)
    y,x=np.array(z.shape[:2])//2
    assert np.array_equal(z[y,x-90:x+91:30],read(root/'seeds'/f"{row['id']:03}.json"))
    dy,dx=np.meshgrid(np.r_[-64:-15:2,16:65:2],np.arange(-60,61,2),indexing='ij')
    valid=(z>0).all(2)
    n=np.cross(np.gradient(z,axis=1),np.gradient(z,axis=0))
    n/=np.maximum(1.e-8,np.linalg.norm(n,axis=-1))[...,None]
    j,i=dy+y,dx+x
    measured=nd.minimum_filter(valid,3,mode='constant')
    ok=measured[j,i]
    assert ok.sum()>1000
    edge=nd.distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]
    return z[j,i][ok],n[j,i][ok],abs(dy[ok])>=40,z[valid],edge[valid]
def render(g):
    v=np.isfinite(g).all(-1)
    cy,cx=np.array(v.shape)//2
    y,x=np.mgrid[-194:194,-194:194].astype('f4')*.5
    uv=np.stack([y+cy,x+cx])
    interp=lambda img:nd.map_coordinates(img,uv,order=1,prefilter=False)
    q=np.stack([interp(z)for z in np.where(v[...,None],g,-1.).transpose(2,0,1)],-1)
    u=(q[2:-2,4:]-q[2:-2,:-4])*.25;w=(q[4:,2:-2]-q[:-4,2:-2])*.25
    n=np.cross(u,w)
    n/=np.maximum(1.e-8,np.linalg.norm(n,axis=-1))[...,None]
    return q[2:-2,2:-2],n
def ratings(filename,r,target):
    q,n,remote,ref,edge=target
    assert sha(filename)==r['sha']
    with np.load(filename,allow_pickle=False)as t:
        valid=t['valid']
        assert valid.sum()==r['measured']and t['scores'].shape==(2,384,384)and not t['scores'][:,~valid].any()
        mesh=t['grid']
        z,h=render(mesh)
    if valid.any():
        d,i=cKDTree(z[valid]).query(q)
        ok=d<=4
        normal=abs((n*h[valid][i]).sum(axis=-1))
        m=valid&((np.indices(valid.shape)%2)==0).all(0)
        near,ids=cKDTree(ref).query(z[m])
        use=edge[ids]>8
        inverse=[int(use.sum()),int(((near<=4)&use).sum()),int(((near>8)&use).sum())]
    else:
        ok=np.zeros(len(q),bool);normal=np.zeros(len(q));d=np.full(len(q),np.inf)
        inverse=[0]*3
    return dict(points=len(q),remote=int(remote.sum()),hit=int(ok.sum()),aligned=int((ok&(normal>=.7)).sum()),
        distant=int((remote&ok).sum()),over8=int((d>8).sum()),absent=int((d>16).sum()),seen=int((d<=16).sum()),
        inverse=inverse[0],inverse4=inverse[1],inverse8=inverse[2],read=int(valid.any()),**r),dict(yes=ok,available=d<=16,remote=remote)

def nets(a):
    global s
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    if a.method.startswith('VILLA'):return {'sheet':lib.load(a.tracer,a.device)}
    if a.method in ['RC14','arc']:
        return {a.method:turns.guidenet.load(D.parent/'core14/native-guide/guide-16000.npz',a.device)}
    ensure(a.with_v5 is not None,'Supply --with-v5')
    ext=turns.models(a)
    s=turns.s
    ext['original'].to(a.device)
    return {'v5':ext['original'],'mounted':ext['mounted']}
@torch.inference_mode()
def run(a,rows):
    root=a.out
    ensure(root is not None and a.method,'Specify --out and --method')
    models=nets(a)
    reader=ink14.engines(ink14.checkpoints(a.weights,['v3']),a.device,False)['v3']if a.weights else None
    root.mkdir(exist_ok=False,parents=True)
    receipts=[]
    for r in rows:
        i=r['id'];t=time.perf_counter()
        ct,mask,origin,marks=load(a.root,r)
        try:
            g,meta=predict(a.method,models,ct,mask,marks)
            result=dict(grid=g+origin,**meta,**view(g,ct,mask,reader))
            error=''
        except (ValueError,ArithmeticError)as exc:
            result=dict(grid=np.full((1,1,3),np.nan),valid=np.zeros((384,384),bool),scores=np.zeros((2,384,384),'u1'))
            error=str(exc)
        path=root/f'{i:03}.npz'
        with path.open('xb')as h:np.savez(h,**result)
        with np.load(path,allow_pickle=False)as z:ensure(all(np.array_equal(z[k],q,equal_nan=True)for k,q in result.items()),'Output mismatch')
        receipts.append(dict(id=i,measured=int(result['valid'].sum()),sha=sha(path),error=error))
        print('prediction',i,round(time.perf_counter()-t,3),error,flush=True)
        del ct,mask
    write(root/'manifest.json',dict(method=a.method,reader=bool(reader),rows=receipts))
def grade(a,rows):
    report=read(a.out/'manifest.json')
    table={r['id']:r for r in report['rows']}
    ratings_by_id={}
    for row in rows:
        j=row['id']
        if j not in table:continue
        item,_=ratings(a.out/f'{j:03}.npz',table[j],ground(a.root,row))
        ratings_by_id[j]=item
    ensure(len(ratings_by_id)==len(table)>0,'Incomplete evaluation')
    names=['points','hit','remote','distant','aligned','over8','absent','inverse','inverse4','inverse8']
    print(report['method'],len(table),{k:sum(a[k]for a in ratings_by_id.values())for k in names})
    dst=a.out/'evaluation.json'
    if not dst.exists():write(dst,list(ratings_by_id.values()))
    ensure(read(dst)==list(ratings_by_id.values()),'Evaluation differs')
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=['prepare','run','grade'])
    cli.add_argument('--root',required=True,type=Path,help='Shared ATLAS and CT cache. Also used by gap_replay.py')
    cli.add_argument('--tracer',type=Path,help='Isolated cache for the optional official VILLA seven-point comparison')
    cli.add_argument('--fetch',action='store_true',help='Get missing data in prepare only. With --tracer, includes trusted external code and model.')
    cli.add_argument('--site',type=int,choices=range(21))
    cli.add_argument('--method',choices=ARM)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--weights',type=Path,help='Supply V3 for the paired score pass. Omit for geometry only.')
    cli.add_argument('--with-v5',type=Path,help='Pinned Scroll Trace source')
    cli.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=cli.parse_args()
    rows=[r for r in data()if a.site is None or r['id']==a.site]
    if a.phase=='prepare':
        if a.tracer:lib.inspect(a.tracer,a.fetch)
        for r in rows:prepare(a,r)
    elif a.phase=='run':
        ensure(not a.method or not a.method.startswith('VILLA')or a.tracer is not None,'Supply --tracer')
        run(a,rows)
    else:grade(a,rows)
if __name__=='__main__':main()
