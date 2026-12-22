"""Replay turn contacts on locally held PHerc0332 20251211183505 level-2 data.
Fetch is optional, limited to the pinned public paths, and never sends local content.
"""
import sys,types,itertools,zlib,json,hashlib,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs import HERE,BASE,require,note,locate,sha,np
import torch,guidenet,front14,relax,constraints14
from scipy.spatial import cKDTree
MAN=json.loads((HERE/'turn_inputs.json').read_bytes())
extension=HERE/'turn3_inputs.json'
if extension.is_file():
    other=json.loads(extension.read_bytes())
    for section in ('lines','blocks','cohorts'):
        require(not set(MAN[section]).intersection(other[section]),'Repeated station or block')
        MAN[section].update(other[section])
G=np.array([-1,0,1,2])
H=np.r_[-6:-1,3:8]
def secure(folder,rel,signature,size,fetch,alternative=None,volume=False):
    p=folder/rel
    require(p.resolve().is_relative_to(folder.resolve()),'Bad local path')
    if p.exists():data=p.read_bytes()
    elif rel=='umbilicus/umbilicus.json'and (folder/'axis.json').is_file():data=(folder/'axis.json').read_bytes()
    elif alternative and (folder/alternative).is_file():
        data=zlib.decompress((folder/alternative).read_bytes())
    elif volume and hashlib.sha256(bytes(size)).hexdigest()==signature:
        data=bytes(size)
    elif fetch:
        import urllib.request
        url=MAN['volume'if volume else'source']+rel
        prefix=('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/'if volume else 'https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/')
        require(url.startswith(prefix)and '..'not in rel,'Source mismatch')
        with urllib.request.urlopen(url,timeout=60)as r:
            require(r.status==200 and r.geturl()==url,'Unexpected response')
            data=r.read(size+1)
        require(len(data)==size and hashlib.sha256(data).hexdigest()==signature,'Source digest mismatch')
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb')as f:f.write(data)
    else:raise FileNotFoundError(p)
    require(len(data)==size and hashlib.sha256(data).hexdigest()==signature,'Unexpected input '+rel)
    return data
def document(args,record,alt):
    return json.loads(secure(args.lines,record['source'],record['sha'],record['size'],args.fetch,alt))
def load_line(args,i):
    v=document(args,MAN['lines'][str(i)],f's{i:02}.z')
    require(v['sequence']==i+1000,'Unexpected slice')
    c=np.asarray([r['position']for r in v['control_points']],float)/4.
    return v,c
def competitors(v,c,axis,g,turn):
    p=np.asarray(v['line_points'],float)/4.
    d,j=cKDTree(p).query(c)
    require(d.max()==0. and np.all(np.diff(j)>0),'Unregistered points')
    z=[r['z']for r in axis]
    x,y=[p[:,k]-np.interp(p[:,2],z,[r[name]for r in axis])for k,name in enumerate(['x','y'])]
    a=np.unwrap(np.arctan2(y,x))/(2*np.pi)
    a=(a-a[0])*np.sign(a[-1]-a[0])
    t=a[j]
    competitors=[];keep=[]
    for q in g+H:
        others=[];accept=[]
        for rel in range(-turn,3-turn):
            if not rel:continue
            sel=np.flatnonzero(abs(a-(t[q]+rel))<=.10)
            ix=sel[np.argmin(np.sum((p[sel]-c[q])**2,axis=1))]
            others.append(p[ix]);accept.append(abs(abs(a[ix]-t[q])-1)<=.10)
        competitors.append(others);keep.append(accept)
    require(np.all(np.any(keep,1)),'Unavailable comparison')
    return c[g+H],np.array(competitors),np.array(keep)
def volume(args,center):
    at=np.floor(center[::-1]/128).astype(int)-1
    ct=np.empty((384,384,384),'u1')
    for offset in itertools.product(range(3),repeat=3):
        key=list(map(str,at+np.array(offset)))
        code='-'.join(key)
        data=secure(args.volume,'/'.join(key),MAN['blocks'][code],128**3,args.fetch,code+'.z',True)
        ct[tuple(slice(i*128,(i+1)*128)for i in offset)]=np.frombuffer(data,'u1').reshape(128,128,128)
    return ct,at[::-1]*128
class Mounted:
    def __init__(self,model):self.net=model
    def parameters(self):return self.net.parameters()
    def offset_adapter(self,x,z):
        m=z.shape[1];assert x.shape==(49,2*m-1,69)
        slab=x[::2,::2].astype('f8')
        g=np.zeros((25,m,3),'f8');g[:,:,2]=34.
        g[...,1],g[...,0]=np.indices((25,m))
        axis=np.array([0.,0.,1.])
        marks=np.flatnonzero(z[0])
        rail=np.zeros((len(marks),3));rail[:,0]=marks*2.
        a=np.ascontiguousarray(slab.transpose(2,0,1),dtype='u1')
        # Use the upstream rail profile search and height prior without re-running
        # the flat global plane fit. Grid radii are exactly 24 and 34 voxels.
        def seed_grid(*args):return g,axis
        def joint(*args):return z[1].astype('f8')
        func=s.grow
        env=dict(func.__globals__,seed_grid=seed_grid,connect_anchors=joint)
        trace=types.FunctionType(func.__code__,env,func.__name__,func.__defaults__,func.__closure__)
        trace.__kwdefaults__=func.__kwdefaults__
        profile,base,_,normal=trace(a,rail,24,2,comparisons=True)
        x0,f=s.features.trace_inputs(a,profile,base,normal,24,2)
        assert np.array_equal(x0,slab)
        params=s.v5.context_arrays(x0,f)
        h=s.v5.decode(s.v5.potential(self.net,x0,f,s.cfg.ensemble),*params,s.cfg)
        assert np.isfinite(h).all()and np.max(abs(h[12]-z[1]))<.001
        return h,1
def triangles(y):
    p,q,r,s=y[:-1,:-1],y[:-1,1:],y[1:,1:],y[1:,:-1]
    ok=np.isfinite(np.stack([p,q,r,s],0)).all((0,3))
    a,b,c=[np.concatenate([u[ok],v[ok]])for u,v in [(p,p),(q,r),(r,s)]]
    return a,b,c
def dot(a,b):return (a*b).sum(-1)
def segment2(x,e):
    t=np.clip(dot(x,e)/np.maximum(dot(e,e),1.e-20),0,1)
    q=x-t[...,None]*e
    return dot(q,q)
def tri_distance(chart,z):
    a,b,c=triangles(chart)
    if not len(a):return np.full(len(z),np.inf)
    u=b-a;v=c-a
    uu=dot(u,u);vv=dot(v,v);uv=dot(u,v)
    det=uu*vv-uv**2
    values=[]
    for j in range(0,len(z),16):
        x=z[j:j+16,None]-a
        xu=dot(x,u);xv=dot(x,v)
        p=(xu*vv-xv*uv)/np.maximum(det,1.e-20)
        q=(xv*uu-xu*uv)/np.maximum(det,1.e-20)
        interior=(p>=0)&(q>=0)&(p+q<=1)&(det>1.e-12)
        w=x-p[...,None]*u-q[...,None]*v
        edge=np.minimum(np.minimum(segment2(x,u),segment2(x,v)),segment2(x-u,v-u))
        values.extend(np.sqrt(np.min(np.where(interior,dot(w,w),edge),axis=1)))
    return np.array(values)
def wide(ct,points,net,width):
    profile,g,_,n=s.grow(ct,points,width,2,comparisons=True)
    q=s.v5.track_surface(ct,profile,g,n,width,2,model=net,decoder=s.cfg)
    ix=np.r_[0,np.cumsum(np.ceil(front14.norm(np.diff(points,axis=0))/2).astype(int))]
    assert ix[-1]==q.shape[1]-1 and q.shape[0]==width+1
    if not np.allclose(q[width//2,ix],points,rtol=0.,atol=.01):raise ValueError('Missing native anchor')
    return q,ix
def grow(ct,net,marks,width):
    q,f,v,n=front14.run(ct,marks,net,width=width,half=True)
    if not np.allclose(q[width//2,::8],marks):raise ValueError('Missing guide support')
    g,ok=relax.protect(q,f)
    require(np.allclose(g[width//2,::8],marks),'Marks have moved')
    return g,f|~ok,n
def solve(ct,guide,key,nets):
    if key=='original':
        raw,ix=wide(ct,guide,nets[key],64)
        cross=raw[32+8*np.arange(-3,3),ix[1]]
        if not np.isfinite(cross).all():raise ValueError('missing cross row')
        chart,_=wide(ct,cross,nets[key],128)
    else:
        profiles=key in ('density','appearance','joint')
        model=nets['RC14']if profiles or key in ('anchored','path','texture')else nets[key]
        raw,_,_=grow(ct,model,guide,64)
        cross=raw[32+8*np.arange(-3,3),8]
        if not np.isfinite(cross).all():raise ValueError('missing cross row')
        if profiles or key in ('anchored','path','texture'):
            chart,_,_=constraints14.extend(ct,model,raw,'texture'if profiles else key,128,None)
            if profiles:
                from lasagna14 import correct
                chart,_=correct(ct,chart,nets.get('axis'),key)
            if not np.array_equal(chart[np.array([56,64,72,80]),24],guide):raise ArithmeticError('Lost click')
        else:chart,_,_=grow(ct,model,cross,128)
    return dict(first=raw,chart=chart,cross=cross)
def calculate(chart,target,other,eligible,surface):
    obs=np.concatenate([target,other.reshape(-1,3)])
    cloud=chart[np.isfinite(chart).all(-1)]
    d=tri_distance(chart,obs)if surface else cKDTree(cloud).query(obs)[0]
    r=d[:10]<=4
    w=np.min(np.where(eligible,d[10:].reshape(-1,2),np.inf),axis=1)<=4
    return [int(np.count_nonzero(q))for q in (r&~w,w&~r,r&w,~r&~w)]+[0]
def models(a):
    global s
    nets={'RC14':guidenet.load(BASE/'core14/native-guide/guide-16000.npz','cpu')}
    if a.with_v5:
        _,grower=locate(a.with_v5)
        import surface_spatial as v5,surface_context_data as features
        import cv2
        cv2.setNumThreads(1)
        s=types.SimpleNamespace(v5=v5,grow=grower.grow,cfg=v5.configuration(),features=features)
        nets['original']=v5.fitted()
        nets['mounted']=Mounted(nets['original'])
    return nets
@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    cohort=MAN['cohorts'][a.cohort]
    options=(['original','mounted']if a.with_v5 else [])+['RC14']
    if a.cohort=='replication':options.extend(['anchored','path','texture'])
    if a.cohort=='third':
        options.extend(['texture','density'])
        if a.sd2 and a.villa:options.extend(['appearance','joint'])
    elif a.sd2 and a.villa:options.extend(['density','appearance','joint'])
    if a.arm:
        require(all(k in options for k in a.arm),'Arm unavailable for this cohort or missing --with-v5')
        options=list(dict.fromkeys(a.arm))
    require(0<=a.station<len(cohort)if a.station is not None else True,'Bad station')
    indices=[a.station]if a.station is not None else list(range(len(cohort)))
    slots=[a.turn]if a.turn is not None else [0,1,2]
    a.out.mkdir(parents=True,exist_ok=False)
    nets=models(a)
    if any(k in options for k in ('appearance','joint')):
        from lasagna14 import initialize
        nets['axis']=initialize(a.villa,a.sd2)
    hashes={}
    for j in indices:
        i,*g=cohort[j]
        _,c=load_line(a,i)
        ct,origin=volume(a,c[g[1]])
        for place in slots:
            guide=c[g[place]+G]-origin
            for k in options:
                t=time.perf_counter()
                try:geom=solve(ct,guide,k,nets)['chart']+origin
                except ValueError as exc:
                    print('abstaining',j,place,k,str(exc),flush=True)
                    geom=np.empty((0,0,3),'f8')
                f=a.out/f'{j}-{place}-{k}.npy'
                with f.open('xb')as h:np.save(h,geom)
                require(np.array_equal(geom,np.load(f),equal_nan=True),'Map readback')
                hashes[f.name]=sha(f)
                print('predict',j,place,k,round(time.perf_counter()-t,3),flush=True)
    note(a.out/'predictions.json',hashes)
    axis=sorted(document(a,MAN['axis'],'axis.z')['control_points'],key=lambda r:r['z'])
    rows=[];totals={k:np.zeros(5,'i8')for k in options}
    for j in indices:
        i,*g=cohort[j]
        v,c=load_line(a,i)
        for place in slots:
            checks=competitors(v,c,axis,g[place],place)
            for k in options:
                f=a.out/f'{j}-{place}-{k}.npy';require(sha(f)==hashes[f.name],'Prediction changed')
                y=np.load(f)
                row=calculate(y,*checks,a.surface)if y.size else[0,0,0,0,10]
                rows.append([j,place,k]+row)
                totals[k]+=row
    report=dict(cohort=a.cohort,surface=a.surface,order=['target','other','both','neither','missing'],
                total={k:x.tolist()for k,x in totals.items()},rows=rows)
    note(a.out/'report.json',report)
    print(report['order'],report['total'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('lines','volume','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--with-v5',type=Path,metavar='SCROLL_TRACE')
    p.add_argument('--villa',type=Path,help='Verified VILLA sources for the optional profile methods')
    p.add_argument('--sd2',type=Path,help='Verified Lasagna SD2 checkpoint')
    p.add_argument('--cohort',choices=tuple(MAN['cohorts']),default='replication')
    p.add_argument('--arm',action='append',help='Select an arm, repeat if needed')
    p.add_argument('--station',type=int,help='Zero-based station index for one-box replay')
    p.add_argument('--turn',type=int,choices=(0,1,2))
    p.add_argument('--surface',action='store_true',help='Triangle-distance sensitivity check')
    p.add_argument('--fetch',action='store_true',help='Fetch missing pinned public files into the supplied local paths')
    require(__debug__,'Run without -O')
    run(p.parse_args())
