"""Clock pinned Ink Tie, Ink Slope and an additional RC14 method on the same CT."""
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import sys,argparse
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import panel6_data as data
import panel6_read as vx
from panel6_data import np,check,read,save,sha
import io14,tifffile
INPUT='e756909f3dcff798c5ca340110b14ac19c58608a559f149d9f2dcd21a0a02d10'
BASE=['direct','depth','slope']
COUNTS=[6,3,12]
PROFILE='ff4ded11e3a21fff25616b5917a2e76e7e653755f71f9c17b7a6fe7e071010a9'
def extension(a):
    import scatter14 as net
    root=D.parent/'core14'
    path=root/'profile-8000.npz'
    check(sha(path)==PROFILE,'Profile model does not match the fixed study')
    model=net.load(path,a.device)
    codes={name:sha(root/(name+'.py'))for name in ('scatter14','scatter_profile','recto14')}
    ext={k:dict(code=codes,params=PROFILE,views=2,rule=r,strength=s)
             for k,r,s in [('RC14','peak',1.),('Half','mean',.5)]}
    def handle(mods,obj,cubes,marks,mesh,arm):
        cfg=ext[arm]
        return net.refine(mods,obj,cubes,marks,mesh,model,
                    **{key:cfg[key]for key in ('views','rule','strength')})
    return handle,ext
class Rejected(ValueError):
    """The upstream solver could not form a single marked surface."""
def inventory(root):
    p=root/'panel6-inputs.json'
    check(sha(p)==INPUT,'Unregistered marks or tile footprint')
    return read(p)
def signature(a,mods,ext):
    return dict(source=mods.version,inputs=INPUT,seconds=60,counts=COUNTS,
        algorithms=BASE+list(ext),device=a.device,threads=a.jobs,
        reader=mods.ink_reread.DIGEST,revision=ext,
        code={p.name:sha(p)for p in [Path(__file__),D/'panel6_read.py',D/'panel6_data.py']})
def solve(mods,handle,origins,cubes,guides,arm,jobs=3):
    """All geometry used here is local ZYX. No reference surfaces enter the solver."""
    span,tie,slope=mods.ink_span,mods.ink_tie,mods.ink_slope
    # Independent upstream tile calls. Reduce in the unmodified order.
    with ThreadPoolExecutor(max_workers=jobs)as e:
        records=list(e.map(span.tile,cubes))
    obj=span.Span(origins,records)
    marks=guides-obj.base
    info={}
    try:mesh=tie.solve(obj,marks,direct=arm=='direct')
    except ValueError as e:raise Rejected(str(e)) from e
    if arm not in ('direct','depth'):
        with ThreadPoolExecutor(max_workers=jobs)as e:
            tensors=list(e.map(slope.tensor,cubes))
        vol=slope.pack(obj,tensors.__getitem__)
        del tensors
        try:mesh,info['slope']=slope.refine(obj,mesh,marks,vol)
        except ValueError as e:raise Rejected(str(e)) from e
        del vol
    if arm not in BASE:
        mesh,info['extra']=handle(mods,obj,cubes,marks,mesh,arm)
    seeds=tie.chart(obj,marks)[1]
    info.update(span.describe(mesh))
    info['max_error']=float(tie.residual(mesh,seeds,marks).max())
    check(info['max_error']<=.02 and info['components']==1,'Disconnected or misplaced guides')
    return obj,mesh,info
def render(mods,obj,mesh,cubes,v4):
    lookup={tuple(o):v for o,v in zip(obj.origins,cubes,strict=True)}
    block,valid=obj.cut(mesh,lambda o:lookup[tuple(o)])
    ink=mods.ink_span.read(block,valid,v4)
    return ink,valid,block[...,9].copy()
def opened(folder):
    r=read(folder/'frame.json')
    obj=SimpleNamespace(**{k:np.asarray(r[k])for k in ['base','center','ax','shift']})
    xyz,seen,pitch,meta=io14.read_mesh(folder/'sheet.tifxyz')
    check(pitch==2 and meta['volume']==r['volume'],'Incorrect registration')
    local=(xyz[...,::-1]-obj.base.astype('f4'))
    local[~seen]=np.nan
    ink,valid,ct=[tifffile.imread(folder/(name+'.tif'))for name in ('ink','valid','surface')]
    check(ink.shape==valid.shape==ct.shape==tuple(2*np.array(seen.shape)-1) and
          ink.dtype==np.float32 and np.isfinite(ink).all()and ink.min()>=0 and ink.max()<=1
          and np.isin(valid,[0,255]).all()and not ink[valid==0].any(),'Invalid saved readout')
    return obj,local,ink,valid>0,ct
def write(mods,folder,volume,obj,mesh,ink,valid,ct):
    mods.ink_span.export(folder/'sheet.tifxyz',mesh,obj.base,volume)
    save(folder/'frame.json',dict(base=obj.base.tolist(),center=obj.center.tolist(),shift=obj.shift.tolist(),
                                ax=obj.ax.tolist(),volume=volume))
    for name,img in [('ink',ink),('valid',valid.astype('u1')*255),('surface',ct)]:
        tifffile.imwrite(folder/(name+'.tif'),img,metadata=None)
    o,x,y,v,z=opened(folder)
    check(np.array_equal(v,valid) and np.array_equal(ink,y)and np.array_equal(ct,z)
        and np.allclose(x,mesh,atol=.003,rtol=0,equal_nan=True)
        and all(np.array_equal(getattr(o,k),getattr(obj,k))for k in ('base','center','ax','shift')),
        'Mismatch on export')
def fingerprints(p):
    return {f.relative_to(p).as_posix():sha(f)for f in sorted(p.rglob('*'))if f.is_file() and f.name!='receipt.json'}
def clock_one(a,mods,key,r,count,arm,dst,handle,v4,local):
    tmp=io14.outdir(dst)
    origins=np.asarray(r['origins']);guides=np.asarray(r['marks'][:count])
    first=clock()
    cubes=data.cubes(a.root,key,r,local)
    loaded=clock()
    item=dict(object=key,count=count,method=arm,tiles=len(cubes))
    try:
        obj,mesh,info=solve(mods,handle,origins,cubes,guides,arm,a.jobs)
    except Rejected as exc:
        item.update(failure=str(exc),input_s=loaded-first)
    else:
        solved=clock()
        ink,valid,ct=render(mods,obj,mesh,cubes,v4)
        rendered=clock()
        write(mods,tmp,r['scan'][:14],obj,mesh,ink,valid,ct)
        opened_at=clock()
        item.update(input_s=loaded-first,solve_s=solved-loaded,read_s=rendered-solved,
                   export_s=opened_at-rendered,mesh=info,valid=int(valid.sum()))
    item.update(files=fingerprints(tmp))
    item['seconds']=clock()-first
    save(tmp/'receipt.json',item)
    io14.commit(tmp,dst)
def jobs(arms):
    for j,count in enumerate(COUNTS):
        for i,k in enumerate(data.NAMES):
            for arm in np.roll(arms,i+j).tolist():
                yield k,count,arm,k+'/'+arm+str(count)
def validate_record(p,k,count,arm):
    r=read(p/'receipt.json')
    check((r['object'],r['count'],r['method'])==(k,count,arm)and r['seconds']>0 and
        r['files']==fingerprints(p),'Changed output or schedule')
    if 'failure'not in r:check(0<r['mesh']['quads'] and r['valid']>0 and len(r['files'])==8,'Missing result')
    return r
def run(a,local=None,handle=None,ext=None):
    vx.initialize()
    mods=data.module(a.layers)
    table=inventory(a.root)
    ext=ext or {}
    cfg=signature(a,mods,ext)
    start=clock()
    v4=vx.engine(a.weights,a.device)
    x=np.random.default_rng(2606).integers(60,190,(384,384,17),dtype='u1')
    v4(x,np.ones(x.shape[:2],bool))
    setup=clock()-start
    print('Warmup',round(setup,2),flush=True)
    save(a.out/'config.json',cfg)
    log={}
    for k,count,arm,key in jobs(cfg['algorithms']):
        if (a.out/'pause').exists():return
        p=a.out/key
        if not p.exists():clock_one(a,mods,k,table[k],count,arm,p,handle,v4,local)
        r=validate_record(p,k,count,arm)
        log[key]=sha(p/'receipt.json')
        print(key,round(r['seconds'],2),r.get('failure',r.get('valid')),flush=True)
    check(cfg==signature(a,mods,ext),'Source changed')
    seal=a.out/'sealed.json'
    if not seal.exists():save(seal,dict(config=sha(a.out/'config.json'),receipts=log,last_setup_s=setup))
    check(log==read(seal)['receipts'],'Changed runs')
def metric(mods,row,index,owner,q,dist,p,pitch,marks):
    label=row['label'][row['known']][index].astype(bool)
    keep=np.ones(len(index),bool)
    for m in marks:keep&=((q-m)**2).sum(1)>=64**2
    h=dist[keep]<=4
    return dict(n=len(index),ink=int(label.sum()),observed=int(np.isfinite(dist).sum()),
            metrics=mods.evaluate(row,index,owner,dist,p,pitch),
            far=dict(n=int(keep.sum()),ink=int(label[keep].sum()),hits=int(h.sum()),
                positive=int((label[keep]&h).sum()),ap_reached=mods.ap_reached(label[keep],p[keep],h)))
def grade(a):
    seal=read(a.out/'sealed.json')
    cfg=read(a.out/'config.json')
    mods=data.module(a.layers)
    check(sha(a.out/'config.json')==seal['config']and cfg['inputs']==INPUT and
          mods.version==cfg['source'],'Configuration changed')
    log={};scores={}
    for k,count,arm,key in jobs(cfg['algorithms']):
        validate_record(a.out/key,k,count,arm)
        log[key]=sha(a.out/key/'receipt.json')
    check(log==seal['receipts'],'Not a complete sealed comparison')
    table=inventory(a.root)
    for k,r in data.index()['sites'].items():
        row,index,owner,q,guide=data.assemble(a.root,k,r,False,mods,True)
        check(guide.tolist()==table[k]['marks'],'Mark selection changed')
        for j,count,arm,key in jobs(cfg['algorithms']):
            if k!=j:continue
            target=a.out/key
            record=read(target/'receipt.json')
            accepted='failure'not in record
            if accepted:
                obj,mesh,prob,valid,_=opened(target)
                check(obj.base.tolist()==np.min(r['origins'],0).tolist(),'Surface origin mismatch')
                d,p=mods.measure(obj,mesh,prob,valid,q-obj.base)
            else:d,p=np.full(len(q),np.inf),np.zeros(len(q))
            s=metric(mods,row,index,owner,q,d,p,data.PITCH[k],guide[:count])
            s.update(seconds=record['seconds'],accepted=accepted,on_time=bool(accepted and record['seconds']<=60))
            scores[key]=s
            f=s['metrics']['4']
            print(key,f['reached'],round(f['largest_mm2'],3),round(f['ap_reached']or 0,4),round(record['seconds'],2),flush=True)
    save(a.out/'grade.json',dict(seal=sha(a.out/'sealed.json'),evaluated_by=sha(Path(__file__)),scores=scores))
def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('run','grade'))
    for name in ('root','out','layers','weights'):p.add_argument('--'+name,type=Path,required=name!='weights')
    p.add_argument('--jobs',type=int,choices=range(1,5),default=3)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    return p
if __name__=='__main__':
    a=parser().parse_args()
    if a.phase=='grade':grade(a)
    else:
        check(a.weights is not None,'Use --weights to locate the V4 reader')
        handle,ext=extension(a)
        run(a,handle=handle,ext=ext)
