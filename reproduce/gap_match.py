"""Paired, timed comparison against VILLA #3090. No downloads, no reference during inference."""
from pathlib import Path
import sys,os
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import gap_replay as g
from gap_replay import ensure,np,time,read,json,sha
from mesh_solver import Solver
from contextlib import ExitStack
ARMS=('RC14','Koiter','Inpaint')
def write(f,data):
    if f.exists():ensure(read(f)==data,'Receipt mismatch '+str(f))
    else:
        with f.open('x')as h:json.dump(data,h,indent=1,allow_nan=False)
def materials():
    return {k:t['sites']for k,t in g.DATA['rolls'].items()}
def stamp(a):
    info=dict(arms=list(ARMS),device=a.device,aid=sha(a.helper),captured=a.graphs,files={p.name:sha(p)for p in [Path(__file__),D/'mesh_solver.py',D/'mesh_solver.cpp',D/'gap_inputs.json',D/'gap_replay.py']})
    if a.weights:
        import ink14
        info['weights']={k:sha(v)for k,v in ink14.checkpoints(a.weights,ink14.NAMES).items()}
    return info
def warm(a,stack):
    t=time.perf_counter()
    import torch,refine14,fastfield
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    stack.enter_context(torch.inference_mode())
    model=refine14.read_model(a.device)
    item=(dict(dist=np.zeros((51,51))),np.zeros((51,51,31),'u1'),np.ones((51,51),bool),None)
    list(fastfield.estimates(model,[item]*4,16))
    readers=None
    if a.weights:
        import ink14
        readers=ink14.engines(ink14.checkpoints(a.weights,ink14.NAMES),a.device,a.graphs)
        ct=np.random.default_rng(541).integers(1,255,(21,384,384),dtype='u1')
        ink14.inference(ct,np.ones((384,384),bool),readers,ink14.NAMES,'both')
    if a.device=='cuda':torch.cuda.synchronize()
    workers={'RC14':None}
    # Koiter requires a measured margin of seven. Use the study shape so
    # an intended refusal of small-margin holes cannot abort preheating.
    y,x=np.indices((61,61),dtype='f4')
    m=(abs(y-30)<20)&(abs(x-30)<20)
    xyz=np.stack([100+4*x,100+4*y,np.full_like(y,300.)],-1)
    for key in ARMS[1:]:
        solver=stack.enter_context(Solver(a.helper,key,a.bin_dir))
        workers[key]=solver.solve
        q=xyz.copy();q[m]=-1
        trial=solver.solve(q,m)
        ensure(trial is not None and abs(trial-xyz).max()<.05,'Helper sanity check')
    times=dict(seconds=time.perf_counter()-t,runtime=torch.__version__,device=torch.cuda.get_device_name()if a.device=='cuda'else'cpu')
    print('Setup',times,flush=True)
    return model,workers,readers,times
def run(a):
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    for r in g.SITES:g.check(r)
    table=stamp(a)
    write(out/'lock.json',table)
    with ExitStack()as stack:
        field,workers,readers,setup=warm(a,stack)
        done={}
        for j,(k,rows)in enumerate(materials().items()):
            block=out/k;block.mkdir(exist_ok=True)
            for m in ARMS:(block/m).mkdir(exist_ok=True)
            cost={m:0. for m in ARMS};log=[]
            for i,r in enumerate(rows):
                for mode in np.roll(ARMS,i+j).tolist():
                    if (out/'pause').exists():return
                    a.out=block/mode;a.method=mode
                    p=a.out/(r['key']+'.json')
                    if not p.exists():
                        if cost[mode]>=60:
                            rec=dict(method=mode,site=r['key'],roll=k,skipped=True,elapsed=cost[mode],seconds=0.)
                        else:
                            rec=g.infer_one(a,r,field,workers[mode],readers)
                            rec.update(skipped=False,elapsed=cost[mode]+rec['seconds'],setup=setup)
                        write(p,rec)
                        print(k,mode,i,round(rec['seconds'],3),round(rec['elapsed'],3),rec.get('declined'),flush=True)
                    rec=read(p)
                    ensure(rec['method']==mode and rec['site']==r['key']and rec['skipped']==(cost[mode]>=60.),'Incomplete time chain')
                    if not rec['skipped']:ensure(sha(p.with_suffix('.npz'))==rec['archive'],'Changed output')
                    cost[mode]+=rec['seconds'];ensure(cost[mode]==rec['elapsed'],'Time mismatch')
                    log.append(sha(p))
            done[k]=log
        ensure(stamp(a)==table,'Code changed mid-run')
        write(out/'seal.json',dict(table=sha(out/'lock.json'),done=done))
def load_all(out):
    seal=read(out/'seal.json')
    ensure(sha(out/'lock.json')==seal['table'],'Input receipt')
    table=read(out/'lock.json')
    data=[]
    for j,(k,rows)in enumerate(materials().items()):
        log=[]
        for i,r in enumerate(rows):
            for mode in np.roll(ARMS,i+j).tolist():
                p=out/k/mode/(r['key']+'.json')
                rec=read(p);log.append(sha(p))
                if not rec['skipped']:ensure(sha(p.with_suffix('.npz'))==rec['archive'],'Verification failure')
                data.append((g.SITES.index(r),r,p,rec))
        ensure(log==seal['done'][k],'Changed run')
    return table,data
def measure(q,f,rec,expected):
    m=dict(visited=0,right=0,far=0,strict=0,full=0,cells=0,measured=0,right2=0,sq=0.,gap=0,ink=0)
    if rec['skipped']or rec['declined']:return m
    with np.load(f,allow_pickle=False)as out:
        a=out['dense'];v=out['valid']
        ensure(q.shape==a.shape==(79,79,3)and v.shape==(384,384)and int(v.sum())==rec['measured'],'Invalid output')
        d=np.linalg.norm(a.astype('f8')-q,axis=2);ensure(np.isfinite(d).all(),'Invalid XYZ')
        m['right2']=int((d<=4.).sum());d=d[1::2,1::2]
        m.update(visited=int(d.size),right=int((d<=4.).sum()),far=int((d>8.).sum()),full=int(d.max()<=4.),sq=float(np.sum(d*d)),gap=int(d.max()>4.))
        m['cells']=int(rec['bad']==0)
        m['measured']=int(v[112:272,112:272].all())
        if 'scores'in out:
            s=out['scores']
            ensure(s.shape==(2,384,384)and np.isfinite(s).all()and not s[:,~v].any(),'Invalid ink map')
            m['ink']=1
        ensure(m['ink']==expected,'Missing Reader')
        m['strict']=int(m['cells']and m['full']and m['measured']and m['ink'])
    return m
def aggregate(rows):
    keys=['visited','right','far','strict','full','cells','measured','right2','sq','gap','ink','seconds']
    y={k:sum(t[k]for t in rows)for k in keys};y['started']=len(rows)
    if y['visited']:y['rmse']=(y['sq']/y['visited'])**.5
    return y
def grade(a):
    cfg,data=load_all(a.out)
    rows=[]
    for i,r,p,rec in data:
        ref=g.reference(a.root,r)
        y,x=np.asarray(ref.shape[:2])//2
        truth=ref[y-39:y+40,x-39:x+40].astype('f8')
        m=measure(truth,p.with_suffix('.npz'),rec,'weights'in cfg)
        skipped=rec['skipped']
        m.update(id=i,roll=rec['roll'],method=rec['method'],skipped=skipped,declined=not skipped and rec['declined'],
             seconds=rec['seconds'],elapsed=rec['elapsed'],on_time=not skipped and rec['elapsed']<=60.)
        rows.append(m)
    info=dict(plots={},rows=rows)
    for label,limit in [('5',5),('60',60),('all_started',float('inf'))]:
        active=[r for r in rows if not r['skipped']and r['elapsed']<=limit]
        info['plots'][label]={}
        for m in ARMS:
            picked=[r for r in active if r['method']==m]
            rec=aggregate(picked)
            info['plots'][label][m]=rec
            print(label,m,'attempts',rec['started'],'strict',rec['strict'],'right',rec['right'],'>8',rec['far'],'at 2',rec['right2'],'rmse',round(rec.get('rmse',0.),4))
    info['paired']={}
    for m in ARMS[1:]:
        keep=lambda k:{r['id']for r in rows if r['method']==k and r['on_time']and r['visited']}
        common=keep('RC14')&keep(m)
        info['paired'][m]={k:aggregate([r for r in rows if r['method']==k and r['id']in common])for k in ('RC14',m)}
    write(a.out/'metrics.json',info)
def main():
    cli=g.argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['run','grade'])
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--helper',type=Path,help='Absolute path to trusted executable compiled from mesh_solver.cpp')
    cli.add_argument('--bin-dir',type=Path,help='Optional trusted local directory containing its DLL dependencies')
    cli.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    cli.add_argument('--weights',type=Path,help='Four local weights. Without them the run is geometry-only and has no strict successes.')
    cli.add_argument('--graphs',action='store_true')
    a=cli.parse_args()
    if a.action=='grade':grade(a)
    else:
        if not a.helper:cli.error('Compile and supply --helper')
        run(a)
if __name__=='__main__':main()
