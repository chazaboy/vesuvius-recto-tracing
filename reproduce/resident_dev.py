"""Gate an optional GPU path on the twenty development regions before further testing."""
from pathlib import Path
from time import perf_counter as clock
import sys,argparse
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent),str(D.parent/'core14'),str(D.parent/'legacy13')]
import sheet_dev as dev,sheet_models as sol,recto_data as room,sheet_measure as metric
from sheet_dev import sha,read,save,check,np,torch
import resident14 as cuda,bent14,crossed14,curved14,recto_action as rc
ARMS=['original','single','mixed']
def start(device):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    check(device=='cuda'and torch.cuda.is_available(),'Requires a CUDA device')
    return bent14.LocalModel(rc.load(device))
def identity():
    files=[Path(m.__file__)for m in [sol,cuda,rc,rc.net,bent14,curved14,crossed14,metric]]
    files.extend([rc.MODEL,D/'SPEED.md',Path(__file__)])
    return {p.name:sha(p)for p in files}
def solve(ct,marks,net,method,width):
    torch.cuda.synchronize()
    t=clock()
    worker=net if method=='original'else cuda.Resident(ct,net,method)
    g,f,info=sol.answer(ct,marks,dict(Bent=worker),'Bent',width)
    if method!='original':info['memory']=worker.receipt()
    del worker
    torch.cuda.synchronize()
    elapsed=clock()-t
    if info['inside']:
        r,c=np.array(f.shape)//2
        anchors=bool(np.array_equal(g[r,c+np.arange(-12,13,8)],marks))
    else:anchors=False
    return g,f,info,elapsed,anchors
def displacement(a,b):
    z,w=a;q,u=b
    # Center unchanged. A shortened extension changes the allowed column set.
    r=min(z.shape[0],q.shape[0])//2;c=min(z.shape[1],q.shape[1])//2
    def center(g):
        y,x=np.array(g.shape[:2])//2
        return g[y-r:y+r+1,x-c:x+c+1]
    d=np.linalg.norm(center(z)-center(q),axis=2)
    v=d[np.isfinite(d)]
    return dict(identical=bool(np.array_equal(z,q,equal_nan=True)and np.array_equal(w,u)),
           paired=len(v),over4=int((v>4).sum()),max=float(v.max(initial=0)),
           p95=float(np.quantile(v,.95))if len(v)else None,
           changed_warning=int((center(w)!=center(u)).sum()),
           old=int(np.isfinite(z).all(-1).sum()),new=int(np.isfinite(q).all(-1).sum()))
def report(rows):
    def summarize(s):
        vals=room.pair_grade.add([t['scores']['all']['methods'] for t in s])
        out={}
        for m,v in vals.items():
            times=[t['notes'][m]for t in s]
            ds=[t['difference'][m]for t in s]
            out[m]={key:v[key]for key in ('good','largest','extreme','seen','safe_good')}
            out[m].update(n=len(s),same=sum(d['identical']for d in ds),paired=sum(d['paired']for d in ds),
                over4=sum(d['over4']for d in ds),max=max(d['max']for d in ds),warnings=sum(d['changed_warning']for d in ds),
                old=sum(d['old']for d in ds),new=sum(d['new']for d in ds),anchors=sum(v['anchors']for v in times),
                seconds=sum(v['seconds']for v in times),sites=sum(v['inside']>0 for v in times))
        return out
    total=summarize(rows)
    reference=total['original']
    grouped={k:summarize([t for t in rows if t['roll']==k])for k in sorted({r['roll'] for r in rows})}
    eligible=[]
    verdict={}
    for m in ARMS[1:]:
        r=total[m]
        gain=[q['notes']['original']['seconds']-q['notes'][m]['seconds'] for q in rows]
        checks=dict(faster=bool(np.median(gain)>0 and r['seconds']<=.85*reference['seconds']),
           total=all(r[k]>=.995*reference[k]for k in ('good','largest')),
           per_scan=min(v[m]['good']-v['original']['good']for v in grouped.values())>=-.05,
           large_error=r['extreme']<=reference['extreme']+.01,
           retained=all(q['notes'][m]['anchors']or not q['notes']['original']['anchors']for q in rows),
           complete=r['sites']==reference['sites']and r['anchors']==r['sites'],
           precision=(m!='single'or r['same']==len(rows)))
        verdict[m]=dict(checks=checks,median=float(np.median(gain)))
        if all(checks.values()):eligible.append(m)
    chosen=min(eligible,key=lambda m:total[m]['seconds'])if eligible else'original'
    return dict(total=total,by=grouped,verdict=verdict,selection=chosen)
@torch.inference_mode()
def trial(a,local=None):
    known=a.root/'dev'
    summary=read(known/'summary.json')
    cases=[t for t in room.manifest()if t['group']=='development']
    check(len(cases)==20 and set(summary['cases'])=={t['key']for t in cases},'Different regions')
    net=start(a.device)
    hits=metric.Hits(a.library)
    config=dict(sources=identity(),prior=sha(known/'summary.json'),device=a.device,gpu=torch.cuda.get_device_name(),
                version=str(torch.__version__),arms=ARMS)
    if a.phase=='test':
        if a.device!='cuda':return
        rng=np.random.default_rng(6714)
        vol=rng.integers(0,255,(170,140,244),dtype=np.uint8)
        x=np.zeros((171,3))
        x[:,0]=np.arange(171)+7; x[:,1:]=[64,78]
        p=x+rng.uniform(-.45,.45,size=x.shape)
        y=np.tile([0.,1.,0.],(len(x),1));z=np.tile([0.,0.,1.],(len(x),1))
        worker=cuda.Resident(vol,net,'single')
        old=bent14.scan(vol,p,y,z,net.device)
        new=worker.scan(p,y,z)
        check(all(torch.equal(l,r)for l,r in zip(old,new)),'Crop mapping')
        print('PASS exact resident trilinear reslice on two column groups')
        return
    if a.phase=='dev':save(a.out/'config.json',config)
    rows=[];files={}
    for j,r in enumerate(cases):
        if (a.out/'pause').exists():return
        k=r['key'];origin=known/(k+'.json')
        f=a.out/(k+'.json')
        check(sha(origin)==summary['cases'][k],'Development inputs changed')
        record=read(origin)
        marks=np.array(record['marks'])
        ct,g,v=room.load(a.root,r,False,local);g[~v]=np.nan
        if j==0:
            for m in ARMS:
                z,w,t,elapsed,anchored=solve(ct,marks,net,m,96)
                print('warmup',m,t['inside'],round(elapsed,3),anchored,flush=True)
            if a.phase=='probe':return
        if not f.exists():
            methods={};notes={}
            for m in np.roll(ARMS,j).tolist():
                z,w,t,elapsed,anchored=solve(ct,marks,net,m,96)
                methods[m]=(z,w)
                notes[m]=dict(seconds=elapsed,inside=t['inside'],mode=t['mode'],anchors=anchored,
                              calls=t.get('calls'),memory=t.get('memory'))
            ref=known/'fields'/(k+'.npz')
            check(sha(ref)==record['notes']['Bent']['fields'],'Historical fields changed')
            with np.load(ref,allow_pickle=False)as stored:
                previous=(stored['Bent_xyz'],stored['Bent_flags'])
            check(displacement(previous,methods['original'])['identical'],'Reference changed')
            delta={m:displacement(previous,methods[m])for m in ARMS}
            scores,_,_=metric.compare(hits,g,None,record['axis'],r['pitch'],ct.shape,80,48,methods)
            save(f,dict(key=k,roll=r['roll'],notes=notes,difference=delta,scores=scores))
        row=read(f)
        files[k]=sha(f)
        rows.append(row)
        print(k,*[round(row['notes'][m]['seconds'],3)for m in ARMS],row['difference']['single']['identical'],
              row['difference']['mixed']['over4'],flush=True)
    result=report(rows)
    save(a.out/'summary.json',dict(result,cases=files,config=sha(a.out/'config.json')))
    for m in ARMS:print(m,result['total'][m])
    print(result['verdict'],result['selection'],flush=True)
def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['test','probe','dev'])
    for k in ['root','out','library']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda')
    return p
if __name__=='__main__':trial(arguments().parse_args())
