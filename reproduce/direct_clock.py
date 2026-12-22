"""Re-time the paired model and both baselines, interleaving two CT-only alternatives.
Keep all original measurements and the three-method parity archive.
"""
from pathlib import Path
import sys,time,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import rapid_replay as fast,wide_replay as w
from wide_replay import read,sha,lock,require,np,torch,fixed14,guidenet,coverage,codes,eval_mask,prior,reader,CLOCK
import axiswide14 as ax
ARMS=('Wide','Relay','RC14','mixed','direct')
def order(i):
    # Same cyclic order of the three original arms. Balance the positions
    # of the two extra methods on a second cycle.
    cycle=list(np.roll(w.ARMS,1-i))
    first,second=['direct','mixed'][::1 if i%2==0 else -1]
    add={i%5:first,(i+2)%5:second}
    return [add[j]if j in add else str(cycle.pop(0))for j in range(5)]
def source(a,names):
    return dict(primary=fast.prep(a,names),code={f.name:sha(f)for f in (Path(__file__),Path(ax.__file__))},
            weights={k:sha(getattr(a,k))for k in ARMS[3:]},order={k:order(j)for j,k in enumerate(names)})
def predict(method,models,ct,rail):
    b,n=fixed14.plane(ct,rail)
    return ax.predict(ct,b,n,rail,models[method],None,'ct',True)[0]

def run_group(a,method,models,k,identity):
    final=a.out/'curves'/k/method
    p=final/'times.json'
    if not p.exists():
        # Only append completed method runs. A crash leaves an unscored
        # scratch directory, never a partial ledger with mixed timings.
        d=final.with_name('.'+method+'-'+str(time.time_ns()))
        d.mkdir(exist_ok=False,parents=True)
        if a.device=='cuda':torch.cuda.synchronize()
        t=CLOCK()
        ct=reader(a,k,'volume')
        m=a.out/'marks'/(k+'.npy')
        require(sha(m)==identity['inputs'][k],'Changed guides')
        marks=np.load(m,allow_pickle=False)
        rows=[]
        for j,line in enumerate(marks):
            h=predict(method,models,ct,line)
            if a.device=='cuda':torch.cuda.synchronize()
            path=d/(str(j)+'.npy')
            with path.open('xb')as f:np.save(f,h)
            require(np.array_equal(h,np.load(path,allow_pickle=False),equal_nan=True),'Depth readback')
            rows.append(dict(hash=sha(path),elapsed=CLOCK()-t))
        lock(d/'times.json',rows)
        d.rename(final)
        print(k,method,len(rows),round(rows[-1]['elapsed'],2),flush=True)
    for j,r in enumerate(read(p)):require(sha(final/(str(j)+'.npy'))==r['hash'],'Changed array')
    return sha(p)
@torch.inference_mode()
def run(a,names,test=False):
    if not test:
        evidence=source(a,names)
        lock(a.out/'version.json',evidence['primary'])
        lock(a.out/'comparison.json',evidence)
    t=time.perf_counter()
    result=fast.check_samples()
    print('Sampler',result,'setup',round(time.perf_counter()-t,2),flush=True)
    models,_=w.install(a)
    checks=fast.controls(a,models,2)
    first=time.perf_counter()-t
    tick=time.perf_counter()
    nets={k:guidenet.load(getattr(a,k),a.device)for k in ARMS[3:]}
    with torch.inference_mode():
        train=w.META['groups']['original31'][0]
        ct=reader(a,train,'volume')
        for _,line in w.inputs(a,train)[:2]:
            b,n=fixed14.plane(ct,line)
            for key,model in nets.items():
                y=predict(key,nets,ct,line)
                x=ax.predict(ct,b,n,line,model,None,'ct',False)[0]
                require(np.array_equal(x,y,equal_nan=True),'Sampler mismatch on '+key)
    setup=time.perf_counter()-tick
    print('Warmup seconds',round(first,2),round(setup,2),flush=True)
    if test:return
    original=fixed14.propose
    receipts={};other={}
    config=read(a.out/'config.json')
    try:
        fixed14.propose=fast.rapid14.propose
        with torch.inference_mode():
            for i,k in enumerate(names):
                for method in order(i):
                    if (a.out/'pause').exists():return
                    if method in w.ARMS:receipts[k+'/'+method]=w.run_group(a,method,models,k,config)
                    else:other[k+'/'+method]=run_group(a,method,nets,k,config)
    finally:
        fixed14.propose=original
    require(evidence==source(a,names),'Different setup at completion')
    p=a.out/'sealed.json'
    if not p.exists():
        lock(p,dict(config=evidence['primary']['config'],files=receipts,check=sha(a.out/'version.json'),
                 cold=first,samples=result,controls=checks))
    require(read(p)['files']==receipts,'Changed primary replay')
    f=a.out/'five.json'
    if not f.exists():lock(f,dict(original=sha(p),check=sha(a.out/'comparison.json'),files=other,cold=setup))
    require(read(f)['files']==other,'Changed additional replay')

def collect(a,k,checks):
    marks=np.load(a.out/'marks'/(k+'.npy'),allow_pickle=False)
    ct=reader(a,k,'volume');labels=reader(a,k,'mask')
    timings={}
    for arm in ARMS:
        p=a.out/'curves'/k/arm/'times.json'
        require(sha(p)==checks[k+'/'+arm],'Unsealed clocks')
        ts=timings[arm]=read(p)
        require(len(ts)==len(marks) and np.min(np.diff([0]+[t['elapsed']for t in ts]))>0,'Missing or unordered predictions')
    summary={}
    def add(name,kind,data):
        r=summary.setdefault(name,{}).setdefault(kind,{})
        for field,c in data.items():r[field]=r.get(field,0)+c
    truth=list(w.panel.guides(labels))
    require(len(truth)==len(marks),'Wrong rail count')
    for j,(target,line)in enumerate(truth):
        require(np.array_equal(line,marks[j]),'Different guides')
        g,n=w.sg.seed_grid(ct,line,64,2)
        b,v=fixed14.plane(ct,line)
        require(np.array_equal(b,g)and np.array_equal(n,v),'Nonidentical rays')
        all_,outer=eval_mask(labels,target,g,n)
        curves={}
        for arm in ARMS:
            f=a.out/'curves'/k/arm/(str(j)+'.npy')
            r=timings[arm][j]
            require(sha(f)==r['hash'],'Unsealed depth matrix')
            h=np.load(f,allow_pickle=False)
            require(h.shape==g.shape[:2],'Changed output size')
            curves[arm]=codes(ct,labels,target,g,n,h)
        common=np.logical_and.reduce([u!=3 for u in curves.values()])
        for label,valid in [('full',all_),('outer',outer),('shared',all_&common),('shared_outer',outer&common)]:
            alt=curves['direct'][valid]
            for arm,x in curves.items():
                old=x[valid]
                on_time=timings[arm][j]['elapsed']<=60
                info=coverage(old)
                info.update(traces=1,ontime=int(on_time),eligible60=len(old)*int(on_time),
                   target60=info['target']*int(on_time),wrong60=info['wrong']*int(on_time))
                add(label,arm,info)
                switches=np.bincount(old*4+alt,minlength=16).reshape(4,4)
                add(label+'_switch',arm,{str(i)+str(q):int(switches[i,q])for i in range(4)for q in range(4)})
    return dict(results=summary,elapsed={k:ts[-1]['elapsed']for k,ts in timings.items()},n=len(marks),train51=prior(k))
def pool(results):
    rng=np.random.default_rng(220314)
    n=len(results)
    idx=rng.integers(0,n,(10000,n))
    merged={}
    for section in ['full','outer','shared','shared_outer']:
        counts=merged[section]={}
        cases={k:[x['results'][section][k]for x in results]for k in ARMS}
        for method,rows in cases.items():
            net={name:sum(r[name]for r in rows)for name in rows[0]}
            net['switches']={s:sum(r['results'][section+'_switch'][method][s]for r in results)for s in results[0]['results'][section+'_switch'][method]}
            net['delta']={}
            for name in ['target','wrong','affected','target60','wrong60']:
                d=np.array([q[name]-p[name]for p,q in zip(rows,cases['direct'])])
                net['delta'][name]=dict(net=int(d.sum()),positive=int((d>0).sum()),negative=int((d<0).sum()),ci=np.percentile(d[idx].sum(1),[2.5,97.5]).tolist())
            counts[method]=net
    return dict(groups=merged,regions=results,seconds={m:sum(q['elapsed'][m]for q in results)for m in ARMS})
def grade(a,names):
    f=read(a.out/'five.json')
    require(sha(a.out/'sealed.json')==f['original']and sha(a.out/'comparison.json')==f['check'],'Bad seal')
    require(read(a.out/'comparison.json')==source(a,names),'Different configuration')
    checks={**read(a.out/'sealed.json')['files'],**f['files']}
    require(set(checks)=={k+'/'+m for k in names for m in ARMS},'Missing trials')
    results={}
    for part,keys in w.panels().items():
        counts=[]
        for k in keys:
            counts.append(collect(a,k,checks))
        tab=results[part]=pool(counts)
        print(part,tab['seconds'],flush=True)
        for label in ['outer','full','shared_outer']:
            for k,b in tab['groups'][label].items():
                print(label,k,*[b[x]for x in ('n','target','wrong','missing','affected','ontime','target60','wrong60')],flush=True)
        if part=='additional':
            results['also_fit_51']=pool([t for t in counts if t['train51']])
            results['validation_51']=pool([t for t in counts if not t['train51']])
    lock(a.out/'direct_counts.json',dict(results=results,seal=sha(a.out/'five.json')))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('run','test','parity','grade'))
    for k in ('original','out','secondary','cubes','relay','scroll-trace','direct','mixed'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a=p.parse_args();a.fetch=False
    require(__debug__,'Enable assertions')
    w.setup(a)
    names=sum(w.panels().values(),[])
    if a.phase=='grade':grade(a,names)
    elif a.phase=='parity':fast.compare(a,names)
    else:run(a,names,a.phase=='test')
