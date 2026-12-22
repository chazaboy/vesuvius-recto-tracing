"""Compare the optional resident solver to the unchanged 384 trial, with a repeated timing control."""
from pathlib import Path
import sys,argparse,time,uuid
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent),str(D.parent/'core14'),str(D.parent/'legacy13')]
import sheet_scores as ev,sheet_trial as trial,sheet_assets as src,sheet_measure as metric
import resident_dev as dev
from resident14 import Resident
from sheet_scores import sha,read,save,np,check,KEYS,io14,add
from sheet_trial import torch,solver,expand
clock=time.perf_counter

def approved(root):
    f=root/'summary.json'
    old=read(f)
    check(sha(root/'config.json')==old['config']and read(root/'config.json')['sources']==dev.identity(),
          'Validate on development regions first')
    rows=[]
    for k,h in old['cases'].items():
        q=root/(k+'.json')
        check(sha(q)==h,'Different qualification data')
        rows.append(read(q))
    check(len(rows)==20 and dev.report(rows)['selection']==old['selection']!='original','No qualified option')
    return old['selection'],sha(f)
class PerSite:
    def __init__(self,ref,choice):
        self.ref=ref;self.choice=choice;self.active=None
    def response(self,ct,*args):
        if self.active is None:self.active=Resident(ct,self.ref,self.choice)
        return self.active.response(ct,*args)

def agreement(before,after,old,new,site):
    r=dev.displacement(ev.output(before,site,old),ev.output(after,site,new))
    def file(base):return base/'trial'/site['roll']/'Bent'/str(site['id'])/'window/native.npz'
    equal_ct=equal_fields=False
    if old['trace_ok']and new['trace_ok']:
        with np.load(file(before),allow_pickle=False)as a,np.load(file(after),allow_pickle=False)as b:
            match=lambda key: key in a and key in b and np.array_equal(a[key],b[key])
            equal_ct=all(match(k)for k in ('ct','valid','inside','warning','yx'))
            equal_fields=match('fields')and match('strict')
    r.update(ct=equal_ct,fields=equal_fields)
    return r

@torch.inference_mode()
def execute(a):
    mode,which=approved(a.validation)
    cases=src.registry()
    setup=clock()
    net=dev.start('cuda')
    reader,signature=expand.revisit.engine(a.reader,a.device)
    main=a.root/'trial'
    proof=read(main/'sealed.json')
    check(proof['inputs']==sha(src.SOURCE)and proof['config']==sha(main/'config.json')
            and read(main/'config.json')==trial.settings(a),'Original conditions changed')
    settings=dict(primary=sha(main/'sealed.json'),validation=which,selection=mode,source=sha(Path(__file__)),
            original=sha(Path(trial.__file__)),reader=signature,gpu=torch.cuda.get_device_name(),budget=60,
            order={k:(['reference','resident']if j%2==0 else['resident','reference'])for j,k in enumerate(KEYS)})
    save(a.out/'conditions.json',settings)
    def one(kind,row,tmp,t):
        model=net if kind=='reference'else PerSite(net,mode)
        out=trial.clock_one(a,'Bent',row,dict(Bent=model),reader,tmp,t)
        # Account for release of the temporary CT before this site is finished.
        del model
        solver.sync(a.device)
        out['t']=clock()-t
        return out
    for kind in ('reference','resident'):
        dst=a.out/('warm-'+kind+'-'+uuid.uuid4().hex[:10])
        tmp=io14.outdir(dst)
        q=one(kind,cases[KEYS[0]][0],tmp,clock())
        io14.commit(tmp,dst)
        print(kind,'warmup',round(q['t'],3),flush=True)
    print('Startup',round(clock()-setup,2),flush=True)
    log={}
    for k in KEYS:
        for kind in settings['order'][k]:
            if (a.out/'pause').exists():return
            part=cases[k][:1]if kind=='reference'else cases[k]
            dst=(a.out/'witness'if kind=='reference'else a.out)/'trial'/k/'Bent'
            if not dst.exists():
                tmp=io14.outdir(dst)
                solver.sync(a.device)
                start=clock()
                rows=[one(kind,r,tmp,start)for r in part]
                save(tmp/'clock.json',rows)
                io14.commit(tmp,dst)
            times=trial.verify(dst,part,'Bent')
            log[k+'/'+kind]=sha(dst/'clock.json')
            print(k,kind,len(times),sum(u['render_ok']and u['finished']<=60 for u in times),round(times[-1]['finished'],2),flush=True)
    save(a.out/'sealed.json',dict(clock=log,conditions=sha(a.out/'conditions.json')))

def score(a):
    mode,h=approved(a.validation)
    cases=src.registry()
    primary=ev.records(a.root,cases)
    cfg=read(a.out/'conditions.json')
    locked=read(a.out/'sealed.json')
    check(sha(a.out/'conditions.json')==locked['conditions']and h==cfg['validation']and mode==cfg['selection']and
          cfg['source']==sha(Path(__file__))and cfg['primary']==sha(a.root/'trial/sealed.json'),'Changed clock')
    hits=metric.Hits(a.library)
    refs=read(src.REF)['sites']
    controls={};data={};receipts={}
    for k in KEYS:
        def checked(kind,n):
            path=(a.out/'witness'if kind=='reference'else a.out)/'trial'/k/'Bent'
            check(locked['clock'][k+'/'+kind]==sha(path/'clock.json'),'Changed site')
            return trial.verify(path,cases[k][:n],'Bent')
        witness=checked('reference',1)[0]
        updates=checked('resident',6)
        first=cases[k][0]
        before=primary[first['id']]['Bent']
        ctl=agreement(a.root,a.out/'witness',before,witness,first)
        check(ctl['identical']and ctl['ct']and ctl['fields'],'Repeated witness changed')
        controls[k]=dict(original=before['finished'],witness=witness['finished'],new=updates[0]['finished'])
        rows=[]
        for r,q in zip(cases[k],updates,strict=True):
            i=r['id']
            p=a.out/'score'/(str(i)+'.json')
            if not p.exists():
                old=primary[i]['Bent']
                delta=agreement(a.root,a.out,old,q,r)
                a0,b0=src.reference(a.root,r,refs[str(i)])
                methods={m:ev.output(a.root,r,rec)for m,rec in primary[i].items()}
                methods['resident']=ev.output(a.out,r,q)
                metrics,ref,mask=metric.compare(hits,a0,b0,refs[str(i)]['axis'],r['pitch'],(384,)*3,176,96,methods,False)
                timing={}
                for m,entry in {**primary[i],'resident':q}.items():
                    counts=metrics['all']['methods'][m]
                    timing[m]=dict(traced=int(entry['trace_ok']),read=int(entry['render_ok']),
                           solve=entry.get('solve_s',0.),render=entry.get('render_s',0.),input=entry['input'])
                    for limit in (55,60,65):
                        passed=entry['render_ok'] and entry['finished']<=limit
                        timing[m][str(limit)]=dict(n=int(passed),**{n:v*int(passed)for n,v in counts.items()})
                for m in primary[i]:
                    # Scores that depend on common coverage can change when a method is added.
                    previous=read(a.root/'score'/(str(i)+'.json'))['metrics']['all']['methods'][m]
                    for label in ['good','contact','extreme','largest','seen']:
                        check(abs(previous[label]-metrics['all']['methods'][m][label])<1.e-8,'Disagreement with previous scoring')
                save(p,dict(summary=dict(metrics=metrics,timing=timing),delta=delta,seconds=q['finished']))
            receipts[str(i)]=sha(p)
            rows.append(read(p))
        data[k]=dict(total=add([v['summary']for v in rows]),elapsed=rows[-1]['seconds'],
            source=primary[cases[k][-1]['id']]['Bent']['finished'],
            parity={name:sum(v['delta'][name]for v in rows)for name in ('identical','fields','ct','over4','paired','warnings')})
        print(k,data[k]['parity'],flush=True)
    totals=add(list(data.values()))
    def comp(tally):
        table=tally['total']['metrics']['all']['methods']
        return table['Bent'],table['resident']
    before,after=comp(totals)
    grouped={}
    for n in sorted({k[:9]for k in data}):
        p,q=comp(add([v for k,v in data.items()if k[:9]==n]))
        grouped[n]=dict(old=p['good'],new=q['good'])
    conditions=dict(total=all(after[n]>=.99*before[n]for n in ('good','largest')),
        safety=all(after[n]<=before[n]+.05 for n in ('extreme','contact')),
        objects=sum(v['new']<.98*v['old']for v in grouped.values())<=1,
        speed=totals['elapsed']<totals['source']and sum(t['new']<t['witness']for t in controls.values())>=5,
        solved=totals['total']['timing']['resident']['read']==54)
    if mode=='single':conditions['parity']=all(totals['parity'][k]==54 for k in ('identical','fields','ct'))
    report=dict(mode=mode,conditions=conditions,promote=all(conditions.values()),sites=receipts,
                seal=sha(a.out/'sealed.json'),by=data,total=totals,controls=controls,groups=grouped)
    save(a.out/'score/summary.json',report)
    print(mode,conditions,totals['parity'])
    for m,r in totals['total']['timing'].items():print(m,r['60']['n'],r['60']['good'],r['solve'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('run','score'))
    for key in ('root','out','library','validation','reader'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',default='cuda',choices=['cuda'])
    a=p.parse_args()
    src.use_replay()
    (execute if a.phase=='run'else score)(a)
