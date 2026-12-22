"""Additional blind control. CT only at both training and inference, with the same 31 sources."""
from pathlib import Path
import time,sys,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import paired_surfaces as trial
from paired_surfaces import w,read,lock,sha,torch,np,require,fixed14
import axiswide14 as ax,guidenet,axiswide_pair as mix
from pair_grade import score,add,compare,surface
clock=time.perf_counter
def identity(a):
    files=[Path(__file__),Path(trial.__file__),D/'pair_grade.py',Path(ax.__file__),Path(mix.__file__),
             *[trial.BASE/'core14'/f for f in ('fixed14.py','rapid14.py','tracking.py','guidenet.py','sheet.py','rectify.py','span14.py')]]
    return dict(model=sha(a.model),torch=str(torch.__version__),device=a.device,inputs=sha(a.inputs),
        code={p.name:sha(p)for p in files},primary=sha(a.primary/'sealed.json'),mixed=sha(a.mixed/'sealed.json'))
@torch.inference_mode()
def run(a,doc):
    cfg=identity(a)
    lock(a.out/'config.json',cfg)
    model=guidenet.load(a.model,a.device)
    k=w.META['groups']['original31'][0]
    ct=w.reader(a,k,'volume')
    line=w.inputs(a,k)[0][1]
    b,n=fixed14.plane(ct,line)
    h0,_=ax.predict(ct,b,n,line,model,None,'ct',False)
    h1,_=ax.predict(ct,b,n,line,model,None,'ct',True)
    require(np.array_equal(h0,h1,equal_nan=True),'Different sampler')
    receipts={}
    for roll in trial.KEYS:
        if (a.out/'pause').exists():return
        folder=a.out/roll
        if not folder.exists():
            tmp=a.out/('.'+roll+'-'+str(time.time_ns()))
            tmp.mkdir()
            mix.sync(a);start=clock();logs=[]
            for r in doc[roll]:
                ct=trial.cut(a.root,r)
                for j,rail in enumerate(r['marks']):
                    line=np.asarray(rail)-r['origin']
                    b,n=fixed14.plane(ct,line)
                    h,_=ax.predict(ct,b,n,line,model,None,'ct',True)
                    mix.sync(a)
                    p=tmp/(str(r['id'])+'-'+str(j)+'.npy')
                    with p.open('xb')as f:np.save(f,h)
                    require(np.array_equal(h,np.load(p,allow_pickle=False),equal_nan=True),'Readback mismatch')
                    logs.append(dict(id=r['id'],trace=j,hash=sha(p),t=clock()-start))
            lock(tmp/'timing.json',logs)
            tmp.rename(folder)
        f=folder/'timing.json';logs=read(f)
        require(len(logs)==36 and np.min(np.diff([0]+[t['t']for t in logs]))>0,'Timing mismatch')
        for q in logs:require(sha(folder/(str(q['id'])+'-'+str(q['trace'])+'.npy'))==q['hash'],'Changed file')
        print(roll,len(logs),round(logs[-1]['t'],2),flush=True)
        receipts[roll]=sha(f)
    require(identity(a)==cfg,'Input changed')
    lock(a.out/'sealed.json',dict(traces=receipts,config=sha(a.out/'config.json')))
def grade(a,doc):
    seal=read(a.out/'sealed.json')
    require(sha(a.out/'config.json')==seal['config']and identity(a)==read(a.out/'config.json'),'Changed run')
    refs=read(a.references)
    require(refs['predictions']==sha(a.primary/'sealed.json'),'Primary reference changed')
    prior=read(a.primary/'sealed.json');extra=read(a.mixed/'sealed.json')
    groups=[]
    for k in trial.KEYS:
        clocks={};folders={};dur={'ct':0.}
        for path,m,hashval in [(a.primary/k/q,('reference'if q=='RC14'else q),prior['traces'][k+'/'+q])for q in trial.ARMS]+[
                        (a.out/k,'RC14',seal['traces'][k])]:
            rec=path/'timing.json'
            require(sha(rec)==hashval,'Invalid primary timings')
            clocks[m]={(t['id'],t['trace']):t for t in read(rec)}
            folders[m]=path
            dur[m]=max(t['t']for t in clocks[m].values())
        records=[]
        for r in doc[k]:
            i=r['id'];ct=trial.cut(a.root,r)
            source=refs['sites'][str(i)]
            (surf,sk),(side,sj)=[surface(a.root,source[label],r)for label in ('a','b')]
            require(sk==sj,'Different scan')
            folder=a.mixed/str(i)
            require(extra['sites'][str(i)]==sha(folder/'timing.json'),'Supplemental inputs changed')
            info=mix.read_site(folder,r)
            batch=[]
            for j,rail in enumerate(r['marks']):
                b,n=fixed14.plane(ct,np.array(rail)-r['origin'])
                values={};deadline={}
                def add_path(key,p,tm):
                    require(sha(p)==tm['hash'],'Altered curve')
                    h=np.load(p,allow_pickle=False)
                    require(h.shape==b.shape[:2],'Changed trace')
                    q=b+h[...,None]*n
                    values[key]=np.where(((q>=0)&(q<=255)).all(-1),h,np.nan)
                    deadline[key]=tm['t']<=60.
                for m,d in folders.items():add_path(m,d/(str(i)+'-'+str(j)+'.npy'),clocks[m][i,j])
                t=info['arms']['ct'][j]
                add_path('ct',folder/('ct-'+str(j)+'.npy'),dict(t,t=t['t']+info['load']+dur['ct']))
                batch.append(score(j,b,n,(surf,side),values,deadline))
            dur['ct']+=info['load']+info['arms']['ct'][-1]['t']
            stats=add(batch)
            for band in stats.values():
                for rec in band['results'].values():
                    rec['all_six']=int(rec['strict95']==6)
                    rec['all_six60']=int(rec['strict95_60']==6)
            records.append(dict(site=i,stats=stats))
        total=add([q['stats']for q in records])
        groups.append(dict(roll=k,sites=records,stats=total,time=dur))
        print(k,[(m,t['target'],t['other'],t['strict95'])for m,t in total['outer']['results'].items()if m in ('ct','RC14','reference','Relay')],flush=True)
    summaries={'open':compare(groups[:7]),'comparison':compare(groups[7:]),'all':compare(groups)}
    lock(a.out/'scores.json',dict(charts=groups,groups=summaries,source=sha(a.out/'sealed.json'),references=sha(a.references),
        encoding={'RC14':'trained on CT only','ct':'CT inference after fiber-assisted fitting','reference':'primary RC14'},script=sha(Path(__file__))))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['run','grade'])
    for k in ('inputs','root','primary','out','model','scroll-trace','cubes','mixed','references'):
        p.add_argument('--'+k,type=Path,required=k in ('inputs','root','primary','out','model','scroll-trace','mixed'))
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a=p.parse_args();a.secondary=None;a.fetch=False
    require(__debug__,'Please use Python with checks enabled')
    w.setup(a)
    doc=trial.release_inputs(a.root,read(a.inputs))
    (run if a.phase=='run'else grade)(a,doc)
if __name__=='__main__':main()
