"""Verify on identical archived geometry how many wrong-layer traces a review queue finds."""
from pathlib import Path
import sys,time,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import wide_replay as w
from wide_replay import np,torch,require,read,sha,lock,ARMS
import review14,span14
PIN={'relay_check.py':'80027ec3cc2c7254b603ae729bf3f18fa071a287cb290bbb15ec08ad5f9752ff'}
LABELS=['jump','foreign','Relay','RC14']
def source(a,names):
    base=w.config(a,names)
    stamp=read(a.out/'sealed.json')
    require(stamp['config']==sha(a.out/'config.json')and base==read(a.out/'config.json'),'Changed geometry run')
    return dict(inputs=sha(a.out/'sealed.json'),check=PIN,script=sha(Path(__file__)),review=sha(Path(review14.__file__)))
def geom(a,k):
    stamp=read(a.out/'sealed.json')
    ct=w.reader(a,k,'volume')
    lines=np.load(a.out/'marks'/(k+'.npy'),allow_pickle=False)
    curves=[{}for _ in lines]
    for m in ARMS:
        root=a.out/'curves'/k/m
        require(stamp['files'][k+'/'+m]==sha(root/'times.json'),'Changed trace directory')
        rows=read(root/'times.json')
        require(len(rows)==len(lines),'Missing track')
        for j,r in enumerate(rows):
            p=root/(str(j)+'.npy')
            require(sha(p)==r['hash'],'Changed archive')
            curves[j][m]=np.load(p,allow_pickle=False)
    return ct,lines,curves
def supported(ct,b,n,h):
    mesh=b+h[...,None]*n
    return ((mesh>=0)&(mesh<=np.asarray(ct.shape[::-1])-1)).all(-1)
def examine(pair,raw,rail,archive):
    models,ref=pair
    rel,_,net=models
    start=time.perf_counter()
    _,_,s,tr=rel.inputs(raw,rail,24)
    h,p=rel.existing(s,tr)
    base,n=w.sg.seed_grid(raw,rail,64,2)
    y,ev,err=ref.capture(raw,base,n,h,p)
    t1=time.perf_counter()
    rank,location,downstream,jump,foreign=ref.maps(y,ev,err)
    visible=supported(raw,base,n,y)
    points=[[score,*ref.peak(overlay,visible)]for score,overlay in [(float(jump.max()),jump),(float(foreign.max()),foreign),(rank,location)]]
    t2=time.perf_counter()
    if archive is None:archive={k:y for k in ARMS}
    require(np.array_equal(y,archive['Relay'],equal_nan=True),'Upstream review changed the trace')
    t3=time.perf_counter()
    predicted,_,ok=span14.potentials(raw,base,n,rail,net)
    predicted[~ok]=0.
    info={}
    for method in ['Relay','Wide','RC14']:
        h=archive[method]
        sc,pos,v=review14.field(predicted,h,supported(raw,base,n,h))
        info[method]=[sc,*pos]
        if method=='Relay':
            cells=np.stack([jump,foreign,downstream,v],-1).astype('f4')
            end=time.perf_counter()
    require(np.isfinite(cells).all(),'Invalid priority')
    return dict(scores=points+[info['Relay']],other=info,times=[t1-start,t2-t1,end-t3]),cells
@torch.inference_mode()
def run(a,names):
    lock(a.review/'config.json',source(a,names))
    models,_=w.install(a)
    pair=models,w.load_relay(a.relay,PIN)
    sample=w.META['groups']['original31'][0]
    examine(pair,w.reader(a,sample,'volume'),w.inputs(a,sample)[0][1],None)
    receipts={}
    for k in names:
        if (a.review/'pause').exists():return
        final=a.review/k
        record=final/'review.json'
        if not record.exists():
            d=a.review/('.'+k+'-'+str(time.time_ns()))
            d.mkdir()
            raw,rails,traces=geom(a,k)
            report=[];maps=[]
            for line,curves in zip(rails,traces):
                row,v=examine(pair,raw,line,curves)
                report.append(row)
                maps.append(v.reshape(-1,4))
            path=d/'fields.npy'
            np.save(path,np.concatenate(maps))
            lock(d/'review.json',dict(records=report,digest=sha(path)))
            d.rename(final)
            print(k,len(report),np.round(np.sum([r['times']for r in report],0),2),flush=True)
        receipts[k]=sha(record)
    lock(a.review/'sealed.json',dict(regions=receipts,config=sha(a.review/'config.json')))
def marks_for(row,mask,mesh):
    score,r,c=row
    match=mask[r,c]
    grid=np.linalg.norm(np.argwhere(mask)-np.array([r,c]),axis=1)
    space=np.linalg.norm(mesh[mask]-mesh[r,c],axis=1)
    return [score,match,(grid<=4).any(),(grid<=8).any(),(space<=8).any()]
def build(a,k,receipt):
    record=a.review/k/'review.json'
    require(sha(record)==receipt,'Edited review record')
    saved=read(record)
    archive=a.review/k/'fields.npy'
    require(sha(archive)==saved['digest'],'Edited review map')
    rows=saved['records']
    prob=np.load(archive,allow_pickle=False)
    ct,rails,traces=geom(a,k)
    truth=w.inputs(a,k)
    require(len(truth)==len(rows)==len(rails),'Bad chart count')
    labels=w.reader(a,k,'mask')
    t=0;table=[];maps=[]
    for (sheet,line),rail,curves,row in zip(truth,rails,traces,rows):
        require(np.array_equal(rail,line),'Wrong guide')
        base,n=w.sg.seed_grid(ct,rail,64,2)
        use,_=w.eval_mask(labels,sheet,base,n)
        arr={}
        for method,h in curves.items():
            xyz=base+n*h[...,None]
            result=w.codes(ct,labels,sheet,base,n,h)
            wrong=(result==1)&use
            options=row['scores']if method=='Relay'else [row['other'][method]]
            arr[method]=[int(wrong.sum()),*[v for q in options for v in marks_for(q,wrong,xyz)]]
            if method=='Relay':
                npts=use.size
                v=prob[t:t+npts].reshape((*use.shape,4));t+=npts
                unseeded=np.arange(len(use))!=len(use)//2
                maps.append(np.concatenate([v,np.stack([use,wrong,(result==0)&use],-1)],-1)[unseeded].reshape(-1,7))
        table.append(arr)
    require(t==len(prob),'Extra vertices')
    return {m:np.array([r[m]for r in table])for m in ARMS},np.concatenate(maps),np.sum([r['times']for r in rows],0)
def summary(rows,rules):
    n=len(rows)
    events=rows[:,0].astype(int)
    touched=events>0
    q=int(np.rint(.2*n))
    out={}
    for i,label in enumerate(rules):
        v=rows[:,1+5*i:6+5*i]
        order=np.argsort(-v[:,0],kind='stable')
        chosen=order[:q]
        yes=touched[order]
        ap=((np.cumsum(yes)/np.arange(1,n+1))*yes).sum()/max(1,int(yes.sum()))
        counts=dict(traces=int(touched[chosen].sum()),contacts=int(events[chosen].sum()),ap=float(ap))
        for j,col in enumerate(['exact','grid4','grid8','xyz8'],1):
            counts[col]=int(v[chosen,j].sum())
            counts[col+'_all']=int(v[:,j].sum())
        out[label]=counts
    return dict(n=n,affected=int(touched.sum()),contacts=int(events.sum()),queued=q,found=out)
def positions(cells):
    out={}
    for i,name in enumerate(LABELS):
        order=np.argsort(-cells[:,i],kind='stable')
        group=out[name]={}
        for pct in [.01,.05,.10]:
            k=int(np.rint(len(cells)*pct))
            numbers=np.sum(cells[order[:k],4:],axis=0,dtype='i8')
            group[str(int(100*pct))]=dict(n=k,eligible=int(numbers[0]),other=int(numbers[1]),target=int(numbers[2]))
    return out
def intervals(parts):
    # Re-rank within every sampled set of regions. Maintain stable tie breaks.
    rng=np.random.default_rng(221429)
    rows=[item['Relay']for item in parts]
    delta=[]
    for select in rng.integers(0,len(rows),(2000,len(rows))):
        a=summary(np.concatenate([rows[k]for k in select]),LABELS)['found']
        delta.append([a['RC14'][k]-a['Relay'][k]for k in ['traces','contacts','exact','xyz8','ap']])
    ci=np.percentile(delta,[2.5,97.5],axis=0)
    return dict(zip(['traces','contacts','exact','xyz8','ap'],ci.T.tolist()))
def grade(a,names):
    stamp=read(a.review/'sealed.json')
    require(stamp['config']==sha(a.review/'config.json')and read(a.review/'config.json')==source(a,names),'Wrong review run')
    require(list(sorted(stamp['regions']))==sorted(names),'Incomplete review')
    result={}
    for group,all_names in w.panels().items():
        blocks=[];vertex=[];timing=[];local={}
        for k in all_names:
            if k not in names:continue
            part,cells,ts=build(a,k,stamp['regions'][k])
            blocks.append(part);vertex.append(cells);timing.append(ts.tolist())
            local[k]=summary(part['Relay'],LABELS)
        if not blocks:continue
        stats={m:summary(np.concatenate([b[m]for b in blocks]),LABELS if m=='Relay'else ['RC14'])for m in ARMS}
        summary_record=dict(metrics=stats,regions=local,seconds=np.sum(timing,axis=0).tolist(),
               ci=intervals(blocks),positions=positions(np.concatenate(vertex)),points=sum(len(v)for v in vertex))
        print(group,stats['Relay'],summary_record['seconds'],flush=True)
        result[group]=summary_record
    lock(a.review/'summary.json',dict(results=result,seal=sha(a.review/'sealed.json')))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['run','grade'])
    for name in ['cubes','secondary','scroll-trace','relay','out','review']:
        p.add_argument('--'+name,type=Path,required=name not in ['secondary','relay'])
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    a.fetch=False
    require(a.phase!='run'or a.relay is not None,'Pass --relay for inference')
    w.setup(a)
    keys=read(a.out/'config.json')['inputs']
    names=[k for k in sum(w.panels().values(),[])if k in keys]
    (run if a.phase=='run'else grade)(a,names)
if __name__=='__main__':main()
