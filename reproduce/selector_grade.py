"""Object-level and chart-level comparisons on unambiguous original labels only."""
from pathlib import Path
from scipy import ndimage as nd
from PIL import Image
from selector_check import GATES,read,sha,ensure,access,np,prepared,validate,save,identity,ARMS
from panel_grade import counts,separate
from order_replay import asset

def masks(a,m,c):
    g=m['groups'][c]
    src=asset(m,c,a.root,'origin_label.png',a.fetch)
    with Image.open(src)as im:y=np.asarray(im)
    ensure(list(y.shape)==g['size']and np.isin(y,[0,1,2,255]).all(),'Bad label type')
    output=[]
    for r in g['rows']:
        _,_,v=prepared(a,c,r)
        j,i=r['yx'];label=y[j:j+384,i:i+384]
        ensure(label.shape==v.shape,'Wrong label crop')
        active=v&(label<2)&access.eligible(g,r)
        # Evaluate eroded labels without a partial stencil on crop borders.
        sub=y[max(j-3,0):j+387,max(i-3,0):i+387]
        touches=np.logical_and(*(nd.maximum_filter(sub==q,7,mode='constant')for q in (0,1)))
        a0,a1=min(3,j),min(3,i)
        eroded=~touches[a0:a0+384,a1:a1+384]
        output.append((r,v,active,label[active]==1,eroded[active]))
    return output
def one(a,m,group,names):
    logs={k:validate(a,group,names,m,k)for k in ARMS}
    book={};pred={};times={};cost={};labs=[];interior=[];spans=[];charts=[];windows=[]
    for mi,method in enumerate(ARMS):
        info=logs[method]
        views=[u for g in info['charts'].values()for u in g['views']]
        cost[method]=dict(seconds=info['seconds'],examples=sum(t['forward_examples']for t in info['charts'].values()),
             views=len(views),under5=sum(v['completed']<=5 for v in views),under60=sum(v['completed']<=60 for v in views),
             warm=info['warm_seconds'])
    for i,c in enumerate(names):
        def record(key,y,t):
            pred.setdefault(key,[]).append(y)
            times.setdefault(key,[]).append(t)
        measured=masks(a,m,c)
        chart=book[c]=dict(kind=m['groups'][c]['kind'],windows={},methods={})
        for r,v,f,y,u in measured:
            labs.append(y);interior.append(u)
            spans.append(np.full(len(y),len(windows),'i4'))
            charts.append(np.full(len(y),i,'i4'))
            windows.append(r['uid'])
            chart['windows'][r['uid']]=dict(measured=r['measured'],used=len(y),positive=int(y.sum()),
                       excluded=not access.eligible(m['groups'][c],r))
        label=np.concatenate([v[3]for v in measured])
        def count(s):return counts(label,s,np.zeros(len(label),'i4'),np.ones(len(label),bool),False)
        for k in ARMS:
            log=logs[k]['charts'][c]
            views={v['id']:v for v in log['views']}
            pairs=[];seconds=[];raw=[]
            for r,v,f,y,u in measured:
                pid=r['uid']
                rec=views[pid]
                scores=np.load(a.out/group/k/(pid+'.npy'),allow_pickle=False)
                av=np.asarray(rec['available'],bool)
                ensure(np.isfinite(scores).all() and scores.shape==(2,384,384) and not scores[~av].any()
                     and not scores[:,~v].any()and av.any()==v.any(),'Changed support or unmeasured order')
                if k not in ('automatic','order','pilot')and k not in GATES:ensure(not v.any()or av.all(),'Full comparison missing an order')
                pairs.append(scores[:,f]);raw.append(scores[:,v])
                seconds.append(np.full(f.sum(),rec['completed'],'f8'))
            values=np.hstack(pairs)
            full=np.hstack(raw)
            t=np.concatenate(seconds)
            record(k,values.max(0),t)
            result=chart['methods'][k]=dict(orders=log['orders'],chart=count(values.max(0)))
            if k in ('automatic','order'):
                result['choice']=log.get('decision',{})
                ensure(log['orders']==logs['automatic']['charts'][c]['orders'],'Variable order in depth study')
            if k in GATES:
                result['choice']=log['decision']
                ensure(log['orders']==logs['equal']['charts'][c]['orders'],'Gate polarity mismatch')
                continue
            if k in ('automatic','pilot','order'):continue
            directions=[]
            for j in (0,1):
                record(k+'_'+str(j),values[j],t)
                directions.append(count(values[j])['tp'])
            result['directions']=directions
            # Observed direction baseline. This summary is available only after a whole chart.
            picks,z=separate(full)
            result['separation']=picks
            finished=np.full(len(t),log['seconds'],'f8')
            record(k+'_sep',values[picks].max(0),finished)
            record(k+'_oracle',values[int(np.argmax(directions))],finished)
    y=np.concatenate(labs);ii=np.concatenate(interior)
    ids=np.concatenate(spans);source=np.concatenate(charts)
    known=np.ones(len(y),bool)
    if not len(y):return dict(charts=book,cost=cost,results={},scored=0)
    def score(s,tm,main):
        full=counts(y,s,ids,known,main)
        row=dict(full=full)
        if main:
            row['interior']=counts(y[ii],s[ii],ids[ii],known[ii],False)
            def subset(mask):return counts(y[mask],s[mask],ids[mask],known[mask],False)
            row['omit']={name:subset(source!=i)for i,name in enumerate(names)}
            # Every entry on the same physical render is one cluster.
            stamps=[m['groups'][c]['stamp']for c in names]
            row['without_render']={s0:subset(~np.isin(source,[i for i,v in enumerate(stamps)if v==s0]))for s0 in sorted(set(stamps))}
            corrected=[j for j,c in enumerate(names)if book[c]['kind']=='corrected']
            if corrected:row['without_correction']=subset(~np.isin(source,corrected))
        for t in (5,60):
            arrived=tm<=t
            row[str(t)]=dict(full,complete=True)if arrived.all()else dict(counts(y,s,ids,arrived,False),complete=False)
        return row
    results={k:score(np.concatenate(p),np.concatenate(times[k]),k in ARMS)for k,p in pred.items()}
    ensure(len({r['full']['fp']for r in results.values()})==1,'Unequal false positives')
    # Paired differences per source at a *local* budget. Never treat correlated pixels
    # as independent trials. Preserve signed results even for near-empty sources.
    rng=np.random.default_rng(241266)
    informative=[name for name in names if all(book[name]['methods']['four']['chart'][x]>0 for x in ('positive','negative'))]
    stats={}
    if informative:
        choices=rng.integers(len(informative),size=(10000,len(informative)))
        for k in ARMS:
            ratio=[];diff=[]
            for name in informative:
                table=book[name]['methods']
                ref=table['four']['chart']
                delta=table[k]['chart']['tp']-ref['tp']
                ratio.append(delta/ref['positive']);diff.append(delta)
            r=np.asarray(ratio)
            stats[k]=dict(sources=informative,difference=diff,recall=ratio,mean=float(r.mean()),
                       ci=np.percentile(r[choices].mean(1),[2.5,97.5]).tolist())
    renders={}
    for i,c in enumerate(names):renders.setdefault(m['groups'][c]['stamp'],[]).append(i)
    render_stats={}
    for stamp,indices in renders.items():
        keep=np.isin(source,indices)
        render_stats[stamp]={method:counts(y[keep],np.concatenate(pred[method])[keep],ids[keep],known[keep],False)
               for method in ARMS}
    informative=[t for t,v in render_stats.items()if v['four']['positive']and v['four']['negative']]
    paired={}
    if informative:
        s=rng.integers(len(informative),size=(10000,len(informative)))
        for method in ARMS:
            def delta(t):
                row=render_stats[t];refv=row['four']
                return (row[method]['tp']-refv['tp'])/refv['positive']
            d=np.array([delta(t)for t in informative])
            paired[method]=dict(n=len(d),wins=int((d>0.).sum()),losses=int((d<0.).sum()),
                 mean=float(d.mean()),ci=np.percentile(d[s].mean(1),[2.5,97.5]).tolist())
    return dict(charts=book,cost=cost,results=results,by_source=stats,scored=len(y),positives=int(y.sum()),
                by_render=render_stats,paired=paired)
def grade(a):
    seal=read(a.out/'sealed.json')
    ensure(sha(a.out/'config.json')==seal['config']and identity(a)==read(a.out/'config.json'),'Predictions changed')
    m,groups=access.catalog()
    ensure(set(seal['timing'])=={k+'/'+method for k in groups for method in ARMS},'Incomplete study')
    for k,d in seal['timing'].items():ensure(d==sha(a.out/k/'receipt.json'),'Change after sealing')
    scores={}
    for k,names in groups.items():
        s=scores[k]=one(a,m,k,names)
        print(k,s['scored'],s.get('positives'),[(m,u['full']['tp'],u['full']['fp'])for m,u in s['results'].items()if m in ARMS],flush=True)
    record=dict(seal=sha(a.out/'sealed.json'),groups=scores)
    dest=a.out/'scores.json'
    if not dest.is_file():save(dest,record)
    ensure(read(dest)==record,'Changed analysis')
