"""Evaluate full support, strictly common support, transitions and edits after both seals."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from replicate import (w,np,read,sha,lock,require,base,recto,REVISE,KEYS,ARMS,
    record,depth,check_config)
import pair_grade as ref,revision_grade as grade,replica_edits as edits
from pair_grade import add
def labels(first,second,b,n):
    one,n1,_=ref.intersect(first,b,n)
    two,n2,_=ref.intersect(second,b,n)
    gap=abs(two-one)
    match=np.isfinite(one+two)&(abs(np.sum(n1*n2,-1))>=.7)&(gap>=12)&(gap<=56)
    return one,np.where(match,two,np.nan)
def counts(b,n,ab,field,times,offset):
    a,z=ab
    y={k:ref.classify(a,z,h)for k,h in field.items()}
    keep=(np.abs(np.arange(len(b))-len(b)//2)[:,None]>offset)&np.isfinite(a)
    dual=keep&np.isfinite(z)
    common=np.logical_and.reduce([d!=3 for d in y.values()])
    pop=dict(possible=b.shape[1]*(len(b)-1-2*offset),target=int(keep.sum()),dual=int(dual.sum()),
        shared=int((keep&common).sum()),shared_dual=int((dual&common).sum()))
    post=y['RC14']
    methods={}
    for key,d in y.items():
        same=(d!=3)&(post!=3)
        both=dual&same
        timed=int(times[key]<=60.)
        code=ref.strip(b,n,field[key],keep,d,offset)
        q=dict(target=int((keep&(d==0)).sum()),other=int((dual&(d==1)).sum()),
           dual_target=int((dual&(d==0)).sum()),missing=int((keep&(d==3)).sum()),
           dual_missing=int((dual&(d==3)).sum()),wrong_traces=int(np.any(dual&(d==1))),
           hit2=int((keep&(abs(a-field[key])<=2.)).sum()),
           above8=int((keep&((d==3)|(abs(a-field[key])>8.))).sum()),
           shared_target=int((keep&common&(d==0)).sum()),shared_other=int((dual&common&(d==1)).sum()),
           traces=1,ontime=timed,attempted60=timed*pop['target'],dual60=timed*pop['dual'],**code)
        for label in ('target','other','dual_target','wrong_traces','missing','strict95','intact'):q[label+'60']=timed*q[label]
        q.update(common=int((keep&same).sum()),paired=int(both.sum()),
            hits=int((keep&same&(d==0)).sum()),paired_hits=int((both&(d==0)).sum()),
            wrong=int((both&(d==1)).sum()),new_hits=int((keep&same&(post==0)).sum()),
            new_wrong=int((both&(post==1)).sum()),new_paired_hits=int((both&(post==0)).sum()))
        codes=np.bincount(4*d[dual]+post[dual],minlength=16)
        for j,value in enumerate(codes):q['move'+str(j//4)+str(j%4)]=int(value)
        methods[key]=q
    for key,q in methods.items():
        for stat in ('strict95','strict95_60','wrong_traces','wrong_traces60'):
            x,y0=q[stat],methods['RC14'][stat]
            q[stat+'_gain']=int(y0 and not x);q[stat+'_loss']=int(x and not y0)
    return dict(population=pop,results=methods)
def edit_counts(folder,methods,nth,row,j,ct,b,n,ab):
    for method,table in methods.items():
        item=table['items'][nth]
        xy=tuple(item['yx'])
        require(item['id']==row['id']and item['trace']==j and item['slot']==nth,'Unregistered edit')
        with np.load(folder/(method+'-'+str(nth)+'.npz'),allow_pickle=False)as z:
            prior,after=[recto.review14.verify(ct,z[t]-row['origin'],z['measured'],b,n)for t in ('before','after')]
            require(z['before'][xy].tolist()==item['xyz']and z['after'][xy].tolist()==item['after'],'Exported marker differs')
            if not item['eligible']:require(np.array_equal(z['before'],z['after']),'Ineligible edit')
        report=grade.pair_counts(b,n,xy,ab,prior,after)
        first=ref.classify(*ab,prior);last=ref.classify(*ab,after)
        for band,r in report.items():
            valid=np.isfinite(ab[0][xy])and abs(xy[0]-32)>(12 if band=='outer'else 0)
            r.update(located=int(valid),improved_at=int(valid and first[xy]!=0 and last[xy]==0),
                fixed_at=int(valid and first[xy]==1 and last[xy]==0),lost_at=int(valid and first[xy]==0 and last[xy]!=0),
                worse_at=int(valid and first[xy]!=1 and last[xy]==1))
        table['records'].append(report)
def get_rows(a,k,rows,seal,ranks,meta):
    root=a.root/'geometry'
    loc=a.root/'edits'/k
    require(sha(loc/'ranking.json')==ranks['objects'][k],'Revisions unsealed')
    methods=edits.verify(loc)['rows']
    for t in methods.values():t['records']=[]
    table={m:record(root,m,rows,seal)for m in ARMS}
    times={m:r[-1]['t']for m,r in table.items()}
    feature={m:sum(t['features']for t in r)for m,r in table.items()}
    samples=[];sites=[]
    for r in rows:
        ct=base.cut(a.root,r)
        label=meta['sites'][str(r['id'])]
        (u,p),(v,q)=[ref.surface(a.root,label[name],r)for name in ['a','b']]
        require(p==q and label['a']['name']!=label['b']['name'],'Bad depth comparison')
        events=[]
        for j,marks in enumerate(r['marks']):
            line=np.asarray(marks)-r['origin']
            b,n=w.sg.seed_grid(ct,line,64,2)
            left,axis=w.sg.seed_grid(ct,line,24,2)
            g,t=recto.fixed14.plane(ct,line)
            require(np.array_equal(g,b)and np.array_equal(n,t)and np.array_equal(b[20:-20],left)
                    and np.array_equal(n,axis),'Different physical rays')
            ab=labels(u,v,b,n)
            i=len(samples);geom={};small={};done={}
            for m in ARMS:
                key=table[m][i]
                h=depth(root,r,j,m,key)
                done[m]=key['t']
                plane=left if m=='Native'else b
                vertex=plane+h[...,None]*n
                ok=np.all((vertex>=0)&(vertex<=255),-1)
                h=np.where(ok,h,np.nan)
                if m!='Native':geom[m]=h
                small[m]=h if m=='Native'else h[20:-20]
            stats=dict(full=counts(b,n,ab,geom,done,0),outer=counts(b,n,ab,geom,done,12),
                        central=counts(left,n,[a[20:-20]for a in ab],small,done,0))
            # Independent replay of the original evaluator on a fixed subset of every roll.
            if i in (0,19,35):
                check=ref.score(j,b,n,(u,v),geom,{m:d<=60 for m,d in done.items()})
                for key,new in check.items():
                    for m,terms in new['results'].items():
                        old=stats[key]['results'][m]
                        require(all(value==old[k0]for k0,value in terms.items()if k0 in old),'Changed definition')
            edit_counts(loc,methods,i,r,j,ct,b,n,ab)
            events.append(stats)
            samples.append(dict(id=r['id'],trace=j,stats=stats))
        summed=add(events)
        for result in summed.values():
            for t in result['results'].values():
                t.update(all_six=int(t['strict95']==6),all_six60=int(t['strict95_60']==6))
        sites.append(summed)
    for m,t in methods.items():
        t['skipped']=sum(not t['items'][i]['eligible']for i in t['selected'])
        accepted=[p['slot']for p in t['proofs']if p['t']+t['previous']<=60.]
        t['results']={}
        for band in ['outer','full']:
            trials=[r[band]for r in t['records']]
            choices={'rank':t['selected'],'first7':list(range(7)),'apply_all':list(range(36)),'on_time':accepted}
            t['results'][band]={rule:grade.report(trials,picks)for rule,picks in choices.items()if picks}
        t['nin60']=len(accepted)
    summary=dict(roll=k,stats=add(sites),seconds=times,field=feature)
    return summary,dict(roll=k,methods=methods),samples

def interval(delta):
    d=np.asarray(delta,dtype=int)
    require(len(d)in (2,7,8,9),'Unexpected cluster count')
    rng=np.random.default_rng(4812026)
    def one(q):
        reps=rng.integers(len(q),size=(10000,len(q)))
        return np.percentile(q[reps].sum(1),[2.5,97.5]).tolist()
    r=dict(delta=int(d.sum()),positive=int((d>0).sum()),negative=int((d<0).sum()),
           without_one=[int(d.sum()-d.max()),int(d.sum()-d.min())],ci=one(d))
    if len(d)==9:
        m=np.r_[d[:7],d[7]+d[8]]
        r.update(grouped=one(m),group_wins=int((m>0).sum()),group_losses=int((m<0).sum()))
    return r
def summarize(table,ranks):
    stats=add([i['stats']for i in table])
    timing={m:dict(seconds=sum(r['seconds'][m]for r in table),features=sum(r['field'][m]for r in table),
                   rolls=len(table),complete=sum(r['seconds'][m]<=60 for r in table))for m in ARMS}
    for band,values in stats.items():
        comp={}
        rows=[d['stats'][band]['results']for d in table]
        for key in values['results']:
            u=comp[key]={}
            for metric in ('target','dual_target','other','wrong_traces','target60','other60','strict95','strict95_60',
                 'intact','missing','above8','shared_target','shared_other','hit2'):
                u[metric]=interval([t['RC14'][metric]-t[key][metric]for t in rows])
            for previous,new in [('hits','new_hits'),('paired_hits','new_paired_hits'),('wrong','new_wrong')]:
                u['same_'+previous]=interval([t[key][new]-t[key][previous]for t in rows])
        values['paired']=comp
    rng=np.random.default_rng(240636)
    m=len(ranks)
    draws=np.argpartition(rng.random((10000,m,36)),6,axis=-1)[:,:,:7]
    obj=np.arange(m)[None,:,None]
    revised={}
    for key in REVISE:
        a=[r['methods'][key]for r in ranks]
        method=revised[key]=dict(total=sum(d['seconds']+d['previous']for d in a),initial=sum(d['previous']for d in a),
              review=sum(d['seconds']for d in a),selected=sum(len(d['selected'])for d in a),complete=sum(d['nin60']==7 for d in a),
              verified=sum(v['edited']for d in a for v in d['proofs']),skipped=sum(d['skipped']for d in a),ontime=sum(d['nin60']for d in a))
        for band in ('full','outer'):
            choice=method[band]={}
            for rule in ('rank','first7','apply_all','on_time'):
                values=[]
                for row in a:
                    z=row['results'][band]
                    if rule in z:obs=z[rule]
                    else:
                        require(rule=='on_time'and not row['nin60'],'Unknown edit choice')
                        obs={k:0 for k,v in z['rank'].items()if not isinstance(v,dict)}
                        obs.update(prior=z['rank']['prior'],after=z['rank']['prior'],attempted=36,eligible_all=z['rank']['eligible_all'])
                    values.append(obs)
                choice[rule]=add(values)
            chosen=choice['rank']
            random=choice['random']={}
            for metric in ['target','other','strict95','wrong_traces','intact']:
                delta=np.array([[q[band]['last'][metric]-q[band]['first'][metric]for q in r['records']]for r in a])
                arr=delta[obj,draws].sum((1,2))
                sign=-1 if metric in ('wrong_traces','other')else 1
                net=chosen['after'][metric]-chosen['prior'][metric]
                random[metric]=dict(net=net,expected=float(delta.sum()*7/36),
                    interval=np.percentile(arr,[2.5,97.5]).tolist(),equal_or_better=float((sign*arr>=sign*net).mean()),
                    paired=interval([r['results'][band]['rank']['after'][metric]-r['results'][band]['rank']['prior'][metric]for r in a]))
    return dict(stats=stats,timing=timing,revisions=revised)
def score(a,doc):
    geom=check_config(a)
    dst=a.root/'edits'
    ranks=read(dst/'sealed.json')
    require(sha(dst/'config.json')==ranks['config']and edits.binding(a)==read(dst/'config.json'),'Ranking configuration changed')
    meta=read(a.root/'reference.json')
    require(meta['predictions']==sha(a.root/'geometry/sealed.json'),'References attached to other geometry')
    ref.tests()
    sets=[];groups=[];events={}
    for k in KEYS:
        obs,rank,samples=get_rows(a,k,doc[k],geom,ranks,meta)
        sets.append(obs);groups.append(rank)
        events[k]=dict(geometry=samples,edits={m:d['records']for m,d in rank['methods'].items()})
        print(k,[(m,v['target'],v['other'],v['strict95'])for m,v in obs['stats']['full']['results'].items()],flush=True)
    summary={}
    for key,g in [('all',slice(None)),('open',slice(0,7)),('comparison',slice(7,None))]:
        summary[key]=summarize(sets[g],groups[g])
    for doc in groups:
        for m in doc['methods'].values():
            for key in ('items','records'):m.pop(key)
            m['proofs']=[{k:v for k,v in t.items()if k!='files'}for t in m['proofs']]
    out=a.root/'replication'
    lock(out/'events.json',events)
    lock(out/'scores.json',dict(charts=sets,edits=groups,groups=summary,events=sha(out/'events.json'),
          primary=sha(a.root/'geometry/sealed.json'),ranking=sha(dst/'sealed.json'),
          ref=sha(a.root/'reference.json'),script=sha(Path(__file__))))
    for band,t in summary['all']['stats'].items():
        print(band,t['population'])
        for name,d in t['results'].items():
            print(name,*[d[key]for key in ('target','other','strict95','wrong_traces','ontime','shared_target','shared_other','move10','move01')])
