"""Compare accepted proposals and losses at the same seven review slots in every object."""
from pathlib import Path
from revision_check import pair,w,edit,np,sha,read,require,lock,config,verified
from pair_grade import surface,intersect,classify,strip,add

def pair_counts(b,n,xy,ref,original,proposed):
    a,other=ref
    u=classify(a,other,original)
    v=classify(a,other,proposed)
    out={}
    for band,r in [('full',0),('outer',12)]:
        valid=(np.abs(np.arange(len(b))-len(b)//2)[:,None]>r)&np.isfinite(a)
        dual=valid&np.isfinite(other)
        measures=[]
        for height,y in [(original,u),(proposed,v)]:
            info=strip(b,n,height,valid,y,r)
            info.update(target=int((valid&(y==0)).sum()),other=int((dual&(y==1)).sum()),
                   wrong_traces=int(np.any(dual&(y==1))),missing=int((valid&(y==3)).sum()))
            measures.append(info)
        first,last=measures
        require(first['missing']==last['missing'],'Support changed')
        out[band]=dict(first=first,last=last,measured=int(valid.sum()),dual=int(dual.sum()),
                exact=int(dual[xy]and u[xy]==1),measurable=int(dual[xy]),eligible=int(first['assessed_sides']==2),
                better=int(first['strict95']<last['strict95']),worse=int(first['strict95']>last['strict95']),
                fixed=int((dual&(u==1)&(v==0)).sum()),unknown=int((dual&(u==1)&(v==2)).sum()),
                introduced=int((dual&(u!=1)&(v==1)).sum()),miss=int((valid&(u==0)&(v!=0)).sum()))
    return out
def report(samples,picks):
    chosen=[samples[j]for j in picks]
    check=set(picks)
    prior=add([s['first']for s in samples])
    after=add([s['last'if j in check else'first']for j,s in enumerate(samples)])
    changes=add(chosen)
    for k in ('first','last'):changes.pop(k)
    changes.update(prior=prior,after=after,selected=len(picks),attempted=len(samples),
            found=sum(t['first']['wrong_traces']for t in chosen),eligible_all=sum(s['eligible']for s in samples))
    require(prior['strict95']+changes['better']-changes['worse']==after['strict95'],'Acceptable strip transitions')
    require(prior['other']-changes['fixed']-changes['unknown']+changes['introduced']==after['other'],'Competing transitions')
    return changes
def combine(whole):
    rng=np.random.default_rng(240636)
    m=len(whole)
    draws=np.argpartition(rng.random((10000,m,36)),6,axis=-1)[:,:,:7]
    obj=np.arange(m)[None,:,None]
    result={}
    for band in ['full','outer']:
        result[band]={}
        for key in pair.ARMS:
            base=[w['methods'][key]for w in whole]
            sel=add([t['results'][band]['rank']for t in base])
            control=add([t['results'][band]['first7']for t in base])
            random={}
            for metric in ['strict95','target','other','wrong_traces','intact']:
                diff=np.array([[v[band]['last'][metric]-v[band]['first'][metric]for v in t['records']]for t in base])
                array=diff[obj,draws].sum((1,2))
                net=sel['after'][metric]-sel['prior'][metric]
                sign=-1 if metric in ('other','wrong_traces')else 1
                random[metric]=dict(observed=net,expected=float(diff.sum()*7/36),interval=np.percentile(array,[2.5,97.5]).tolist(),
                    equal_or_better=float((sign*array>=sign*net).mean()))
            result[band][key]=dict(ranked=sel,schedule=control,random_changes=random,
                seconds=sum(t['seconds']for t in base),initial=sum(t['previous']for t in base),
                completed=sum(t['seconds']+t['previous']<=60 for t in base),
                skipped=sum(t['skipped']for t in base))
    return result
def grade(a,doc):
    seal=read(a.out/'sealed.json')
    require(seal['config']==sha(a.out/'config.json')and config(a)==read(a.out/'config.json'),'Ranking configuration changed')
    geom=read(a.references)
    require(geom['predictions']==sha(a.primary/'sealed.json'),'Reference changed')
    panel=[]
    for roll in pair.KEYS:
        root=a.out/roll
        require(seal['files'][roll]==sha(root/'ranking.json'),'Unsealed rankings')
        rec=verified(a,roll)
        methods=rec['rows']
        for m in methods.values():m['records']=[]
        for row in doc[roll]:
            i=row['id']
            ct=pair.cut(a.root,row)
            item=geom['sites'][str(i)]
            (f,ka),(g,kb)=[surface(a.root,item[z],row)for z in ('a','b')]
            require(ka==kb,'Reference volumes')
            for j,rail in enumerate(row['marks']):
                b,n=edit.fixed14.plane(ct,np.array(rail)-row['origin'])
                first,na,_=intersect(f,b,n)
                other,nb,_=intersect(g,b,n)
                delta=abs(other-first)
                other[~((np.abs(np.sum(na*nb,-1))>=.7)&(delta>=12)&(delta<=56))]=np.nan
                for key,m in methods.items():
                    idx=len(m['records'])
                    entry=m['items'][idx]
                    require(entry['id']==i and entry['trace']==j,'Changed order')
                    with np.load(root/(key+'-'+str(idx)+'.npz'))as z:
                        prior,after=[edit.review14.verify(ct,z[part]-row['origin'],z['measured'],b,n)for part in ('before','after')]
                        require(z['before'][tuple(entry['yx'])].tolist()==entry['xyz'],'Wrong marker')
                        if not entry['eligible']:require(np.array_equal(z['before'],z['after']),'A skipped input changed')
                    m['records'].append(pair_counts(b,n,tuple(entry['yx']),(first,other),prior,after))
        for key,m in methods.items():
            m['skipped']=sum(not m['items'][j]['eligible']for j in m['selected'])
            m['results']={band:{name:report([r[band]for r in m['records']],sel)
                       for name,sel in [('rank',m['selected']),('first7',list(range(7)))]}for band in ['full','outer']}
        panel.append(dict(roll=roll,methods=methods))
        r=methods['Relay']['results']['full']['rank']
        print(roll,r['better'],r['worse'],r['prior']['other'],r['after']['other'],flush=True)
    groups={'open':combine(panel[:7]),'comparison':combine(panel[7:]),'all':combine(panel)}
    lock(a.out/'events.json',panel)
    for o in panel:
        for v in o['methods'].values():
            v.pop('records')
            v.pop('items')
    lock(a.out/'scores.json',dict(objects=panel,groups=groups,source=sha(a.out/'sealed.json'),
          events=sha(a.out/'events.json'),references=sha(a.references),script=sha(Path(__file__))))
