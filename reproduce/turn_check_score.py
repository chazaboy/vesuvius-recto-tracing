"""Score locked turns without using the neighboring turns during geometry generation."""
from turn_check import ref,ARMS,registration,crossings,tag,saved,np,sha,read,require,lock

def counts(v):return np.bincount(v,minlength=5).tolist()
def contacts(q):return q[1]+q[2]
def select(full):
    b=full['Bare'];x=full['Axis'];m=full['Mounted'];p=full['Presence']
    key='Axis'if x[0]>max(b[0],p[0])and contacts(x)<=min(contacts(b),contacts(p))else'Bare'
    r=full[key]
    return key,bool(r[0]>m[0]and contacts(r)<contacts(m)and 10*r[4]<sum(r))
def report(rows,a,development):
    j=np.repeat(np.array([r['station']for r in rows]),10)
    cat=lambda name:np.concatenate([r[name]for r in rows])
    early=np.repeat(np.array([not r['missing']for r in rows]),10)
    flat=lambda m,k:np.concatenate([r['results'][m][k]for r in rows])
    ok=cat('separated').astype(bool)
    far=np.tile(np.array([1,1,1,0,0,0,0,1,1,1],bool),len(rows))
    lines={m:flat(m,'codes')for m in ARMS}
    arrived={m:np.repeat(np.array([r['results'][m]['seconds']<=60 for r in rows]),10)for m in ARMS}
    unique=np.logical_and.reduce([flat(m,'count')==1 for m in ARMS])
    common=np.logical_and.reduce([v!=4 for v in lines.values()])
    regions=dict(all=np.ones(len(j),bool),separated=ok,common=common,common_separated=common&ok,unique=unique,
          common_far=common&far,far=far,complete_ct=early,middle=np.repeat([r['turn']==1 for r in rows],10))
    groups={k:{m:counts(v[mask])for m,v in lines.items()}for k,mask in regions.items()}
    groups['deadline']={m:counts(np.where(arrived[m],v,4))for m,v in lines.items()}
    key,advance=select(groups['all'])if a.cohort=='initial'else(development['key'],development['advance'])
    require(key in ('Axis','Bare'),'Development choice')
    n=int(j.max())+1
    resample=np.random.default_rng(250342).integers(0,n,size=(10000,n))
    pairs={}
    for m,left in lines.items():
        right=lines[key]
        both=(left!=4)&(right!=4)
        masks=dict(all=regions['all'],paired=both,paired_far=both&far,paired_separated=both&ok,
           paired_single=(flat(m,'count')==1)&(flat(key,'count')==1))
        def test(mask):
            def effect(l,r):
                blocks=np.bincount(j,weights=(r.astype(int)-l.astype(int))*mask,minlength=n).astype(int)
                return dict(difference=int(blocks.sum()),by_station=blocks.tolist(),
                     interval=np.percentile(blocks[resample].sum(1),[2.5,97.5]).tolist())
            return dict(baseline=counts(left[mask]),candidate=counts(right[mask]),
                target=effect(left==0,right==0),competitor=effect(np.isin(left,[1,2]),np.isin(right,[1,2])),
                transitions=np.bincount((left[mask]*5+right[mask]).astype(int),minlength=25).reshape(5,5).tolist())
        pairs[m]={label:test(mask)for label,mask in masks.items()}
    times={}
    for m in ARMS:
        data=[r['results'][m]for r in rows]
        times[m]=dict(seconds=sum(x['seconds']for x in data),ontime=int(arrived[m].sum())//10,
               historical=sum(x['old']for x in data),missing=sum(x['nodes']==0 for x in data),
               fallback=sum(x['fallback']for x in data))
    sensitivity={mode:{m:np.sum([r['results'][m][mode]for r in rows],axis=0).tolist()for m in ARMS}
                 for mode in ('surface','vertex')}
    return dict(key=key,advance=advance if a.cohort=='initial'else None,n=n,labels=crossings.LABELS,
                groups=groups,pairs=pairs,times=times,distances=sensitivity)
def score(a,folder):
    cohort=ref.MAN['cohorts'][a.cohort]
    seal=read(folder/'sealed.json')
    require(sha(folder/'config.json')==seal['protocol']and read(folder/'config.json')==registration(a)
        and sha(folder/'guides.json')==seal['guides'],'Changed run')
    expected={tag(j,t)+'/'+m for j in range(len(cohort))for t in range(3)for m in ARMS}
    require(set(seal['rows'])==expected,'Incomplete cohort')
    dev=None
    if a.cohort!='initial':
        require(a.development,'Missing initial report')
        dev=read(a.development/'report.json')
        require(dev['cohort']=='initial'and dev['seal']==sha(a.development/'sealed.json')
             and select(dev['groups']['all'])==(dev['key'],dev['advance']),'Wrong development gate')
    crossings.checked_tests()
    axis=sorted(ref.document(a,ref.MAN['axis'],'axis.z')['control_points'],key=lambda r:r['z'])
    guides=read(folder/'guides.json')
    rows=[]
    for j,(i,*order)in enumerate(cohort):
        v,c=ref.load_line(a,i)
        for place,g in enumerate(order):
            doc=guides[j*3+place]
            require(doc['id']==tag(j,place)and np.array_equal(doc['marks'],c[g+ref.G]),'Changed guide')
            t,comp,valid=ref.competitors(v,c,axis,g,place)
            direction,span=crossings.reference(t,comp,valid)
            row=dict(station=j,turn=place,missing=doc['missing'],separated=(span>8.).tolist(),results={})
            for m in ARMS:
                label=tag(j,place)+'/'+m
                p=folder/'records'/label
                require(sha(p/'record.json')==seal['rows'][label],'Changed entry')
                info=saved(p)
                grid=np.load(p/'g.npy',allow_pickle=False)
                default=[0,0,0,0,10]
                if grid.size:
                    r=crossings.rate(grid,t,direction,span)
                    vertex=ref.calculate(grid,t,comp,valid,False)
                    surface=ref.calculate(grid,t,comp,valid,True)
                else:
                    r=dict(codes=[4]*10,count=[0]*10,nodes=0,area=0.)
                    vertex=surface=default
                row['results'][m]=dict(**r,seconds=info['seconds'],old=info['old'],vertex=vertex,surface=surface,
                        fallback=info['details'].get('mode')=='unchanged')
            rows.append(row)
        print('Scored',j+1,flush=True)
    stats=report(rows,a,dev)
    lock(folder/'evaluations.json',rows)
    lock(folder/'report.json',dict(stats,cohort=a.cohort,seal=sha(folder/'sealed.json'),
         initial=sha(a.development/'report.json')if dev else None,rows=sha(folder/'evaluations.json')))
    print('Choice',stats['key'],'gate',stats['advance'],stats['groups']['all'],stats['groups']['common'])
