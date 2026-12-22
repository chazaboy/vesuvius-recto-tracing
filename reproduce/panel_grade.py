"""Evaluate both orders, conditional pilot cost and chart-level alternatives after sealing."""
from panel_order import read,sha,save,panels,verify,ensure,identity,np,ref,ARMS
from scipy import ndimage as nd
from PIL import Image

def separate(p):
    # AndreasHad04/villa-apple-silicon, bench/xs_score.py at bd1c9afd.
    # Apply its rule to the same measured support. Scores are on the common
    # 384-pixel backend, truncated to uint8 only for this direction decision.
    s=[]
    for a in p:
        y=(a*255).astype('u1').astype('f8')/255
        hi=y>.5
        s.append(float(y[hi].mean()-y[~hi].mean())if hi.any()and not hi.all()else None)
    if s==[None,None]:return [0,1],s
    return [int(np.argmax([x if x is not None else -1 for x in s]))],s

def counts(y,s,index,allowed,extra):
    pos=y.sum();neg=len(y)-pos
    cap=int(neg)//100
    ok=allowed&~y
    take=allowed.copy()
    if ok.sum()>cap:
        p=int(ok.sum())-1-cap
        u=np.partition(s[ok],p)[p]
        take=(s>u)&allowed
        rest=cap-int((take&ok).sum())
        tied=s==u
        keys=ref.scatter(np.flatnonzero(tied&ok))
        limit=np.partition(keys,rest)[rest]
        edge=np.flatnonzero(tied&allowed)
        take[edge]=ref.scatter(edge)<limit
    tp=int((take&y).sum());fp=int((take&~y).sum())
    ensure(fp==min(cap,int(ok.sum())),'FP mismatch')
    fixed=(s>=.5)&allowed
    result=dict(positive=int(pos),negative=int(neg),tp=tp,fp=fp,budget=cap,covered=int(allowed.sum()),
                tp50=int((fixed&y).sum()),fp50=int((fixed&~y).sum()),
                worst=int(np.bincount(index[take&~y],minlength=1).max()))
    if extra:
        ap=auc=None
        if allowed.all()and pos and neg:
            order=np.argsort(-s,kind='stable')
            last=np.flatnonzero(np.r_[s[order[1:]]!=s[order[:-1]],True])
            p=np.cumsum(y[order],dtype='i8')[last]
            f=last+1-p
            ap=float((np.diff(np.r_[0,p])*(p/(last+1))).sum()/pos)
            auc=float((np.diff(np.r_[0,f])*((p+np.r_[0,p[:-1]])*.5)).sum()/(pos*neg))
            ensure(0<=ap<=1.0000001 and 0<=auc<=1.,'Bad ranking')
        result.update(ap=ap,auc=auc)
    return result

def score_group(a,m,folder,names):
    import rc14,orient14
    logs={}
    uids={r['uid']for k in names for r in m['groups'][k]['rows']}
    for method in ARMS:
        logs[method]=verify(folder/method,uids)
    decisions={};packed={};labels=[];inside=[];group=[];clocks={}
    worst=0.
    for chart in names:
        r=m['groups'][chart];items=r['rows']
        raw=ref.asset(m,chart,a.root,'origin_label.png',a.fetch)
        with Image.open(raw)as im:lab=np.asarray(im)
        ensure(lab.ndim==2 and np.isin(lab,[0,1,2,255]).all(),'Unexpected supervision levels')
        valid=[];masks=[];y=[];ii=[];which=[]
        for j,item in enumerate(items):
            p=item['uid']
            with np.load(a.out/'inputs'/chart/(p+'.npz'),allow_pickle=False)as z:
                v=z['valid']
                ensure(hashlib_sha(z['ct'])==item['digest']and np.array_equal(z['ct'][2:19].any(0),v),'Changed CT')
            t,l=item['yx'];b=lab[t:t+384,l:l+384]
            mask=v&(b<2)
            # Do not rely on any omitted pixel just across a window boundary.
            w=np.s_[max(t-3,0):t+387,max(l-3,0):l+387]
            block=lab[w]
            d0=nd.maximum_filter((block==0).astype('u1'),7,mode='constant')
            d1=nd.maximum_filter((block==1).astype('u1'),7,mode='constant')
            dy,dx=min(t,3),min(l,3)
            border=(d0&d1)[dy:dy+384,dx:dx+384]
            y.append(b[mask]==1);ii.append(border[mask]==0)
            which.append(np.full(mask.sum(),len(group),'i4'))
            group.append(p);valid.append(v);masks.append(mask)
        y=np.concatenate(y);labels.append(y);inside.append(np.concatenate(ii))
        which=np.concatenate(which)
        z=decisions[chart]=dict(positive=int(y.sum()),negative=len(y)-int(y.sum()),methods={})
        if len(labels)==1:indices=[which]
        else:indices.append(which)
        def record(key,s,clock):
            packed.setdefault(key,[]).append(s)
            clocks.setdefault(key,[]).append(clock)
        def full(key):
            log=logs[key]['charts'][chart]
            rec={v['id']:v for v in log['views']}
            allmaps=[];scores=[];times=[]
            for u,v,b in zip(items,valid,masks):
                doc=rec[u['uid']]
                p=folder/key/(doc['id']+'.npy')
                s=np.load(p,allow_pickle=False)
                ensure(s.shape==(2,384,384)and s.dtype==np.float32 and np.isfinite(s).all()and not s[:,~v].any(),'Support')
                allmaps.append(s[:,v]);scores.append(s[:,b]);times.append(np.full(int(b.sum()),doc['completed'],'f8'))
            return np.hstack(allmaps),np.hstack(scores),np.concatenate(times),log
        for key,method in [('four','pilot'),('transfer','transferpilot'),('final',None)]:
            raw,s,t,info=full(key)
            record(key,s.max(0),t)
            picks,sep=separate(raw)
            backwards,_=separate(raw[::-1])
            tie=sep[0]==sep[1]and sep[0]is not None
            ensure(tie or set(picks)==set(1-i for i in backwards),'Separation asymmetry')
            t_done=np.full(len(t),info['seconds'],'f8')
            record(key+'_sep',s[picks].max(0),t_done)
            direction=[]
            for i in [0,1]:
                record(key+'_'+str(i),s[i],t)
                direction.append(counts(y,s[i],which,np.ones(len(y),bool),False)['tp'])
            good=bool(y.any()and (~y).any())
            oracle=int(np.argmax(direction))
            record(key+'_oracle',s[oracle],t_done)
            table=z['methods'][key]=dict(tp=direction,sep=sep,separation=picks,sep_tie=tie,
               better=oracle if good and direction[0]!=direction[1]else None)
            if method:
                pilot,ps,pt,zp=full(method)
                chosen=zp['orders']
                table.update(orders=chosen,probes=len(zp['pilots']))
                ensure(len(chosen)>0 and list(orient14.vote(zp['covariance']))==chosen,'Changed pilot policy')
                swapped=orient14.vote([p[::-1]for p in zp['covariance']])
                ensure(set(chosen)==set(1-i for i in swapped),'Pilot orientation did not reverse')
                delta=float(np.abs(pilot[chosen]-raw[chosen]).max(initial=0))
                worst=max(worst,delta)
                table['max_diff']=delta
                ensure(not pilot[list(set([0,1])-set(chosen))].any(),'Filled an unmeasured direction')
                record(method,ps.max(0),pt)
                record(method+'_same_map',s[chosen].max(0),pt)
        ensure(z['methods']['four']['orders']==z['methods']['transfer']['orders'],'Pilot changed between final ensembles')
    y=np.concatenate(labels);interior=np.concatenate(inside);index=np.concatenate(indices)
    results={}
    for key in packed:
        s=np.concatenate(packed[key]);t=np.concatenate(clocks[key])
        good=np.ones(len(y),bool)
        full=counts(y,s,index,good,True)
        result=dict(full=full,interior=counts(y[interior],s[interior],index[interior],good[interior],False))
        for cost in (5,60):
            allowed=t<=cost
            result[str(cost)]=dict(full,complete=True)if allowed.all()else dict(counts(y,s,index,allowed,False),complete=False)
        results[key]=result
    costs={k:dict(seconds=r['seconds'],calls=sum(t['forward_examples']for t in r['charts'].values()),
             views=len(group),under5=sum(k['completed']<=5 for x in r['charts'].values()for k in x['views']),
             under60=sum(k['completed']<=60 for x in r['charts'].values()for k in x['views']))for k,r in logs.items()}
    return dict(by_chart=decisions,results=results,cost=costs,max_diff=worst)
def hashlib_sha(x):
    import hashlib
    return hashlib.sha256(x.tobytes()).hexdigest()
def grade(a):
    data,groups=panels()
    folder=a.out/'scores'
    meta=read(folder/'seal.json')
    ensure(sha(folder/'lock.json')==meta['manifest'] and read(folder/'lock.json')==identity(a.device),'Run sources changed')
    ensure(set(meta['logs'])=={g+'/'+arm for g in groups for arm in ARMS},'Bad seal')
    for k,h in meta['logs'].items():ensure(sha(folder/k/'receipt.json')==h,'Changed receipt')
    totals={}
    for group,names in groups.items():
        d=totals[group]=score_group(a,data,folder/group,names)
        print(group,[(k,d['results'][k]['full']['tp'],d['results'][k]['full']['worst'])for k in ['four','pilot','four_sep','transfer','transferpilot','final']],d['max_diff'],flush=True)
    result=dict(groups=totals,proof=sha(folder/'seal.json'))
    path=a.out/'grade.json'
    if not path.exists():save(path,result)
    ensure(read(path)==result,'Score mismatch')
