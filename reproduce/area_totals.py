"""Compare aligned native area, retaining the union, competing proposals and time-limited work."""
from pathlib import Path
import itertools,math,sys,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from covered_area import (METHODS,REVIEW,BANDS,check,digest,read,checked,lock,inputs,np,nd)

def no_hit_table(N,K):
    """Every old-only success must be replaced and every new-only success avoided."""
    f=np.zeros((7,7))
    for x,y in np.ndindex(f.shape):
        if x+y<=min(N,6)and x<=K:
            f[x,y]=math.comb(N-x-y,K-x)/math.comb(N,K)
    return f
def probability(old,new,f):
    keep=np.logical_and(old,new).any(0)
    return np.where(keep,1.,1.-f[old.sum(0),new.sum(0)])
def validate():
    rng=np.random.default_rng(1472426)
    ab=rng.random((2,6,141))<.23
    total=[]
    for select in itertools.combinations(range(10),3):
        take=np.isin(np.arange(6),select)
        total.append(np.where(take[:,None],ab[1],ab[0]).any(0))
    check(np.allclose(np.mean(total,0),probability(*ab,no_hit_table(10,3)),rtol=0,atol=1.e-12),'Selection probability')
    a=np.array([1.,2.,3.,4.,5.,6.])
    check(largest((4,5),np.array([0,1,5,13,14,18]),a)==15.,'Edge connectivity')
    print('Selection and connected components verified',flush=True)
def largest(shape,idx,area):
    if not len(area):return 0.
    grid=np.zeros(shape,bool)
    grid.flat[idx]=True
    groups,_=nd.label(grid)
    return float(np.bincount(groups.ravel()[idx],weights=area).max(initial=0.))
def times(env):
    root=env.root/'joint'
    f=root/'sealed.json'
    docs=read(f)
    cfg=checked(root/'config.json',docs['config'])
    check(cfg['clock']==60 and len(docs['timers'])==81,'Unexpected protocol')
    table={}
    for key,h in docs['timers'].items():
        k,m=key.split('/')
        folder=root/key
        for log in checked(folder/'timing.json',h):
            uid=log['id']
            item=checked(folder/(str(uid)+'.json'),log['hash'])
            check(len(item['geometry'])==6 and item['arm']==m and item['roll']==k and item['id']==uid,'Mismatched chart')
            seconds=[]
            for j,rec in enumerate(item['geometry']):
                h=rec['sha'];dst=folder/rec['file']
                check(digest(dst)==h and rec['trace']==j,'Unmatched geometry')
                src=env.root/'geometry'/k/('RC14'if m=='Near'else m)/(str(uid)+'-'+str(j)+'.npy')
                expected=np.load(src,allow_pickle=False)
                if m=='Near':expected=expected[20:-20]
                check(np.array_equal(np.load(dst,allow_pickle=False),expected,equal_nan=True),'Distinct trace on timer')
                seconds.append(rec['seconds'])
            table[uid,m]=dict(done=log['t']<=60.,n=sum(t<=60. for t in seconds),elapsed=log['t'])
    return table,digest(f)

def per_band(g,index,grid,area,codes,folder,env,roll,r,i,clock,band):
    keys=METHODS+['edit'+m for m in REVIEW]
    compare=[m for m in METHODS if m!='Native'or band=='central']
    source=(g.sum(0)>0)
    value=lambda mask:float(area[mask].sum())
    major=lambda mask:largest(grid,index[mask],area[mask])
    def get(m):return codes[keys.index(m)]&g[None]
    def summarize(item):
        seen,ok=item
        check(not (ok&~seen).any()and not (ok&~g).any(),'Inconsistent support')
        success=ok.any(0)
        certain=success&~(g&~ok).any(0)
        return dict(usable=value(seen.any(0)),aligned=value(success),largest=major(success),consensus=value(certain),
                    conflicts=value(success&(seen&~ok).any(0)),cells=int(success.sum()))
    def pair(before,after):
        a,b=before[1].any(0),after[1].any(0)
        joint=before[0]&after[0]
        common_a=(before[1]&joint).any(0)
        common_b=(after[1]&joint).any(0)
        return dict(gained=value(b&~a),lost=value(a&~b),common=value(joint.any(0)),
              common_before=value(common_a),common_after=value(common_b))
    def combined(m):
        return ('Near'if m=='RC14'else 'Native'if m=='Native'else None)if band=='central'else (m if m not in ('Plain','Axis','Mass','Native')else None)
    out=dict(available=value(source),overlap=value(g.sum(0)>1),nominal=float(g.sum(0)@area),cells=int(source.sum()),
             largest=major(source),methods={},repairs={})
    reference=get('RC14')
    for m in compare:
        before=get(m)
        rec=out['methods'][m]=dict(**summarize(before),**pair(before,reference))
        if m in REVIEW:
            selected=env.ranks[roll,m]['selected']
            use=np.isin(np.arange(6*i,6*i+6),selected)
            candidate=get('edit'+m)
            adopted=np.where(use[None,:,None],candidate,before)
            after=out['repairs'][m]=dict(**summarize(adopted),**pair(before,adopted))
            after.update(random=float(probability(before[1],candidate[1],no_hit_table(36,7))@area),
                         all_proposed=value(candidate[1].any(0)),count=int(use.sum()))
        time_key=combined(m)
        if clock is not None and time_key:
            partial=clock[r['id'],time_key]
            rec['paid']=rec['aligned']*int(partial['done'])
            rec['paid_largest']=rec['largest']*int(partial['done'])
            rec['prefix']=value(before[1,:partial['n']].any(0))
            rec['sites']=int(partial['done'])
    return out
def total(rows):
    if isinstance(rows[0],dict):
        check(all(set(q)==set(rows[0])for q in rows),'Summary schema')
        return {k:total([item[k]for item in rows])for k in rows[0]}
    return sum(rows)
def uncertainty(delta):
    check(len(delta)==9 and np.isfinite(delta).all(),'Expected nine results')
    z=np.array(delta);v=np.r_[z[:7],z[7]+z[8]]
    def bounds(arr):
        r=np.random.default_rng(20261222)
        return np.percentile(arr[r.integers(len(arr),size=(10000,len(arr)))].sum(1),[2.5,97.5]).tolist()
    return dict(delta=sum(delta),ci=bounds(z),grouped=bounds(v),wins=int((v>1.e-9).sum()),
                losses=int((v< -1.e-9).sum()),omit=[float(v.sum()-v.max()),float(v.sum()-v.min())])
def summarize(q):
    t=total(q)
    paired={}
    for m,u in t['methods'].items():
        a=paired[m]={}
        for k in ('aligned','consensus','largest','paid','prefix','paid_largest'):
            if k not in u:continue
            a[k]=uncertainty([d['methods']['RC14'][k]-d['methods'][m][k]for d in q])
        a['common']=uncertainty([d['methods'][m]['common_after']-d['methods'][m]['common_before']for d in q])
        if m in REVIEW:
            for k in ('aligned','largest','consensus'):
                a['repair_'+k]=uncertainty([d['repairs'][m][k]-d['methods'][m][k]for d in q])
            a['vs_random']=uncertainty([d['repairs'][m]['aligned']-d['repairs'][m]['random']for d in q])
    return dict(totals=t,paired=paired)
def score(env,folder,clock,stamp):
    reg=read(folder/'sealed.json')
    setup=checked(folder/'inputs.json',reg['signature'])
    check(all(setup[k]==h for k,h in env.signature.items())and len(reg['files'])==54,'Measurement setup changed')
    keys=[];charts={};cases={};skipped=0
    for roll in ['PHerc'+s for s in '0125 0175A 0800 0826 1203 1218 1545 0846A 0846B'.split()]:
        r=env.inputs[roll]
        keys.append(roll)
        entries=[]
        for i,item in enumerate(r):
            uid=str(item['id'])
            fn=folder/(uid+'.npz')
            check(digest(fn)==reg['files'][uid],'Changed quad estimates')
            with np.load(fn,allow_pickle=False)as z:
                a=z['area'];codes=z['codes'];used=z['eligible'];idx=z['positions'];shape=z['shape']
                skipped+=len(z['skipped'])
            table={}
            for band,sel in zip(BANDS,used):
                table[band]=per_band(sel,idx,shape,a,codes,folder,env,roll,item,i,clock,band)
            entries.append(table);cases[uid]=table
        charts[roll]=total(entries)
    groups={b:summarize([charts[k][b]for k in keys])for b in BANDS}
    doc=dict(rolls=keys,scans=charts,groups=groups,clock=stamp,skipped=skipped,measured=digest(folder/'sealed.json'),
             script=digest(Path(__file__)),alternate=setup['alternate'])
    lock(folder/('timed.json'if clock else'summary_by_object.json'),doc)
    lock(folder/('timed_sites.json'if clock else'sites.json'),cases)
    print(folder.name,skipped,'unusable guides')
    for band,s in groups.items():
        t=s['totals']
        fmt=lambda x:round(x,3)
        print(band,*[fmt(t[k])for k in ('available','nominal','overlap','largest')])
        for m,q in t['methods'].items():
            print(m,*[fmt(q[k])for k in ('usable','aligned','largest','consensus','gained','lost','common_before','common_after','paid')if k in q],
                *([]if m not in REVIEW else [fmt(t['repairs'][m][k])for k in ('aligned','largest','random')]))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['test','score'])
    p.add_argument('--root',type=Path)
    p.add_argument('--alternate',action='store_true')
    p.add_argument('--clock',action='store_true')
    a=p.parse_args()
    validate()
    if a.phase=='test':return
    env=inputs(a.root)
    table,h=times(env)if a.clock else(None,None)
    score(env,a.root/('area_other'if a.alternate else'area_main'),table,h)
if __name__=='__main__':main()
