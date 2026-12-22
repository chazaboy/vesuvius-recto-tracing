"""Select second-panel long rechecks from sealed per-site outputs and declared competitors."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import replica_access as src,remote_plan as p
from remote_plan import read,sha,check,np
def read_clock(root,group,sites):
    base=root/group
    seal=read(base/'sealed.json')
    check(sha(base/'config.json')==seal['config'],'Clock inputs changed')
    summary=read(base/'summary.json')
    check(sha(base/'sealed.json')==summary['seal'],'Ungraded clock')
    arms=read(base/'config.json')['arms']if group=='joint'else ['rc14']
    logs=seal['timers'if group=='joint'else'trials']
    cohort={}
    for k,rows in sites.items():
        out=cohort[k]=[]
        for arm in arms:
            f=base/k/arm
            check(sha(f/'timing.json')==logs[k+'/'+arm],'Schedule changed')
            for row,meta in zip(rows,read(f/'timing.json'),strict=True):
                uid=row['id']
                path=f/(str(uid)+'.json')
                check(uid==meta['id']and sha(path)==meta['hash'],'Measurement changed')
                case=read(path)
                check(case['roll']==k and case['arm']==arm and sha(path.with_suffix('.npz'))==case['sha'],'Altered measurements')
                for j,c in enumerate(case['points']):
                    out.append(dict(uid=uid,idx=j,name=f'{uid:03}-{j}-{group}-{arm}',roll=k,arm=arm,clock=group,
                        yx=[c['y'],c['x']],order=c['order'],xyz=c['xyz'],group=c['group'],stable=c['same'],
                        area=c['largest'],ontime=meta['t']<=60,record=meta['hash']))
    return cohort,arms,sha(base/'sealed.json')
def select(root):
    sites=src.index()['sites']
    main,arms,seal=read_clock(root,'joint',sites)
    old,_,earlier=read_clock(root,'short',sites)
    queue=[];missing=[]
    def rank(t):
        return -t['area'],t['uid'],t['idx'],arms.index(t['arm'])if t['arm']in arms else len(arms)
    def best(pool):return min((t for t in pool if t['group']!='low'and t['area']>0),key=rank,default=None)
    def distinct(a,b):return np.linalg.norm(np.asarray(a['xyz'])-b['xyz'])>52
    for k in sites:
        high=best([t for t in main[k]if t['arm']=='RC14'])
        low=next((t for t in main[k]if t['arm']=='RC14'and t['group']=='low'),None)
        other=best([t for t in main[k]if t['arm']!='RC14'])
        short=best(old[k])
        picks=[]
        if high:picks.append(dict(high,role='primary'))
        else:missing.append(k)
        if other and (not high or (other['area']>high['area']and distinct(other,high))):picks.append(dict(other,role='other'))
        if short and short['area']>=64 and all(short['area']>j['area']and distinct(short,j)for j in picks):
            picks.append(dict(short,role='short'))
        if low:picks.append(dict(low,role='low'))
        queue.extend(picks)
    return dict(todo=queue,missing=missing,seal=seal,earlier=earlier)
def wider(results):
    valid=[r for r in results if r['tag']['role']!='low']
    def key(r):
        y=r['complete'];t=r['tag']
        return (-y['allchecks'],-y['most'],-y['clean_v3'],-t['area'],t['uid'],t['idx'],t['arm'])
    names=set()
    for sub in (True,False):
        cohort=[r for r in valid if r['tag']['roll'].startswith('PHerc0846')==sub]
        seen=set()
        for r in sorted(cohort,key=key):
            k=r['tag']['roll']
            if k in seen or not r['complete']['allchecks']:continue
            names.add(r['tag']['name']);seen.add(k)
            if len(seen)==2:break
        # One falsification view if not a single location in the group survives.
        if not seen and cohort:names.add(min(cohort,key=key)['tag']['name'])
    return names
def plan(root,wide=False):
    opts=select(root)
    rows={r['id']:r for seq in src.index()['sites'].values()for r in seq}
    if wide:
        f=root/'focus'/'evidence'/'summary.json'
        s=read(f)
        check(s['plan']['seal']==sha(root/'focus'/'seal.json'),'Unpaired prior checks')
        chosen=wider(s['rows'])
        opts.update(evidence=sha(f),todo=[t for t in opts['todo']if t['name']in chosen])
    for t in opts['todo']:
        row=rows[t['uid']]
        reg=t['region']=p.nearby(root,row,t,wide)
        check(len(reg['blocks'])<=(1100 if wide else 300),'Large unplanned region')
    return opts,rows
