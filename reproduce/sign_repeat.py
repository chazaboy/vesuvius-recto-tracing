"""How much of a restart experiment can be measured? No ink-label input or reading claim."""
from pathlib import Path
import sys,collections,argparse,json
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import sign_access as src,sign_scores as ink,sign_trial as trial,sign_geometry as geo
from sign_access import read,sha,commit,ensure,np
def report(site,root,checks):
    uid=site['uid']
    pilot,fields=ink.arrays(root/'pilot'/uid,uid,checks['pilot'])
    active,z=ink.arrays(root/'active'/uid,uid,checks['active'])
    rec=dict(uid=uid,rep=site['representative'],roll=site['roll'],status=pilot['status'],pairs=[])
    if not fields:
        ensure(not z,'Unexpected restart')
        return rec
    inside=fields['inside']
    box,_=ink.subset(site,{})
    ensure(np.array_equal(box,fields['within'])and not (inside&~(box&fields['valid'])).any(),'Outside known box')
    pts,strict,_=ink.local.targets(fields['fields'],inside,2/3)
    ensure(pts==pilot['points'],'Different targeting')
    rec.update(inside=int(inside.sum()),strict=int(strict.any(0).sum()))
    if not pts:
        ensure(not z,'No targets')
        return rec
    take=np.zeros_like(inside)
    pos=z['at'];yy,xx=np.unravel_index(pos,inside.shape)
    prior=strict.reshape(2,-1)[:,pos]
    for j,t in enumerate(pts):
        group=t['group']
        select=(abs(yy-t['y'])<=8)&(abs(xx-t['x'])<=8)
        ensure(not take.ravel()[pos[select]].any()and inside.ravel()[pos[select]].all(),'Invalid overlap')
        take.ravel()[pos[select]]=True
        p=prior[:,select]
        controls={'kind':group,'n':int(select.sum()),'initial':int(p.any(0).sum()),'methods':{}}
        for k in trial.READS:
            events=[s['events'][j]for s in active['arms'][k]]
            state=[q['status']for q in events]
            short=k in trial.joint.SHORT
            lines=pilot['paths'][int(short)][j]
            guides=all(a is not None for a in lines)
            ensure(guides==('missing guide'not in state),'Guide drift')
            available=guides and 'missing CT'not in state
            status='no_guide'if not guides else 'missing'if not available else 'geometry'if 'bad marks'in state else 'render'if 'missing render'in state else 'done'
            ok=[];votes=[];far=[]
            for axis in range(2):
                pre=k+str(axis)+'_'
                valid=z[pre+'good'][select]
                ensure((~valid|(z[pre+'changed'][select]&z[pre+'covered'][select]&
                    (abs(z[pre+'dist'][select])<=4.0001))).all(),'Required physical registration')
                ok.append(valid)
                far.append(z[pre+'far'][select])
                votes.append(ink.local.direction(z[pre+'fields'][...,None])[:,:,0][:,select]&valid)
            both=ok[0]&ok[1]
            repeat=votes[0]&votes[1]
            kept=(repeat&p).any(0)
            good=both&p.any(0)
            recovered=repeat.any(0)&~p.any(0)
            ensure(not (kept&~good).any()and (available or not both.any()),'Bad repeat')
            controls['methods'][k]=dict(reason=status,covered=int(both.sum()),registered=int(good.sum()),
                same=int(kept.sum()),rescued=int(recovered.sum()),over8=int((far[0]|far[1]).sum()))
        eligible={k:v['reason']not in ('no_guide','missing')for k,v in controls['methods'].items()}
        ensure(eligible['Native']==eligible['Near']and eligible['Wide']==eligible['Relay']==eligible['RC14'],'Different switch points')
        controls.update(close=eligible['Near'],far=eligible['RC14'])
        rec['pairs'].append(controls)
    ensure(np.array_equal(pos,np.flatnonzero(take)),'Different support')
    return rec
def group(rows):
    result=dict(boxes=len(rows),measured=sum(t['status']=='measured'for t in rows),
        strict=sum(bool(t.get('strict'))for t in rows),targeted=sum(bool(t['pairs'])for t in rows))
    items=[t for r in rows for t in r['pairs']]
    result.update(scheduled=len(items),near=sum(t['close']for t in items),wide=sum(t['far']for t in items),
        both_available=sum(t['close']and t['far']for t in items))
    for which in ['all','mutual']:
        assay=result[which]={}
        for k in trial.READS:
            counts=collections.Counter()
            for row in rows:
                seen=set()
                for t in row['pairs']:
                    if which=='mutual'and not(t['close']and t['far']):continue
                    b=t['methods'][k]
                    counts['pairs']+=1;counts[b['reason']]+=1
                    counts['attempt']+=t['initial']
                    counts['sites']+=t['n']
                    for key in ('covered','registered','same','rescued','over8'):
                        counts[key]+=b[key]
                        if b[key]:seen.add(key+'_boxes')
                    if t['kind']=='low':
                        counts['low']+=1
                        counts['low_same']+=b['same'];counts['low_rescue']+=b['rescued']
                counts.update(seen)
            assay[k]={v:counts[v]for v in ('pairs no_guide missing geometry render done attempt sites covered registered same '
                'rescued over8 low low_same low_rescue covered_boxes registered_boxes same_boxes rescued_boxes over8_boxes').split()}
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    root=p.parse_args().root
    index=read(D/'sign_extra.json')
    ensure(index['policy']==sha(D/'CONTROL_COVERAGE.md'),'Acquisition policy')
    cfg=read(root/'active/protocol.json')
    ensure(cfg['extra']==sha(D/'sign_extra.json') and cfg['pilot']==sha(root/'pilot/sealed.json'),'Wrong sources')
    d,sites=src.plan(root)
    checks={m:geo.phase(root,m) for m in ('active','pilot')}
    ensure(all(set(v)==set(d['selected'])for v in checks.values()),'Partial records')
    rows=[report(r,root,checks)for r in sites]
    unique=[r for r in rows if r['uid']==r['rep']]
    exc=read(root/'transfer/exposure.json')
    groups=dict(inclusive=group(rows),unique=group(unique))
    for k in ('guard','number'):
        avoid=set(exc[k].values())
        groups[k]=group([r for r in unique if r['uid']not in avoid])
    for k in sorted({r['roll'][:9]for r in unique}):groups[k]=group([r for r in unique if r['roll'][:9]==k])
    dest=root/'repeat_counts'
    commit(dest/'pairs.json',rows)
    commit(dest/'summary.json',dict(groups=groups,additional=len(index['block_sha']),not_acquired=len(index['not_acquired']),
        seals={k:sha(root/k/'sealed.json')for k in checks},data=sha(dest/'pairs.json'),code=sha(Path(__file__)),
        guard=sha(root/'transfer/exposure.json'),policy=index['policy']))
    for k,t in groups.items():
        print(k,*[t[j]for j in ('boxes','strict','scheduled','wide','near','both_available')],
              [v['same_boxes'] for v in t['all'].values()],flush=True)
if __name__=='__main__':main()
