"""Stress test after inference. Reverse actual CT planes and tile order on the entire new panel.

Compare to immutable predictions without opening any labels. Also check whether
leaving a tile out would have changed the dispersion vote. Never replace a result.
"""
from pathlib import Path
import argparse,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from reader_check import access,read,sha,torch,np,ensure,prepared,validate,identity,ink14
from atlas_access import save
import automatic14 as auto

def decision(s):
    return {str(1-int(i)):{'enabled':d['enabled'],'offsets':[-u for u in d['offsets']]}
                for i,d in s['depth'].items()}

def vote(x,selected):
    full=np.concatenate([t['four'][:,t['valid']]for t in x],axis=1)
    chosen=auto.decide(full)['orders']
    if chosen!=selected:return False,None
    pairs={}
    for i in chosen:
        sub=np.concatenate([t['shifted'][:,:,i][:,:,t['valid']]for t in x],axis=-1)
        picks,diag=auto.offsets(sub)
        pairs[str(i)]=dict(offsets=[auto.DEPTH[j]for j in picks],enabled=bool(diag and diag['enabled']))
    return True,pairs

def trial(a,name,c,g,nets,log):
    rows={r['uid']:r for r in g['rows']}
    target=a.out/name/'automatic'
    records={};changes={}
    def load(k):
        _,x,v=prepared(a,c,rows[k])
        return np.ascontiguousarray(x[::-1]),v
    def store(k,item):records[k]=item
    def write(k,s,v,flags,available):
        baseline=np.load(target/(k+'.npy'),allow_pickle=False)
        diff=np.abs(s[::-1]-baseline)[:,v]
        state=np.abs(s.max(0)[v]-baseline.max(0)[v])
        changes[k]=dict(pixels=int(v.sum()),maximum=float(diff.max(initial=0.)),
            priority_max=float(state.max(initial=0.)),absolute=float(state.sum(dtype='f8')),
            threshold=int(((baseline.max(0)[v]>=.5)!=(s.max(0)[v]>=.5)).sum()))
        return {}
    result=auto.chart(list(reversed(rows)),load,nets,write,store=store)
    eq=set(result['orders'])=={1-q for q in log['orders']}
    rec={k:{n:u[n]for n in ('enabled','offsets')}for k,u in result['decision']['depth'].items()}
    exact=decision(log['decision'])==rec
    active=[k for k,w in records.items()if w['valid'].any()]
    omission={}
    if len(active)>1:
        for k in active:
            same,pair=vote([records[q]for q in active if q!=k],result['orders'])
            omission[k]=dict(order=same,depth=(rec==pair)if same else None)
    return dict(group=name,order=eq,choices=exact,changes=changes,leave_one_out=omission,
                replay=result['decision'],examples=result['forward_examples'])

@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    cfg=read(a.out/'config.json');seal=read(a.out/'sealed.json')
    ensure(cfg==identity(a)and seal['config']==sha(a.out/'config.json'),'Study has changed')
    m,groups=access.catalog()
    paths=ink14.checkpoints(a.weights,ink14.NAMES)
    nets=ink14.engines(paths,a.device,False)
    folder=a.out/'flip'
    config=dict(program=sha(Path(__file__)),reference=sha(a.out/'sealed.json'),models={k:sha(p)for k,p in paths.items()})
    save(folder/'config.json',config)
    report={}
    for name,charts in groups.items():
        file=a.out/name/'automatic/receipt.json'
        ensure(sha(file)==seal['timing'][name+'/automatic'],'Prediction changed')
        data=validate(a,name,charts,m,'automatic')
        for c in charts:
            if (a.out/'pause').exists():return
            p=folder/(c+'.json')
            if not p.exists():save(p,trial(a,name,c,m['groups'][c],nets,data['charts'][c]))
            rec=report[c]=read(p)
            print(c,rec['order'],rec['choices'],sum(q['threshold']for q in rec['changes'].values()),
                max(q['priority_max']for q in rec['changes'].values()),flush=True)
    save(folder/'summary.json',dict(config=config,results=report))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    main(p.parse_args())
