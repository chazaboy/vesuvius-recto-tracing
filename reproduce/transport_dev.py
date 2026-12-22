"""Diagnostic of changing the sampling origin, reusing the same registered target."""
from pathlib import Path
from collections import defaultdict
import sys,argparse
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import recto_dev as ref,transport14 as tr,recto_action as act
from recto_dev import check,save,sha,np,torch
def run(a,local=None):
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    tests=tr.tests()
    print('synthetic',tests,flush=True)
    if a.test:return
    net=act.load(a.device)
    items=defaultdict(list)
    for r,ct,_,lines in ref.charts(a,local,False):
        site=defaultdict(list)
        for j,rail,b,n,lbl in lines:
            base,axis,heights=tr.trial(ct,rail,net)
            check(np.array_equal(base,b)and np.array_equal(axis,n),'Registration changed')
            for label,h in heights.items():
                pos=base+h[...,None]*axis
                v=((pos>=0)&(pos<=255)).all(-1)
                site[label].append(ref.summary(b,n,np.where(v,h,np.nan),lbl))
        for label,records in site.items():
            items[label].append(dict(key=r['key'],roll=r['roll'],stats=ref.pa.add(records)))
        print(r['key'],flush=True)
    ranking=ref.pack(items)
    ref.show(ranking)
    baseline=ranking['primary']
    use=[]
    for label,q in ranking.items():
        t=q['stats']['full'];z=baseline['stats']['full']
        if 10*t['tail']>9*z['tail']or t['hit']<=z['hit']:continue
        if all(100*(v['full']['hit']-baseline['by'][k]['full']['hit'])>=-v['full']['num'] for k,v in q['by'].items()):
            use.append(label)
    chosen=max(use,key=lambda s:ranking[s]['rank'])if use else None
    print('eligible',use,chosen,flush=True)
    l=[Path(__file__),Path(tr.__file__),Path(act.__file__),act.MODEL]
    save(a.report,dict(controls=tests,tables=items,ranking=ranking,selected=chosen,code={p.name:sha(p)for p in l}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','out','report'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--test',action='store_true')
    run(p.parse_args())
