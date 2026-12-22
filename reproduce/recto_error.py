"""Describe failures of the fixed portable decision using only the development set."""
from pathlib import Path
import sys,argparse
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import recto_dev as dev,recto_action as tool
from recto_dev import np,read,save,sha,check,torch
def run(a,local=None):
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    net=tool.load(a.device)
    out=[]
    for r,ct,_,lines in dev.charts(a,local,False):
        n=0;rows=[]
        for j,rail,b,normal,target in lines:
            base,axis,h,p=tool.decode(ct,rail,net)
            check(np.array_equal(base,b)and np.array_equal(normal,axis),'Registration changed')
            q=tool.mass(p,h)
            measured=np.isfinite(target)&(np.arange(65)[:,None]!=32)
            loss=np.abs(h-target)
            large=measured&(~np.isfinite(h)|(loss>8))
            unknown=~np.isfinite(target)
            d=np.arange(-64.,65.,2.)
            f=h[...,None]
            spread=np.sqrt((p*(d-f)**2).sum(-1))
            bound=np.any(~np.isfinite(target),axis=0)
            from scipy.ndimage import maximum_filter
            near=maximum_filter(unknown.astype('u1'),5)>0
            outer=np.abs(np.arange(65)[:,None]-32)>12
            def desc(mask):
                return dict(n=int(mask.sum()),hits=int((mask&(loss<=4)).sum()),tail=int((mask&large).sum()),
                    low=int((mask&(q<.5)).sum()),high=int((mask&(q>=.8)).sum()),near=int((mask&near).sum()),
                    spread=float(np.nan_to_num(spread[mask]).sum()),off=int((mask&(abs(target)>24)).sum()),
                    very_far=int((mask&(abs(target)>48)).sum()),outer=int((mask&outer).sum()))
            ordered=np.argsort(-np.where(measured,1.-q,-1.).ravel(),kind='stable')
            top=np.zeros_like(measured);top.ravel()[ordered[:int(np.round(measured.sum()*.1))]]=True
            rows.append(dict(j=int(j),all=desc(measured),large=desc(large),review=desc(top)))
            n+=int(large.sum())
        out.append(dict(key=r['key'],roll=r['roll'],rows=rows))
        print(r['key'],n,flush=True)
    stats={k:dev.pa.add([v[k]for r in out for v in r['rows']])for k in ('all','large','review')}
    print(stats,flush=True)
    save(a.report,dict(records=out,stats=stats,device=a.device,model=sha(tool.MODEL),script=sha(Path(__file__))))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','root','report'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    run(p.parse_args())
