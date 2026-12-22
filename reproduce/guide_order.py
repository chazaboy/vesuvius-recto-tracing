"""Measure credited area using a single eligible source per cell under every priority order."""
from pathlib import Path
from collections import defaultdict
import itertools,sys,argparse
import numpy as np
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
from covered_area import METHODS,inputs,BANDS,check,read,lock,digest
from area_totals import times,uncertainty

orders=np.array(list(itertools.permutations(range(6))),dtype='i2')
masks=np.arange(64,dtype='i2')
table=np.eye(6,dtype='f8')[np.take_along_axis(np.broadcast_to(orders[:,None,:],(720,64,6)),
      ((masks[None,:,None]>>orders[:,None,:])&1).argmax(-1)[...,None],-1)[...,0]]
table[:,0]=0
check(table.shape==(720,64,6) and (table.sum(2)[:,1:]==1).all(),'Invalid lookup')
def areas(key,area,per,hit):
    mat=np.stack([np.bincount(key,weights=area*line,minlength=64)for line in hit],-1)
    out=table.reshape((720,-1))@mat.ravel()
    check(np.allclose(out.mean(),np.sum(area*hit.sum(0)/np.maximum(1,per)),rtol=0.,atol=1.e-8),'Unbiased order mean')
    fixed=table[0,key].astype(bool).T
    check(np.isclose(out[0],area[(fixed&hit).any(0)].sum(),rtol=0.,atol=1.e-8),'Fixed rule')
    return out
def describe(x):
    return dict(first=float(x[0]),worst=float(min(x)),mean=float(x.mean()),best=float(max(x)))
def analyze(root,d,ctrl,band):
    summary=read(d/'timed.json')
    source=read(d/'sealed.json')
    check(summary['measured']==digest(d/'sealed.json') and summary['clock']==digest(root/'joint/sealed.json'),'Wrong data')
    readsites=read(d/'timed_sites.json')
    keys=summary['rolls']
    methods=['Native','RC14']if band=='central'else METHODS[:6]+['RC14']
    readings={m:[]for m in methods};shared={m:[]for m in methods}
    for roll in keys:
        for r in ctrl.inputs[roll]:
            k=str(r['id']);p=d/(k+'.npz')
            check(digest(p)==source['files'][k],'Modified area data')
            with np.load(p,allow_pickle=False)as f:
                area=f['area'];code=f['codes'];g=f['eligible'][BANDS.index(band)]
            per=g.sum(0)
            key=(g.T@(1<<np.arange(6))).astype('i4')
            t=readsites[k][band]
            check(abs(t['available']-area[per>0].sum())<1.e-7,'Different cells')
            values={}
            for m in methods:
                a,b=code[METHODS.index(m)]&g[None]
                values[m]=(a,b)
                q=areas(key,area,per,b)
                src=t['methods'][m]
                check(src['consensus']<=min(q)+1.e-7 and max(q)<=src['aligned']+1.e-7,'Out of bounds')
                check(np.isclose(src['aligned'],area[b.any(0)].sum(),rtol=0.,atol=1.e-7),'Unexpected upper bound')
                j='Near'if m=='RC14'and band=='central'else m
                paid=int(ctrl.clock[r['id'],j]['done'])
                check(paid==src['sites'],'Different clock')
                readings[m].append((roll,paid,q,src['aligned'],src['consensus']))
            for m in methods:
                a,b=values[m];c,e=values['RC14']
                visible=a&c
                shared[m].append(np.stack([areas(key,area,per,visible&h)for h in (g,b,e)]))
    check(len(readings['RC14'])==54,'Loss of sites')
    def compare(m):
        ref=readings['RC14'];base=readings[m]
        out={}
        for scope in ['full','timed','both']:
            diffs=[];original=[];trial=[];pairs=[];by=defaultdict(float);ceiling=floor=0.;nb=nt=0
            for j,(a,b)in enumerate(zip(base,ref,strict=True)):
                roll=a[0];check(roll==b[0],'Mispaired')
                ia,ib=(1,1)if scope=='full'else (a[1],b[1])if scope=='timed'else (a[1]*b[1],)*2
                nb+=ia;nt+=ib
                ceiling+=ia*a[3];floor+=ib*b[4]
                original.append(a[2]*ia);trial.append(b[2]*ib)
                diff=trial[-1]-original[-1];by[roll]+=float(diff[0]);diffs.append(diff)
                pairs.append(shared[m][j]*ia*ib)
            delta=np.sum(diffs,0)
            z,x,y=np.sum(pairs,0)
            check((np.maximum(x,y)<=z+1.e-7).all(),'Different paired area')
            details=uncertainty([by[roll] for roll in keys])
            check(abs(details['delta']-delta[0])<1.e-7,'Scan accounting')
            out[scope]=dict(base=describe(np.sum(original,0)),recto=describe(np.sum(trial,0)),
               delta=describe(delta),site_min=float(sum(np.min(v)for v in diffs)),wins=int((delta>1.e-8).sum()),
               on_both=dict(shared=describe(z),base=describe(x),recto=describe(y),delta=describe(y-x)),
               first_by_scan=dict(by),interval=details,sites=[nb,nt],upper=ceiling,lower=floor)
        return out
    views={m:compare(m)for m in methods}
    print(d.name,band,[(m,round(v['full']['base']['first'],3),round(v['full']['site_min'],3),round(v['timed']['base']['first'],3))for m,v in views.items()],flush=True)
    return views
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    r=p.parse_args().root
    ctrl=inputs(r);ctrl.clock,s=times(ctrl)
    out={}
    for label in ('main','other'):
        d=r/('area_'+label)
        out[label]=dict(areas=digest(d/'timed.json'),bands={b:analyze(r,d,ctrl,b)for b in ('full','central')})
    lock(r/'guide_order.json',dict(orders=len(table),studies=out,clock=s,code=digest(Path(__file__))))
if __name__=='__main__':main()
