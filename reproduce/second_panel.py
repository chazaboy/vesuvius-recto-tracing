"""Entry point for replication including the corrected name of the 60-second strip count.

The original scripts are part of the two prediction receipts. This adapter
checks the original, then fixes exactly one output key during scoring.
"""
from pathlib import Path
import inspect,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import replicate,replica_grade as orig,pair_grade as ref
from replicate import np,read,sha,require,lock

def counts(b,n,ab,field,times,offset):
    a,z=ab
    y={k:ref.classify(a,z,h)for k,h in field.items()}
    keep=(np.abs(np.arange(len(b))-len(b)//2)[:,None]>offset)&np.isfinite(a)
    dual=keep&np.isfinite(z)
    common=np.logical_and.reduce([d!=3 for d in y.values()])
    pop=dict(possible=b.shape[1]*(len(b)-1-2*offset),target=int(keep.sum()),dual=int(dual.sum()),
        shared=int((keep&common).sum()),shared_dual=int((dual&common).sum()))
    post=y['RC14']
    methods={}
    for key,d in y.items():
        same=(d!=3)&(post!=3)
        both=dual&same
        timed=int(times[key]<=60.)
        code=ref.strip(b,n,field[key],keep,d,offset)
        q=dict(target=int((keep&(d==0)).sum()),other=int((dual&(d==1)).sum()),
           dual_target=int((dual&(d==0)).sum()),missing=int((keep&(d==3)).sum()),
           dual_missing=int((dual&(d==3)).sum()),wrong_traces=int(np.any(dual&(d==1))),
           hit2=int((keep&(abs(a-field[key])<=2.)).sum()),
           above8=int((keep&((d==3)|(abs(a-field[key])>8.))).sum()),
           shared_target=int((keep&common&(d==0)).sum()),shared_other=int((dual&common&(d==1)).sum()),
           traces=1,ontime=timed,attempted60=timed*pop['target'],dual60=timed*pop['dual'],**code)
        for label in ('target','other','dual_target','wrong_traces','missing','strict95','intact'):q['strict95_60'if label=='strict95'else label+'60']=timed*q[label]
        q.update(common=int((keep&same).sum()),paired=int(both.sum()),
            hits=int((keep&same&(d==0)).sum()),paired_hits=int((both&(d==0)).sum()),
            wrong=int((both&(d==1)).sum()),new_hits=int((keep&same&(post==0)).sum()),
            new_wrong=int((both&(post==1)).sum()),new_paired_hits=int((both&(post==0)).sum()))
        codes=np.bincount(4*d[dual]+post[dual],minlength=16)
        for j,value in enumerate(codes):q['move'+str(j//4)+str(j%4)]=int(value)
        methods[key]=q
    for key,q in methods.items():
        for stat in ('strict95','strict95_60','wrong_traces','wrong_traces60'):
            x,y0=q[stat],methods['RC14'][stat]
            q[stat+'_gain']=int(y0 and not x);q[stat+'_loss']=int(x and not y0)
    return dict(population=pop,results=methods)

def main():
    key='58b5baf8518a3ff0963baa062c43e9884cef0aacdda68c84e9a7c6f8be2c0c67'
    require(sha(Path(orig.__file__))==key,'Original scoring source changed')
    old="q[label+'60']"
    new="q['strict95_60'if label=='strict95'else label+'60']"
    before=inspect.getsource(orig.counts)
    require(before.count(old)==1 and inspect.getsource(counts).strip()==before.replace(old,new).strip(),
            'Change beyond the corrected 60 s field name')
    if 'grade'in sys.argv:
        orig.counts=counts
    replicate.main()
    if 'grade'in sys.argv:
        import argparse
        p=argparse.ArgumentParser(add_help=False)
        p.add_argument('--root',type=Path,required=True)
        a,rest=p.parse_known_args()
        loc=a.root/'replication'
        lock(loc/'grading.json',dict(original=key,code=sha(Path(__file__)),scores=sha(loc/'scores.json'),
               changed='strict9560 -> strict95_60'))
if __name__=='__main__':main()
