"""Primary hit, competing surface and topology metrics on fixed non-guide rays."""
import numpy as np
import pair_grade as pairs
from pair_grade import check
def entry(b,n,field):
    out={}
    for k,h in field.items():
        base=b[20:-20]if k=='Native'else b
        check(h.shape==base.shape[:2],'Guide positions')
        xyz=base+h[...,None]*n
        out[k]=np.where(((xyz>=0.)&(xyz<=255.)).all(-1),h,np.nan)
    return out
def band(b,field,mode):
    if mode=='central':return b[20:-20],{k:h if k=='Native'else h[20:-20]for k,h in field.items()}
    return b,{k:h for k,h in field.items()if k!='Native'}
def assess(b,n,ab,field,mode):
    offset=12 if mode=='outer'else 0
    b,f=band(b,field,mode)
    a,c=[p[20:-20]if mode=='central'else p for p in ab]
    y={k:pairs.classify(a,c,h)for k,h in f.items()}
    rows=np.abs(np.arange(len(b))-len(b)//2)>offset
    measured=np.isfinite(a)&rows[:,None]
    dual=measured&np.isfinite(c)
    share=np.logical_and.reduce([v!=3 for k,v in y.items()if k not in ('Zero','Plane')])
    pop=dict(positions=int(rows.sum()*b.shape[1]),target=int(measured.sum()),dual=int(dual.sum()),
        shared=int((share&measured).sum()),shared_dual=int((share&dual).sum()),traces=1)
    methods={}
    for k,d in y.items():
        hit=measured&(d==0);miss=measured&(d==3);wrong=dual&(d==1)
        t=pairs.strip(b,n,f[k],measured,d,offset)
        q=methods[k]=dict(target=int(hit.sum()),other=int(wrong.sum()),missing=int(miss.sum()),
            hit2=int((measured&(abs(f[k]-a)<=2.)).sum()),tail=int((miss|(measured&(abs(f[k]-a)>8.))).sum()),
            shared_target=int((share&hit).sum()),shared_other=int((share&wrong).sum()),wrong_traces=int(wrong.any()),
            dual_target=int((dual&hit).sum()),dual_missing=int((dual&miss).sum()),**t)
        check(q['target']+q['other']+q['missing']<=pop['target'],'Double assignment')
    return dict(population=pop,methods=methods)
def bands(b,n,ab,field):
    return {m:assess(b,n,ab,field,m)for m in ('central','full','outer')}
def switch(b,n,ab,one,b2,n2,two,mode):
    """Reproject the second reconstruction onto the first set of lines of sight."""
    b,f=band(b,one,mode)
    b2,q=band(b2,two,mode)
    a,c=[p[20:-20]if mode=='central'else p for p in ab]
    rows=(np.arange(len(b))!=len(b)//2)[:,None]
    use=rows&np.isfinite(a+c)
    post={}
    for k,h in q.items():
        xyz=b2+h[...,None]*n2
        triangles=pairs.triangles(np.isfinite(h),xyz)
        post[k]=pairs.intersect(triangles,b,n)[0]
    check(set(f)==set(post),'Arm order')
    exposed={k:use&np.isfinite(f[k]+post[k])for k in f}
    common=np.logical_and.reduce([t for k,t in exposed.items()if k not in ('Plane','Zero')])
    stats={}
    for k,t in exposed.items():
        u,v=(pairs.classify(a,c,val)for val in (f[k],post[k]))
        item=stats[k]={}
        for mask,tag in [(t,'all'),(common&t,'common')]:
            m=np.bincount((u[mask]*4+v[mask]).astype(int),minlength=16)
            row=dict(covered=int(mask.sum()),both=int(m[1]),always_a=int(m[0]),always_b=int(m[5]),reversed=int(m[4]))
            row['other']=row['covered']-sum(row[name]for name in ('both','always_a','always_b','reversed'))
            check(row['other']>=0,'Double assignment')
            item[tag]=row
    return dict(total=int(use.sum()),shared=int(common.sum()),methods=stats)
def print_summary(data):
    for m,v in data.items():
        print(m,v['population'])
        for key,s in v['methods'].items():
            print(key,*[s[name]for name in ('target','hit2','other','missing','tail','strict95','shared_target','shared_other')])
