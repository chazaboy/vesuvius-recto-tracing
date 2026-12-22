"""Compare moving columns with the existing arc front on the 20 development charts only."""
from pathlib import Path
import argparse,sys,time
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import recto_data as room
from recto_data import check,sha,read,save,np,pair_grade as pa
import torch,recto_action as rc,bent14 as bent,curved14,march14,relax,geometry14
def simple(device):
    ct=np.random.default_rng(707).integers(2,239,size=(168,170,163),dtype='u1')
    line=np.stack((np.arange(25)*2.+48,np.full(25,80.),np.full(25,85.)),1)
    y=np.tile([0.,1.,0.],(25,1));z=np.tile([0.,0.,1.],(25,1))
    b=line[None]+np.arange(-64.,65.,2.)[:,None,None]*y
    m=rc.load(device)
    net=bent.model
    q=torch.as_tensor(ct,device=device)[None]
    plane,n,marks=net.assemble(b,z[0],line[::8],device)
    x,valid=bent.scan(ct,line,y,z,torch.device(device))
    a,b0=net.features(q,plane,n,marks)
    a1,b1=bent.arrays(x[None],valid[None],marks)
    error=float(abs(a-a1).max())
    score=bent.estimate(x[None],valid[None],m)
    ref=net.posterior(q,plane,n,marks,m)
    delta=float(abs(score-ref).max())
    print(device,'Full corner samples',bool(valid.all()),'max feature and posterior delta',error,delta,flush=True)
    check(valid.all()and torch.equal(b0,b1)and error<.003 and delta<.001,'Raw context drift')
    mask=np.ones((2,2,2),bool);mask[1]=False
    x,valid=bent.scan(ct,line,y,z,torch.device(device),mask)
    check(bool(valid[:,:,0].all())and not bool(valid[:,:,114:].any()),'Depth block edge')
    q=curved14.run(ct,line[::8],bent.LocalModel(m),width=32,half=False)
    check(np.array_equal(q[0][16,::8],line[::8]),'Moved clicks')
    print('PASS straight, absent support, exact clicks',flush=True)
def measured(line,ct,face,fields):
    b,n=rc.fixed14.plane(ct,line)
    d=(b[-1,0]-b[0,0])/128.
    tangent=line[-1]-line[0];tangent/=np.linalg.norm(tangent)
    fixed=(line[0]+line[-1])*.5
    base=fixed+np.arange(-16.,17.,2.)[:,None]*tangent
    rays=base[None]+np.arange(-80.,81.,2.)[:,None,None]*d
    y,_,_=pa.intersect(face,rays,n)
    def hit(g):
        f=pa.triangles(np.isfinite(g).all(-1),g)
        h,_,_=pa.intersect(f,rays,n)
        return h
    got={k:hit(v)for k,v in fields.items()}
    shared=np.logical_and.reduce([np.isfinite(h)for h in got.values()])
    out={}
    for mode,skip in [('all',0),('beyond24',12),('beyond48',24)]:
        extent=abs(np.arange(81)-40)[:,None]>skip
        take=np.isfinite(y)&extent
        common=take&shared
        t=out[mode]=dict(rays=int(take.sum()),shared=int(common.sum()),lines=1)
        for name,h in got.items():
            distance=abs(y-h)
            match=take&(distance<=4.)
            supported=take&np.isfinite(h)
            t[name]=dict(target=int(match.sum()),hit2=int((take&(distance<=2)).sum()),
                tail=int((take&~(distance<=8.)).sum()),missing=int((take&~supported).sum()),
                both=int((common&match).sum()),both8=int((common&(distance>8.)).sum()),
                holes=int((pa.squares(take)&~pa.squares(supported)).sum()))
    return out
def examine(ct,face,line,maps):
    fields={};details={}
    for k,(run,net)in maps.items():
        tick=time.monotonic()
        try:q,risk,ok,num=run(ct,line,net,width=96,half=False,support=None)
        except ValueError as e:
            if str(e)!='No initial strip':raise
            q=np.full((97,25,3),np.nan)
            risk=np.zeros((97,25),bool);num=0
        if np.isfinite(q).any():check(np.array_equal(line,q[48,::8]),'Changed marks')
        valid,bad,warn=relax.quality(q)
        fields[k]=q
        details[k]=dict(calls=num,seconds=time.monotonic()-tick,visible=int(valid.sum()),bad=int(bad.sum()),
            warnings=int(risk.sum()),any=int(np.isfinite(q).any()))
    result=measured(line,ct,face,fields)
    result['geometry']=details
    return result
def summary(cases):
    groups={}
    for k in sorted({q['roll']for q in cases}):
        groups[k]=pa.add([t for q in cases if q['roll']==k for t in q['lines']])
    s=pa.add(list(groups.values()))
    changes=[];gains=[]
    for k,stats in groups.items():
        q=[]
        for band in ['all','beyond24','beyond48']:
            r=stats[band];n=r['rays']
            merit=lambda a:(a['target']-1.5*a['tail'])/max(n,1)
            q.append(merit(r['bent'])-merit(r['arc']))
            if band=='all':gains.append((r['bent']['target']-r['arc']['target'])/max(n,1))
        changes.append(float(np.mean(q)))
        print(k,[round(v,5)for v in q],round(gains[-1],4))
    print(s,flush=True)
    better=bool(np.mean(changes)>0 and min(gains)>=-.01 and
        s['beyond48']['bent']['target']>s['beyond48']['arc']['target']and s['all']['bent']['tail']<=s['all']['arc']['tail'])
    print('Continue',better,flush=True)
    return dict(by=groups,pooled=s,score=changes,gains=gains,advance=better)
@torch.inference_mode()
def study(a,local=None):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    if a.phase=='test':return simple(a.device)
    maps=dict(arc=(march14.run,geometry14.geometry_model(a.device)),bent=(curved14.run,bent.LocalModel(rc.load(a.device))))
    cfg=dict(device=a.device,code={p.name:sha(p)for p in ([Path(__file__),rc.MODEL]+
             [Path(q.__file__)for q in (room,pa,rc,rc.net,bent,curved14,march14,march14.core)])})
    save(a.out/'condition.json',cfg)
    cases=[]
    for r in room.manifest():
        if r['group']!='development':continue
        if (a.out/'pause').exists():return
        dst=a.out/(r['key']+'.json')
        if not dst.exists():
            ct,g,v=room.load(a.root,r,False,local)
            face=pa.triangles(v,g)
            cases0=[]
            for i,line in room.starts(r,g,v):
                cases0.append(examine(ct,face,line,maps))
            save(dst,dict(key=r['key'],roll=r['roll'],lines=cases0))
        cases.append(read(dst))
        print(len(cases),r['key'],len(cases[-1]['lines']),flush=True)
    check(len(cases)==20,'Development panel')
    save(a.out/'report.json',dict(summary(cases),condition=sha(a.out/'condition.json')))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('test','dev'))
    p.add_argument('--root',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    study(p.parse_args())
if __name__=='__main__':main()
