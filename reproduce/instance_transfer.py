"""Apply the unchanged four-point recto model to hidden volumetric instance labels."""
from pathlib import Path
import sys,argparse,time,copy
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import wide_replay as w
from wide_replay import torch,np,read,lock,sha,require,fixed14,coverage,codes,reader
import recto_action as rc
from pair_grade import add
NEW=['Native','Recto']
def control(a,names):
    old=read(a.original/'sealed.json')
    settings=read(a.original/'config.json')
    tmp=copy.copy(a);tmp.out=a.original
    require(sha(tmp.out/'config.json')==old['config']and settings==w.config(tmp,names),'Original configuration')
    return dict(marks=settings['inputs'],previous=sha(tmp.out/'sealed.json'),device=a.device,
          files={f.name:sha(f)for f in [Path(__file__),Path(rc.__file__),Path(rc.net.__file__),rc.MODEL]},
          methods=NEW)
def one(a,k,m,model):
    dst=a.out/'curves'/k/m
    if not dst.exists():
        dir=dst.with_name('.'+m+'-'+str(time.time_ns()))
        dir.mkdir(parents=True)
        if a.device=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        ct=reader(a,k,'volume');marks=np.load(a.original/'marks'/(k+'.npy'),allow_pickle=False)
        rows=[]
        for i,line in enumerate(marks):
            if m=='Native':
                _,_,slab,tracks=model.inputs(ct,line,24)
                h=model.existing(slab,tracks)[0]
            else:h=rc.decode(ct,line,model)[2]
            if a.device=='cuda':torch.cuda.synchronize()
            path=dir/(str(i)+'.npy')
            with path.open('xb')as f:np.save(f,h)
            require(np.array_equal(np.load(path,allow_pickle=False),h,equal_nan=True),'Depth readback')
            rows.append(dict(hash=sha(path),elapsed=time.perf_counter()-start))
        lock(dir/'times.json',rows)
        dir.rename(dst)
    doc=read(dst/'times.json')
    print(k,m,len(doc),round(doc[-1]['elapsed'],2),flush=True)
    return sha(dst/'times.json')
@torch.inference_mode()
def run(a,names):
    cfg=control(a,names)
    lock(a.out/'protocol.json',cfg)
    old,parity=w.install(a)
    models=dict(Native=old[0],Recto=rc.load(a.device))
    original=w.META['groups']['original31'][0]
    rail=w.inputs(a,original)[0][1]
    rc.decode(reader(a,original,'volume'),rail,models['Recto'])
    sigs={}
    for i,k in enumerate(names):
        for m in NEW[::1 if i%2==0 else -1]:
            if (a.out/'pause').exists():return
            sigs[k+'/'+m]=one(a,k,m,models[m])
    require(control(a,names)==cfg,'Changed during predictions')
    lock(a.out/'sealed.json',dict(protocol=sha(a.out/'protocol.json'),files=sigs,parity=parity))
def summarize(selected,masks,speed):
    rows={}
    for m,valid in masks.items():
        dest=rows[m]={}
        for key,vals in selected.items():
            z=vals[valid]
            v=coverage(z)
            v.update(traces=1,on_time=int(speed[key]<=60.),eligible60=int(speed[key]<=60.)*len(z),
              target60=v['target']*int(speed[key]<=60.),wrong60=v['wrong']*int(speed[key]<=60.))
            if key!='Recto':
                y=selected['Recto'][valid]
                switches=np.bincount(z*4+y,minlength=16)
                v.update(switches={str(i)+str(j):int(n)for (i,j),n in zip(np.ndindex(4,4),switches)})
                v.update(labelled_both=int(((z<2)&(y<2)).sum()),lost=int(((z==0)&(y==1)).sum()),
                         fixed=int(((z==1)&(y==0)).sum()))
            dest[key]=v
    return rows
def score(a,k,sigs):
    truth=reader(a,k,'mask');ct=reader(a,k,'volume')
    marks=np.load(a.original/'marks'/(k+'.npy'),allow_pickle=False)
    hands=list(w.panel.guides(truth))
    require(len(hands)==len(marks),'Marks and targets')
    records={};folders={}
    for key in NEW+w.ARMS:
        out=a.out if key in NEW else a.original
        p=out/'curves'/k/key
        require(sha(p/'times.json')==sigs[k+'/'+key],'Unverified method')
        times=read(p/'times.json')
        require(len(times)==len(marks)and min(np.diff([0.]+[r['elapsed']for r in times]))>0.,'Incomplete times')
        records[key]=times;folders[key]=p
    units=[]
    for j,(target,line)in enumerate(hands):
        require(np.array_equal(marks[j],line),'Actual guide mismatch')
        base,normal=fixed14.plane(ct,line)
        b,n=w.sg.seed_grid(ct,line,24,2)
        require(np.array_equal(base[20:-20],b)and np.array_equal(normal,n),'Different physical planes')
        center=w.panel.eligible_rays(truth,target,b,n)
        full,edge=w.eval_mask(truth,target,base,normal)
        guides={};speed={}
        for method,ts in records.items():
            f=folders[method]/(str(j)+'.npy')
            require(sha(f)==ts[j]['hash'],'Curve changed')
            h=np.load(f,allow_pickle=False)
            x=b if method=='Native'else base
            require(h.shape==x.shape[:2],'Height map dimensions')
            guides[method]=codes(ct,truth,target,x,normal,h)
            speed[method]=ts[j]['elapsed']
        close={m:q if m=='Native'else q[20:-20]for m,q in guides.items()}
        long={m:q for m,q in guides.items()if m!='Native'}
        ok24=np.logical_and.reduce([z!=3 for z in close.values()])
        ok64=np.logical_and.reduce([z!=3 for z in long.values()])
        total=summarize(close,dict(near=center,near_shared=center&ok24),speed)
        total.update(summarize(long,dict(full=full,outer=edge,shared=full&ok64,shared_outer=edge&ok64),speed))
        units.append(total)
    return dict(counts=add(units),seconds={k:d[-1]['elapsed']for k,d in records.items()})
def grade(a,names):
    seal=read(a.out/'sealed.json');cfg=control(a,names)
    require(sha(a.out/'protocol.json')==seal['protocol']and cfg==read(a.out/'protocol.json'),'Changed settings')
    old=read(a.original/'sealed.json')
    rows={}
    for k in names:
        dst=a.out/'results'/(k+'.json')
        if not dst.exists():lock(dst,score(a,k,dict(old['files'],**seal['files'])))
        rows[k]=read(dst)
        print(k,rows[k]['counts']['full']['Recto']['target'],flush=True)
    record={n:add([rows[k]for k in ks])for n,ks in w.panels().items()}
    ref=record['original']['counts']['near']['Native']
    require([ref[x]for x in ('n','traces','target','wrong')]==[569337,831,541283,1830],'Published native counts differ')
    lock(a.out/'report.json',dict(results=record,by=rows,seal=sha(a.out/'sealed.json')))
    for part,r in record.items():
        for t in ['near','near_shared','full','shared','shared_outer']:
            print(part,t,*[m+'='+str((b['target'],b['wrong'],b['missing']))for m,b in r['counts'][t].items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['run','grade'])
    for k in ['out','original','scroll-trace','cubes','secondary','relay']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    a=p.parse_args();a.fetch=False
    require(__debug__,'Use assertions')
    w.setup(a)
    names=sum(w.panels().values(),[])
    if a.phase=='run':run(a,names)
    else:grade(a,names)
