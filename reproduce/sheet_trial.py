"""Wall-clock study from four marks through reopened TIFXYZ and two-orientation Reader outputs."""
from pathlib import Path
from time import perf_counter as clock
import sys,argparse,hashlib,json
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import sheet_assets as inputs,sheet_models as solver,expand14 as expand,io14
from sheet_assets import KEYS,check,sha,read,save,np
from sheet_models import ARMS,torch
def settings(a):
    sources=[Path(__file__),Path(inputs.__file__),Path(expand.__file__),Path(expand.revisit.__file__),
          Path(expand.revisit.src.__file__),Path(expand.inspect14.__file__)]
    return dict(solver=solver.registration(a),source={f.name:sha(f)for f in sources},
             inputs=sha(inputs.SOURCE),reader=sha(a.reader),budget=60,width=192,output=384,
             warmup='first complete site all arms once, performance only',
             jobs={k:np.roll(ARMS,i).tolist()for i,k in enumerate(KEYS)})
def files(folder,skip=None):
    return {p.relative_to(folder).as_posix():sha(p)for p in sorted(folder.rglob('*'))if p.is_file()and p!=skip}
def clock_one(a,m,row,models,reader,tmp,start):
    i=row['id']
    out=tmp/str(i)
    out.mkdir()
    first=clock()
    ct=inputs.cut(a.root,row)
    loaded=clock()
    report=dict(id=i,method=m,roll=row['roll'],input=loaded-first,trace=None,render=None,
          trace_ok=False,render_ok=False)
    if ct is None:
        report['failure']='Public block absent'
    else:
        origin=np.asarray(row['origin'])
        marks=np.asarray(row['marks'])-origin
        g,warn,stats=solver.answer(ct,marks,models,m,192)
        solver.sync(a.device)
        report.update(solve_s=clock()-loaded,detail=stats)
        if stats['inside']:
            surface=out/'surface.tifxyz'
            solver.persist(g,warn,stats,surface,origin,row['pitch'],row['roll'],row['scan'],m,marks)
            traced=clock()
            report.update(trace_ok=True,trace=traced-start)
            scene=expand.render((ct,origin,None),surface,out/'window',stats['center'],reader)
            solver.sync(a.device)
            report.update(render_ok=bool(scene['measured']),summary=scene,render_s=clock()-traced)
        else:report['failure']=stats.get('failure','No valid coordinates')
    report['files']=files(out)
    save(out/'receipt.json',report)
    check(read(out/'receipt.json')==report,'Receipt changed')
    return dict(id=i,t=clock()-start,digest=sha(out/'receipt.json'))
def verify(p,sites,m):
    rows=read(p/'clock.json')
    check(len(rows)==len(sites),'Incomplete arm')
    result=[];prior=0
    for item,site in zip(rows,sites,strict=True):
        i=item['id']
        f=p/str(i)/'receipt.json'
        check(i==site['id']and item['digest']==sha(f),'Unverified site')
        data=read(f)
        check(data['files']==files(f.parent,f)and data['id']==i and data['method']==m,'Output changed')
        check(prior<item['t']and (not data['trace_ok']or prior<data['trace']<=item['t']),'Invalid timing')
        result.append(dict(data,finished=item['t']))
        prior=item['t']
    return result
@torch.inference_mode()
def run(a):
    if a.replay:inputs.use_replay()
    setup=clock()
    fixed=settings(a)
    cases=inputs.registry()
    models,controls=solver.install(a)
    reader,signature=expand.revisit.engine(a.reader,a.device)
    check(signature==fixed['reader'],'Different weights')
    out=a.root/('trial'if a.phase=='run'else 'probe')
    save(out/'config.json',fixed)
    first=next(r for k in KEYS for r in cases[k]if None not in r['blocks'].values())
    for m in ARMS:
        # Identical untimed warm-up. Never used for evaluation.
        marker=out/('warm-'+m)
        if marker.exists():
            from uuid import uuid4
            marker=out/('restart-'+m+'-'+uuid4().hex[:12])
        temp=io14.outdir(marker)
        t=clock_one(a,m,first,models,reader,temp,clock())
        row=read(temp/str(first['id'])/'receipt.json')
        print('warmup',m,round(t['t'],3),row['trace_ok'],row['render_ok'],flush=True)
        io14.commit(temp,marker)
    print('setup',round(clock()-setup,2),'parity',controls,flush=True)
    if a.phase!='run':return
    ledger={}
    for k in KEYS:
        ledger[k]={}
        for m in fixed['jobs'][k]:
            if (out/'pause').exists():return
            f=out/k/m
            if not f.exists():
                temp=io14.outdir(f)
                solver.sync(a.device)
                start=clock()
                rows=[clock_one(a,m,r,models,reader,temp,start)for r in cases[k]]
                save(temp/'clock.json',rows)
                io14.commit(temp,f)
            current=verify(f,cases[k],m)
            ledger[k][m]=sha(f/'clock.json')
            print(k,m,len(current),sum(z['render_ok']and z['finished']<=60. for z in current),
                  round(current[-1]['finished'],2)if current else 0.,flush=True)
    check(settings(a)==fixed,'Clock source changed')
    save(out/'sealed.json',dict(inputs=sha(inputs.SOURCE),config=sha(out/'config.json'),arms=ledger,parity=controls))
def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['probe','run'])
    p.add_argument('--replay',action='store_true',help='Retrospective 384-cube test with earlier guides')
    for k in ['root','reader','scroll-trace','layers']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    return p.parse_args()
if __name__=='__main__':run(args())
