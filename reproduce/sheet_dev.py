"""Verify wider guide propagation on previous development sites. No new region selection."""
from pathlib import Path
from time import monotonic as clock
import sys,argparse,hashlib
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import recto_data as room
from recto_data import sha,check,save,read,np
import sheet_models as model,sheet_measure as metric
from sheet_models import torch,ARMS
def direction(key):
    return int(hashlib.sha256(('RC14 448 direction 28/'+key).encode('utf8')).hexdigest(),16)%2
def summary(rows):
    def tab(group):
        pooled=room.pair_grade.add([d['measurement']for d in group])
        arms={}
        for k in ARMS:
            logs=[d['notes'][k]for d in group]
            arms[k]=dict(total=len(logs),success=sum(q['inside']>0 for q in logs),
              extended=sum(q['mode']=='extended'for q in logs),
              seconds=sum(q['seconds']for q in logs),flagged=sum(q['flagged']for q in logs))
        return dict(metrics=pooled,counts=arms)
    rolls=sorted(set(r['roll']for r in rows))
    by={k:tab([d for d in rows if d['roll']==k])for k in rolls}
    all0=tab(rows)
    for k,v in [('all',all0),*by.items()]:
        r=v['metrics']['all']
        print(k,'A',round(r['total']['area'],3),'shared',round(r['total']['shared'],3),flush=True)
        for m,s in r['methods'].items():
            print(m,*[round(s[f],4)for f in ('good','largest','shared_good','extreme','safe','safe_good')],v['counts'][m]['extended'],flush=True)
    both=all0['metrics']['all']['methods']
    go=all(both['Bent'][c]>both['Arc'][c]for c in ('good','largest'))
    return dict(by=by,pooled=all0,advance=go)
def develop(a,hits,models,r,local):
    ct,grid,valid=room.load(a.root,r,False,local)
    axis=direction(r['key'])
    available=dict(room.starts(r,grid,valid))
    check(axis*3 in available,'Missing center line')
    marks=available[axis*3]
    grid[~valid]=np.nan
    methods={};notes={}
    for m in ARMS:
        start=clock()
        g,flags,rec=model.answer(ct,marks,models,m,96)
        model.sync(a.device)
        rec['seconds']=clock()-start
        methods[m]=(g,flags)
        notes[m]=rec
        if a.phase=='probe':print(m,g.shape,rec['mode'],rec['inside'],rec['flagged'],round(rec['seconds'],3),flush=True)
    result,_,_=metric.compare(hits,grid,None,axis,r['pitch'],ct.shape,80,48,methods)
    if a.phase=='dev':
        path=a.out/'fields'/(r['key']+'.npz')
        path.parent.mkdir(exist_ok=True,parents=True)
        arrays={k+t:v[i]for k,v in methods.items()for i,t in enumerate(('_xyz','_flags'))}
        if not path.exists():
            with path.open('xb')as out:np.savez(out,**arrays)
        with np.load(path,allow_pickle=False)as z:
            check(all(np.array_equal(val,z[k],equal_nan=True)for k,val in arrays.items()),'Field readback')
        for v in notes.values():v['fields']=sha(path)
    return dict(key=r['key'],roll=r['roll'],axis=axis,marks=marks.tolist(),notes=notes,measurement=result)
@torch.inference_mode()
def trial(a,local=None):
    hits=metric.Hits(a.library)
    metric.selftest(hits)
    if a.phase=='test':return
    models,ctl=model.install(a)
    print('Mounted parity',ctl,flush=True)
    cfg=dict(model.registration(a),measurements={f.name:sha(f)for f in
          [Path(__file__),Path(metric.__file__),D/'normal_hits.cpp',D/'recto_sites.json']})
    if a.phase=='dev':save(a.out/'conditions.json',cfg)
    rows=[]
    for r in room.manifest():
        if r['group']!='development':continue
        if (a.out/'pause').exists():return
        dst=a.out/(r['key']+'.json')
        if a.phase=='probe':
            row=develop(a,hits,models,r,local)
            summary([row]);return
        if not dst.exists():save(dst,develop(a,hits,models,r,local))
        row=read(dst);rows.append(row)
        print(len(rows),row['key'],row['axis'],*[round(row['measurement']['all']['methods'][m]['good'],4)for m in ARMS],flush=True)
    check(len(rows)==20,'Incomplete development study')
    result=summary(rows)
    save(a.out/'summary.json',dict(result,condition=sha(a.out/'conditions.json'),
        cases={r['key']:sha(a.out/(r['key']+'.json'))for r in rows},v5=ctl))
    print('Development criterion',result['advance'],flush=True)
def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['test','probe','dev'])
    for k in ['out','root','scroll-trace','layers','library']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    return p
if __name__=='__main__':trial(arguments().parse_args())
