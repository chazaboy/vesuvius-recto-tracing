"""Use a uniform set of Readers on every measured tile of a proposal group."""
import time
from pathlib import Path
import numpy as np
import torch
from budget14 import prepare,run_once,pair_map,ORDER
from io14 import ensure,save,sha,outdir,commit
from ink14 import engines,checkpoints,NAMES
@torch.inference_mode()
def complete(keys,load,nets,write,seconds,start=None,clock=time.perf_counter):
    """Predict on both orders. The first complete pass is mandatory, even for a small planning budget."""
    ensure(0<len(keys)<=192 and len(set(keys))==len(keys),'Select 1 to 192 distinct tiles')
    ensure(np.isfinite(seconds)and seconds>0,'Positive budget required')
    start=clock()if start is None else start
    rows={};timings=[]
    for k in keys:
        a,v=load(k)
        buf=prepare(a,v,nets,True)
        r=rows[k]=dict(valid=v,ct=buf,prob={})
        if buf is not None:
            t=clock();r['prob'][ORDER[0]]=run_once(buf,nets[ORDER[0]])
            timings.append(clock()-t)
    first=clock()-start
    reserve=.075+.007*len(rows)
    plan=[ORDER[0]]if timings else []
    history=[sum(timings)]if timings else []
    for model in ORDER[1:]:
        if not history or clock()-start+reserve+1.08*max(history)>seconds:break
        t=clock()
        for r in rows.values():
            if r['ct']is not None:r['prob'][model]=run_once(r['ct'],nets[model])
        history.append(clock()-t)
        plan.append(model)
    for r in rows.values():r.pop('ct')
    views=[]
    for k,r in rows.items():
        v=r['valid']
        s,calls=pair_map(v,[r]if r['prob']else [])
        ensure(not r['prob']or tuple(r['prob'])==tuple(plan),'Partial pass')
        receipt=write(k,s,v,calls)
        views.append(dict(id=k,completed=clock()-start,receipt=receipt))
    elapsed=clock()-start
    return dict(seconds=elapsed,limit=seconds,on_time=elapsed<=seconds,measured=len(timings),passes=[len(timings)]*len(plan),
                plan=plan,inputs=len(keys),first=first,reserve=reserve,inference=history,views=views)
def run(files,weights,out,device,seconds):
    paths=checkpoints(weights,NAMES)
    nets=engines(paths,device,True)
    root=outdir(out)
    ids=list(range(len(files)))
    def load(i):
        with np.load(files[i],allow_pickle=False)as z:return z['ct'],z['valid']
    def write(i,s,v,m):
        f=root/f'{i:04}.npz'
        np.savez(f,scores=s,valid=v,measured=m)
        with np.load(f,allow_pickle=False)as z:ensure(np.array_equal(z['scores'],s)and np.array_equal(z['measured'],m),'Output changed')
        return dict(file=f.name,sha=sha(f),source=sha(files[i]))
    result=complete(ids,load,nets,write,seconds)
    result.update(readers=list(NAMES),weight_hashes={k:sha(v)for k,v in paths.items()})
    save(root/'index.json',result);commit(root,out)
    return {k:v for k,v in result.items()if k!='views'}
