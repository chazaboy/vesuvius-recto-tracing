"""Choose a depth order and paired Reader offsets from measured CT scores on a single chart."""
from pathlib import Path
import time
import numpy as np
import torch
from io14 import read,save,ensure,sha,outdir,commit
from ink14 import NAMES,checkpoints,engines,measured
from orient14 import paired
from mask_normalize import normalize
PAIR=('v3','argus')
DEPTH=(0,-2,2)
def decide(x):
    ensure(x.ndim==2 and x.shape[0]==2 and np.isfinite(x).all(),'Invalid measured scores')
    if not x.shape[1]:return dict(orders=[0,1],sigma=None,p99=None)
    y=x.astype('f8')
    std=y.std(1);q=np.quantile(y,.99,axis=1)
    k=int(std.argmax())
    orders=[k]if std[k]>std[1-k]*1.05 and q[k]>q[1-k]else[0,1]
    return dict(orders=orders,sigma=std.tolist(),p99=q.tolist())
def offsets(t):
    # 2 models x 3 depths x measured positions for a retained reading order.
    ensure(t.ndim==3 and t.shape[:2]==(2,3)and np.isfinite(t).all(),'Bad depth inputs')
    if not t.shape[2]:return [0,0],None
    means=t.mean(0).astype('f8')
    both=means.std(1)
    std=t.astype('f8').std(2)
    choices=[]
    for v in std:
        best=np.flatnonzero(v==v.max())
        i=int(best[0])if len(best)==1 and both[1:].max()>both[0]else 0
        choices.append(i)
    return choices,dict(joint=both.tolist(),individual=std.tolist(),enabled=bool(both[1:].max()>both[0]))
def combine(four,pair,indices,enabled):
    # The depth gate uses the dispersion of the two-model mean. It can
    # open even when each model independently chooses the central plane.
    if not enabled:return four
    return (four+(pair[0,indices[0]]+pair[1,indices[1]])*.5)*.5
def gather(k,load,nets):
    x,v=load(k);a=measured(x,v)
    fields={}
    if a is None:
        return dict(x=x,valid=v,four=np.zeros((2,384,384),'f4'),central=np.zeros((2,2,384,384),'f4'))
    for m in NAMES:
        fields[m]=paired(nets[m],[a,a[::-1]])
        fields[m][:,~v]=0.
    f=sum(fields[m]for m in ('v3','argus','bhand','v4'))*.25
    return dict(x=x,valid=v,four=f,central=np.stack([fields[m]for m in PAIR]))
def shifted(record,orders,nets):
    x=record['x'];v=record['valid']
    values=np.zeros((2,3,2,384,384),'f4')
    values[:,0]=record['central']
    if not v.any():return values
    batch={d:normalize(np.where(v[None],np.maximum(x[2+d:19+d],1),np.uint8(0)))for d in DEPTH[1:]}
    for j,m in enumerate(PAIR):
        for order in orders:
            views=[batch[d][::1 if order==0 else -1]for d in DEPTH[1:]]
            values[j,1:,order]=paired(nets[m],views)
    values[:,:,:,~v]=0.
    return values
@torch.inference_mode()
def chart(keys,load,nets,write,third=None,final=None,*,start=None,central_only=False,store=None):
    """Use one source chart with a single consistent orientation. Never inspect reference labels."""
    clock=time.perf_counter
    if start is None:start=clock()
    ensure(0<len(keys)<=64 and len(keys)==len(set(keys)),'Provide 1 to 64 distinct tiles from one chart')
    records=[gather(k,load,nets)for k in keys]
    full=np.hstack([t['four'][:,t['valid']]for t in records])
    meta=decide(full)
    chosen=meta['orders']
    ensure(set(chosen)==set(1-i for i in decide(full[::-1])['orders']),'Order asymmetry')
    decision={};selected={}
    if not central_only:
        for t in records:t['shifted']=shifted(t,chosen,nets)
        for i in chosen:
            samples=np.concatenate([t['shifted'][:,:,i][:,:,t['valid']]for t in records],axis=2)
            choices,s=offsets(samples)
            enabled=s is not None and s['enabled']
            decision[str(i)]=dict(offsets=[DEPTH[j]for j in choices],dispersion=s,enabled=enabled)
            selected[i]=choices,enabled
    meta['depth']=decision
    views=[]
    num=0
    for key,t in zip(keys,records):
        v=t['valid'];f=t['four']
        avail=np.zeros(2,bool);calls=np.zeros((4,2),bool)
        s=np.zeros_like(f)
        if v.any():
            num+=1
            calls[:]=True
            for i in chosen:
                avail[i]=True
                s[i]=f[i]if central_only else combine(f[i],t['shifted'][:,:,i],*selected[i])
        if store is not None:store(key,t)
        receipt=write(key,s,v,calls,avail)
        views.append(dict(id=key,available=avail.tolist(),completed=clock()-start,receipt=receipt))
    return dict(plan=list(NAMES),orders=chosen,inputs=len(keys),measured=num,decision=meta,views=views,
           forward_examples=num*(8+(0 if central_only else 4*len(chosen))),seconds=clock()-start)
def run(files,weights,out,device,central_only=False):
    ensure(len({p.resolve()for p in files})==len(files),'Repeated window')
    paths=checkpoints(weights,NAMES);models=engines(paths,device,False)
    dst=outdir(out)
    old={}
    def load(i):
        with np.load(files[i],allow_pickle=False)as z:return z['ct'],z['valid']
    def store(i,t):old[i]=t['four']
    def write(i,s,v,m,av):
        path=dst/f'{i:04}.npz'
        data=dict(scores=s,priority=s.max(0),valid=v,central=old.pop(i),measured=m,available=av)
        with path.open('xb')as f:np.savez_compressed(f,**data)
        with np.load(path,allow_pickle=False)as z:ensure(all(np.array_equal(z[k],a)for k,a in data.items()),'Readback mismatch')
        return dict(source=sha(files[i]),file=path.name,sha=sha(path))
    result=chart(list(range(len(files))),load,models,write,central_only=central_only,store=store)
    result.update(directions=['as stored','reversed'],weights={k:sha(p)for k,p in paths.items()},central_only=central_only,
           depth_models=list(PAIR),offset_units='planes relative to the stored CT',
           warning='For triage. Compare both central orders and retain the shuffled and depth checks before any interpretation.')
    save(dst/'index.json',result)
    commit(dst,out)
    return {k:v for k,v in result.items()if k!='views'}
