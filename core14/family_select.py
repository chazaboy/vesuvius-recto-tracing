"""Family-level selection for a uniformly oriented chart. All checkpoints remain local."""
from pathlib import Path
import time
import numpy as np
import torch
import ink14,automatic14,transfer14,family14,flat14
from io14 import ensure,read,save,outdir,commit,sha
POLICY=Path(__file__).resolve().parents[1]/'reproduce/family_policy.json'
def parameters():
    doc=read(POLICY)
    ensure(set(doc)=={'rule','equal','constant','adaptive'}and doc['rule']in ('adaptive','equal','order')
        and doc['equal']==[0.]*7 and doc['constant'][2:]==[0.]*5,'Unexpected policy')
    for method in ('equal','constant','adaptive'):
        family14.weights(np.zeros((2,3,7)),doc[method])
    return doc
def acquire(key,load,readers,final,scan):
    row=automatic14.gather(key,load,readers)
    v,x=row['valid'],row['x']
    scores=np.zeros((3,2,*v.shape),'f4')
    scores[0]=row['four']
    count=0
    if v.any():
        count=8
        for j,net in enumerate((final,scan)):
            scores[j+1],calls=flat14.predict(net,x,v)
            count+=calls
    return v,scores,count
@torch.inference_mode()
def chart(keys,load,readers,write,third,final,*,start=None,method=None,store=None):
    ensure(0<len(keys)<=64 and len(set(keys))==len(keys),'Use 1 to 64 unique windows per chart')
    if start is None:start=time.perf_counter()
    params=parameters()
    method=method or params['rule']
    if method=='order':
        return automatic14.chart(keys,load,readers,write,start=start,central_only=True,
             store=(None if store is None else lambda k,row:store(k,row['four'][None])))
    ensure(method in ('equal','constant','adaptive')and third and final,'Also supply the five VILLA checkpoints')
    rows=[acquire(k,load,readers,final,third)for k in keys]
    source=np.concatenate([p[:,:,v]for v,p,c in rows],axis=-1)
    how=family14.choose(source,params[method])
    views=[]
    for k,(v,p,count)in zip(keys,rows,strict=True):
        available=np.zeros(2,bool)
        if v.any():available[how['orders']]=True
        mask=np.full((3,2),bool(v.any()),bool)
        result=family14.fuse(p,how)
        ensure(not result[:,~v].any()and not result[~available].any(),'Order or coverage mismatch')
        if store is not None:store(k,p)
        receipt=write(k,result,v,mask,available)
        views.append(dict(id=k,available=available.tolist(),completed=time.perf_counter()-start,receipt=receipt))
    return dict(plan=list(family14.FAMILIES),inputs=len(keys),orders=how['orders'],decision=how,
             measured=sum(bool(v.any())for v,_,_ in rows),forward_examples=sum(c for _,_,c in rows),
             views=views,rule=method,seconds=time.perf_counter()-start)
def run(a,device):
    files=a.tiles
    ensure(0<len(files)<=64 and len({p.resolve()for p in files})==len(files),'One chart with distinct measured windows is required')
    params=parameters();selected=params['rule']if a.method=='selected'else a.method
    paths=ink14.checkpoints(a.weights,ink14.NAMES)
    readers=ink14.engines(paths,device,False)
    third=final=None
    if selected!='order':
        ensure(a.transfer and a.finals,'Also supply --finals and --transfer')
        third=transfer14.ensemble(a.transfer,device)
        final=transfer14.ensemble(a.finals,device,True)
    folder=outdir(a.out)
    measured={}
    def load(i):
        with np.load(files[i],allow_pickle=False)as z:return z['ct'],z['valid']
    def store(i,p):measured[i]=p
    def write(i,s,v,used,available):
        f=folder/('%04d.npz'%i)
        fields=dict(scores=s,priority=s.max(0),valid=v,used=used,available=available,inputs=measured.pop(i))
        with f.open('xb')as target:np.savez_compressed(target,**fields)
        with np.load(f,allow_pickle=False)as z:
            ensure(all(np.array_equal(z[k],value)for k,value in fields.items()),'Map changed on readback')
        return dict(file=f.name,source=sha(files[i]),sha=sha(f))
    result=chart(list(range(len(files))),load,readers,write,third,final,method=selected,store=store)
    result.update(rule=selected,training_choice=params['rule'],policy=sha(POLICY),device=device,
         weights={k:sha(p)for k,p in paths.items()},directions=['as stored','reversed'],
         advice='Review both available orders, raw CT and an independently initialized grid before interpreting a sign.')
    if third:result.update(transfer=transfer14.SIGNED,final=transfer14.FINAL)
    save(folder/'index.json',result)
    commit(folder,a.out)
    return {k:v for k,v in result.items()if k!='views'}
