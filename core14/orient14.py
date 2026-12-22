"""Pilot the direction of a *uniformly oriented* chart. Abstain when reader covariance is inconclusive."""
import time
import numpy as np
import torch
from io14 import ensure,sha,save,outdir,commit
from ink14 import measured,checkpoints,engines,NAMES
PILOT=('v3','argus')
def preference(a,b,v):
    # Symmetric under exchange of readers. No labels, probability cut or preferred orientation.
    x,y=a[:,v].astype('f8'),b[:,v].astype('f8')
    return ((x-x.mean(1,keepdims=True))*(y-y.mean(1,keepdims=True))).mean(1)
def vote(rows):
    if len(rows)!=4:return (0,1)
    x=np.asarray(rows,'f8')
    ensure(x.shape==(4,2)and np.isfinite(x).all(),'Invalid pilot scores')
    means=x.mean(0)
    k=int(np.argmax(means))
    if means[k]>1.5*max(0.,means[1-k]) and np.count_nonzero(x[:,k]>x[:,1-k])>=3:return (k,)
    return (0,1)
def paired(net,views):
    y=net.run(views)
    ensure(y.dtype==np.float32 and y.shape==(2,384,384)and np.isfinite(y).all()and y.min()>=0 and y.max()<=1,'Bad Reader map')
    return y
@torch.inference_mode()
def chart(keys,load,mask,nets,write,solo=False,start=None,clock=time.perf_counter):
    """Write (key, paired scores, support, measured reader orders, available score orders).

    Callers must keep a consistent CT layer convention across the entire group.
    Missing directions are zero placeholders. Never use them as contrary evidence.
    """
    start=clock()if start is None else start
    ensure(len(keys)>0 and len(set(keys))==len(keys),'Provide distinct tile identifiers')
    plan=('argus',)if solo else NAMES
    measured_keys=[]
    for k in keys:
        v=mask(k)
        ensure(v.dtype==bool and v.shape==(384,384),'Bad support')
        if v.any():measured_keys.append(k)
    support=set(measured_keys)
    pilots=[measured_keys[i]for i in np.linspace(0,len(measured_keys)-1,4,dtype=int)]if len(support)>=4 else []
    cache={};rows=[];batches=0;views=[];padding=0
    def load_key(k):
        x,v=load(k)
        a=measured(x,v)
        ensure((a is not None)==(k in support),'Support changed after screening')
        return a,v
    for k in pilots:
        a,v=load_key(k)
        data={j:paired(nets[j],[a,a[::-1]])for j in PILOT}
        batches+=len(PILOT)
        rows.append(preference(data['v3'],data['argus'],v).tolist())
        cache[k]=(a,v,data)
    chosen=vote(rows)
    initial=clock()-start
    def flush(k,v,used,values):
        avail=np.zeros(2,bool);s=np.zeros((2,384,384),'f4')
        if k in support:
            for i in chosen:
                for name in plan:s[i]+=values[name][i]
                s[i]/=np.float32(len(plan))
                avail[i]=True
            s[:,~v]=0.
        out=write(k,s,v,used,avail)
        views.append(dict(id=k,available=avail.tolist(),completed=clock()-start,receipt=out))
    # Keep pilot estimates for reuse. Use two independent windows per call on a single order.
    pending=[]
    def evaluate(batch):
        nonlocal batches,padding
        values=[{}for _ in batch];flags=[np.zeros((4,2),bool)for _ in batch]
        for j,(k,a,v,data)in enumerate(batch):
            for name,z in data.items():
                values[j][name]=z
                flags[j][NAMES.index(name)]=True
        for name in plan:
            requests=[(j,i)for j in range(len(batch))if name not in values[j]for i in chosen]
            if not requests:continue
            ensure(len(requests)<=2,'Inconsistent group batch')
            inputs=[batch[j][1][::1 if i==0 else -1]for j,i in requests]
            padding+=2-len(inputs)
            fields=paired(nets[name],inputs if len(inputs)==2 else inputs*2)
            batches+=1
            for (j,i),field in zip(requests,fields):
                flags[j][NAMES.index(name),i]=True
                values[j].setdefault(name,{})[i]=field
        for j,(k,a,v,data)in enumerate(batch):flush(k,v,flags[j],values[j])
    for k in keys:
        if k in cache:a,v,data=cache.pop(k)
        else:
            a,v=load_key(k);data={}
        if a is None:
            flush(k,v,np.zeros((4,2),bool),{})
            continue
        pending.append((k,a,v,data))
        if len(pending)*len(chosen)==2:
            evaluate(pending);pending=[]
    if pending:evaluate(pending)
    return dict(plan=list(plan),pilots=pilots,covariance=rows,orders=list(chosen),abstained=len(chosen)==2,
                pilot_seconds=initial,seconds=clock()-start,inputs=len(keys),measured=len(support),batches=batches,
                padded=padding,forward_examples=batches*2-padding,views=views)
def run(files,weights,out,device,solo):
    paths=checkpoints(weights,PILOT if solo else NAMES)
    nets=engines(paths,device,True)
    root=outdir(out)
    ensure(len(set(f.resolve()for f in files))==len(files),'Repeated tile path')
    def load(i):
        with np.load(files[i],allow_pickle=False)as z:return z['ct'],z['valid']
    def mask(i):
        with np.load(files[i],allow_pickle=False)as z:return z['valid']
    def write(i,s,v,m,av):
        p=root/f'{i:04}.npz'
        data=dict(scores=s,priority=s.max(0),valid=v,measured=m,available=av)
        np.savez(p,**data)
        with np.load(p,allow_pickle=False)as z:ensure(all(np.array_equal(z[k],a)for k,a in data.items()),'Map readback mismatch')
        return dict(file=p.name,source=sha(files[i]),sha=sha(p))
    result=chart(list(range(len(files))),load,mask,nets,write,solo)
    result.update(readers=list(NAMES),directions=['as stored','reversed'],weight_hashes={k:sha(p)for k,p in paths.items()},
                  warning='Only for one uniform chart. A skipped order is unavailable, never negative. Verify both orders before interpretation.')
    save(root/'index.json',result)
    commit(root,out)
    return {k:v for k,v in result.items()if k!='views'}
