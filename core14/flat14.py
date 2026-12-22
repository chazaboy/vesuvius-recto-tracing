"""Checkpoint-based 128-pixel inference on a measured 9 µm chart.
Consumes only reader arrays and masks. Supply weights separately.
"""
import numpy as np
import torch
from io14 import ensure
from mask_normalize import normalize as measured_only

def robust(x):
    """vc_reader robust mode for native uint8, including zero padding."""
    ensure(x.dtype==np.uint8 and x.size>0,'Expected a nonempty uint8 CT stack')
    counts=np.bincount(x.ravel(),minlength=256)
    end=counts.cumsum()
    def order(cdf,values,p):
        index=(x.size-1)*p
        a,b=int(np.floor(index)),int(np.ceil(index));weight=index-a
        i,j=cdf.searchsorted([a,b],side='right')
        return values[i]*(1.-weight)+values[j]*weight
    levels=np.arange(256,dtype='f8')
    lo=order(end,levels,.01);hi=order(end,levels,.99)
    levels=np.clip(levels,lo,hi).astype('f4').astype('f8')
    center=order(end,levels,.5)
    diff=np.abs(levels-center)
    s=diff.argsort()
    scale=1.4826*order(counts[s].cumsum(),diff[s],.5)
    if scale<1.e-6:
        raw=np.arange(256,dtype='f8')
        scale=np.sqrt(np.sum(counts*(raw-raw.dot(counts)/x.size)**2)/x.size)
        if scale<1.e-6:scale=(hi-lo)/2
        if scale<1.e-6:scale=1.
    return ((levels-center)/scale).astype('f4')[x]

def hann():
    a=torch.hann_window(128,periodic=False,dtype=torch.float32)
    w=torch.outer(a,a)
    return torch.clamp(w/w.max(),min=.001).numpy()

def tiles(x,policy):
    ensure(x.shape==(17,384,384)and x.dtype=='u1','Expected 17 layers of a 384 by 384 native crop')
    ensure(policy in ('flat','measured','global'),'Unknown normalization')
    source=measured_only(x)if policy=='global' and x.any()else None
    records=[]
    for y in range(0,257,64):
        for i in range(0,257,64):
            p=x[:,y:y+128,i:i+128]
            if not p.any():continue
            if policy=='flat':v=robust(p)
            elif policy=='measured':v=measured_only(p)
            else:v=source[:,y:y+128,i:i+128]
            records.append((y,i,v))
    return records
@torch.inference_mode()
def batch(nets,patches,mirror=True,block=8):
    """Use each checkpoint's sigmoid score, undo mirrors, then average."""
    ensure(nets and block>0 and patches,'Need at least one network and a measured patch')
    device=next(iter(nets.values())).device
    variants=[(),(2,),(3,),(2,3)]if mirror else [()]
    pred=[]
    for i in range(0,len(patches),block):
        q=torch.from_numpy(np.stack(patches[i:i+block])).to(device)
        result=torch.zeros((len(q),128,128),device=device,dtype=torch.float32)
        for dims in variants:
            a=torch.flip(q,dims)if dims else q
            total=torch.zeros_like(result)
            for e in nets.values():
                ensure(e.device==device,'Model device mismatch')
                with torch.autocast('cuda',dtype=torch.float16,enabled=e.mode=='fp16'):
                    total+=e.net._logits(a).float()
            total/=float(len(nets))
            if len(nets)>1:
                total=torch.logit(total,eps=1.e-6).sigmoid()
            result+=torch.flip(total,[d-1 for d in dims])if dims else total
        pred.append(result/float(len(variants)))
    t=torch.cat(pred).cpu().numpy()
    ensure(np.isfinite(t).all()and t.min()>=0 and t.max()<=1,'Nonfinite scores')
    return t
def stitch(patches,scores,weights=None):
    ensure(len(patches)==len(scores),'Score count mismatch')
    w=hann()if weights is None else weights
    sums=np.zeros((384,384),'f4');weight=np.zeros_like(sums)
    for (y,x,_),values in zip(patches,scores):
        sums[y:y+128,x:x+128]+=w*values
        weight[y:y+128,x:x+128]+=w
    return np.divide(sums,weight,out=np.zeros_like(sums),where=weight>0)
def predict(nets,stack,valid,order=(0,1),mirror=True,policy='flat',block=8):
    ensure(stack.shape==(21,384,384)and stack.dtype=='u1'and valid.shape==(384,384)and valid.dtype==bool,
           'Expected a native depth-21 tile and a registered validity mask')
    ensure(tuple(order)in ((0,),(1,),(0,1)),'Use the forward or reverse order or both')
    result=np.zeros((2,384,384),'f4')
    x=np.where(valid[None],stack[2:19],np.uint8(0))
    if policy!='flat':x=np.where(valid[None],np.maximum(x,1),0).astype('u1')
    jobs=tiles(x,policy)
    if jobs:
        b=batch(nets,[a[::1 if j==0 else -1]for j in order for _,_,a in jobs],mirror,block)
        for j,s in zip(order,np.split(b,len(order))):result[j]=stitch(jobs,s)
    result[:,~valid]=0.
    return result,len(order)*len(jobs)*len(nets)*(4 if mirror else 1)
def chart(keys,load,mask,nets,write,pilots=None,mirror=True,policy='flat',block=8):
    import time,orient14 as ori,ink14 as ix
    start=time.perf_counter()
    good=[k for k in keys if mask(k).any()]
    select=[good[i] for i in np.linspace(0,len(good)-1,4,dtype=int)]if pilots and len(good)>=4 else []
    stats=[];cache={}
    for k in select:
        raw,v=cache[k]=load(k)
        q=ix.measured(raw,v)
        ensure(q is not None,'A pilot lost all support')
        stats.append(ori.preference(*(ori.paired(pilots[m],[q,q[::-1]])for m in ori.PILOT),v).tolist())
    order=ori.vote(stats);views=[];examples=0
    for k in keys:
        raw,v=cache[k]if k in cache else load(k)
        ensure(v.any()==(k in good),'Changed support')
        y,c=predict(nets,raw,v,order,mirror,policy,block)
        examples+=c
        used=np.zeros((len(nets),2),bool)
        if c:used[:,list(order)]=True
        record=write(k,y,v,used,used.any(0))
        views.append(dict(id=k,available=used.any(0).tolist(),completed=time.perf_counter()-start,receipt=record))
    return dict(views=views,rule=policy,plan=list(nets),inputs=len(keys),measured=len(good),abstained=bool(pilots)and len(order)==2,
                forward_examples=examples+4*len(select),orders=list(order),pilots=select,covariance=stats,mirror=mirror,seconds=time.perf_counter()-start)
