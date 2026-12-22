"""Optional three-seed scan-transfer comparison on a uniformly oriented chart."""
import time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from io14 import ensure,sha,save,commit,outdir
import ink14 as ix
import orient14 as ori

# Production release after the November retrain. Callers provide files locally.
REVISION='39eab1b26c7484c2975698b03d881049f9520af6'
SIGNED={'seed42':'87ad4b751bc914ed8ae22aae1d81ad214712300ec0d0f8966f23d9a80b175364',
        'seed43':'621e30c86c3d9614473dc71973926e974cc71fb4c4b3fc059eb983c917a93365',
        'seed44':'51fb85735808bb5e9ab19c673b6867a462db9373c8390eaa7ddb1a0c60fe951a'}
FINAL={'villa42':'e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab',
       'villa43':'2aeaa85a35ef28d7bc7bf3e848c4a6a91385e9132710927fdba41133c4ecb28f'}
def model_path(root,key):
    folder=Path(root)
    for name in (key+'.pth','four_scrolls_scan_transfer_'+key+'.pth','production/four_scrolls_scan_transfer_'+key+'.pth'):
        p=folder/name
        if p.is_file():return p
    raise ValueError('Missing checkpoint '+key+' in supplied directory')
def ensemble(root,device,legacy=False):
    nets={}
    for key,signature in (FINAL if legacy else SIGNED).items():
        path=model_path(root,key)
        ensure(sha(path)==signature,'Checkpoint mismatch for '+key)
        d=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        cfg=d['config']
        ensure(int(cfg['seed'])==int(key[-2:])and cfg['model_type']=='vesuvius_unet_3d_stem_2d'
               and list(cfg['patch_size'])==[17,128,128],'Unexpected model configuration')
        w={k.removeprefix('module.'):v.to(device)for k,v in d['model'].items()if 'all_modules'not in k}
        ensure(len(w)==264 and sum(v.numel()for v in w.values())==34546498,'Unexpected Reader architecture')
        net=ix.Engine(SimpleNamespace(w=w,device=torch.device(device)),'fp16'if device=='cuda'else'fp32',2)
        # Engine.run uses the preformatted tensor layout only.
        net.base=None
        nets[key]=net
    return nets

def predict(batch,nets,mirror=True):
    ensure(0<len(batch)<=2 and len(nets)>0,'Use a batch of one or two views')
    z=np.stack(batch)
    accum=np.zeros((len(batch),384,384),'f4')
    axes=((),(2,),(3,),(2,3))if mirror else ((),)
    for engine in nets.values():
        for a in axes:
            out=engine.run(np.flip(z,a))
            accum+=np.flip(out,tuple(d-1 for d in a))
    accum/=np.float32(len(nets)*len(axes))
    ensure(np.isfinite(accum).all() and accum.min()>=0. and accum.max()<=1.,'Invalid transfer map')
    return accum

@torch.inference_mode()
def chart(keys,load,mask,nets,write,pilots=None,mirror=True,start=None,clock=time.perf_counter):
    """Run all seeds, optionally choose the order using the same V3 and Argus probes."""
    start=clock()if start is None else start
    ensure(keys and len(keys)==len(set(keys)),'Distinct inputs are required')
    supported=[k for k in keys if mask(k).any()]
    probes=[supported[i]for i in np.linspace(0,len(supported)-1,4,dtype=int)]if pilots is not None and len(supported)>=4 else []
    cache={};stats=[];views=[];pending=[]
    def take(k):
        ct,v=load(k)
        x=ix.measured(ct,v)
        ensure((x is not None)==(k in supported),'Support changed after planning')
        return x,v
    for k in probes:
        x,v=cache[k]=take(k)
        pair=[x,x[::-1]]
        stats.append(ori.preference(*(ori.paired(pilots[j],pair)for j in ori.PILOT),v).tolist())
    orders=ori.vote(stats)
    cost=clock()-start
    examples=0
    def emit(k,s,v):
        used=np.zeros((len(nets),2),bool)
        if v.any():used[:,list(orders)]=True
        s[:,~v]=0.
        receipt=write(k,s,v,used,used.any(0))
        views.append(dict(id=k,available=used.any(0).tolist(),completed=clock()-start,receipt=receipt))
    def flush():
        nonlocal examples
        b=[x[::1 if j==0 else -1]for _,x,_ in pending for j in orders]
        if not b:return
        y=predict(b,nets,mirror)
        examples+=len(b)*len(nets)*(4 if mirror else 1)
        for i,(k,x,v)in enumerate(pending):
            s=np.zeros((2,384,384),'f4')
            s[list(orders)]=y[i*len(orders):(i+1)*len(orders)]
            emit(k,s,v)
        pending.clear()
    for k in keys:
        x,v=cache.pop(k)if k in cache else take(k)
        if x is None:
            flush()
            emit(k,np.zeros((2,384,384),'f4'),v)
        else:
            pending.append((k,x,v))
            if len(pending)*len(orders)==2:flush()
    flush()
    return dict(plan=list(nets),orders=list(orders),covariance=stats,pilots=probes,mirror=mirror,
                measured=len(supported),inputs=len(keys),views=views,abstained=pilots is not None and len(orders)==2,
                forward_examples=examples+4*len(probes),pilot_seconds=cost,seconds=clock()-start)
def run(files,models,out,device,pilot_weights=None,window='whole',mirror=True):
    paths=ix.checkpoints(pilot_weights,ori.PILOT)if pilot_weights else {}
    probes=ix.engines(paths,device,False)if paths else None
    nets=ensemble(models,device)
    ensure(len(set(f.resolve()for f in files))==len(files),'Repeated tile path')
    tmp=outdir(out)
    def mask(i):
        with np.load(files[i],allow_pickle=False)as z:return z['valid']
    def load(i):
        with np.load(files[i],allow_pickle=False)as z:return z['ct'],z['valid']
    def write(i,s,v,m,av):
        p=tmp/f'{i:04}.npz'
        data=dict(scores=s,priority=s.max(0),valid=v,measured=m,available=av)
        np.savez(p,**data)
        with np.load(p,allow_pickle=False)as z:ensure(all(np.array_equal(z[k],a)for k,a in data.items()),'Readback mismatch')
        return dict(file=p.name,source=sha(files[i]),sha=sha(p))
    keys=list(range(len(files)))
    if window=='whole':result=chart(keys,load,mask,nets,write,probes,mirror=mirror)
    else:
        from flat14 import chart as flat
        result=flat(keys,load,mask,nets,write,probes,mirror,window,8 if torch.device(device).type=='cuda'else 2)
    result['window']=window
    result.update(directions=['as stored','reversed'],weight_hashes=SIGNED,pilot_hashes={k:sha(p)for k,p in paths.items()},
                  warning='Proposal only. A skipped order is unavailable. Use the paired run before interpretation.')
    save(tmp/'index.json',result)
    commit(tmp,out)
    return {k:v for k,v in result.items()if k!='views'}
