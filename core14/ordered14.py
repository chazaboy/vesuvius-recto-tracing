"""Ordered 17-layer native mosaics. Estimate reliability from repeat coverage, without annotation input."""
from pathlib import Path
import numpy as np
from io14 import ensure,sha,save,commit,outdir
ORDER=('v3','argus','bhand','v4')

def plan(seconds,count):
    ensure(np.isfinite(seconds)and seconds>0 and count>=1,'A positive time estimate and number of crops are required')
    n=int(np.clip(np.floor((seconds/count-.014)/.026),1,4))
    return ORDER[:n]

def lookup(a,*,packed=False):
    # These native stacks use all intensities, including zero. They have no missing-value mask.
    ensure(a.shape==(17,384,384) and a.dtype==np.uint8,'Need native uint8 crops in the declared plane order')
    if packed:
        from PIL import Image
        h=np.asarray(Image.fromarray(a.reshape(17*384,384)).histogram(),dtype='i8')
    else:h=np.bincount(a.ravel(),minlength=256)
    ranks=(a.size-1)*np.array([.01,.5,.99])
    lo,hi=[h.cumsum().searchsorted(k,side='right')for k in (np.floor(ranks),np.ceil(ranks))]
    floor,mid,top=lo+(ranks%1)*(hi-lo)
    u=np.clip(np.arange(256,dtype='f8'),floor,top)-mid
    idx=np.argsort(abs(u))
    k=np.cumsum(h[idx]).searchsorted([(a.size-1)//2,a.size//2],side='right')
    scale=abs(u[idx[k]]).mean()*1.4826
    if scale<1.e-6:scale=float(a.std(dtype='f4'))or 1.
    bins=np.clip(np.arange(256,dtype='f4'),np.float32(floor),np.float32(top))
    bins=(bins-np.float32(mid))/np.float32(scale)
    return bins

def normalize_tile(a):
    bins=lookup(a)
    return np.stack([bins[p]for p in a])

def single_tile(data,nets,readers,packed=False):
    if not packed:
        t=normalize_tile(data)
        return [nets[m].run([t])[0]for m in readers]
    import torch
    with torch.inference_mode():
        raw=np.ascontiguousarray(data)
        if not raw.flags.writeable:raw=raw.copy()
        bins=lookup(raw,packed=True)
        ensure(np.isfinite(bins).all(),'Non-finite intensity conversion')
        device=nets[readers[0]].device
        # Preserve the original batch shape and the exact float32 lookup.
        # Only the byte tile and 256 entries cross the host/device boundary.
        idx=torch.from_numpy(raw).to(device).int().view(-1)
        t=torch.from_numpy(bins).to(device).index_select(0,idx).reshape(1,17,384,384)
        out=[]
        for m in readers:
            runner=nets[m]
            ensure(runner.device==device and hasattr(runner,'plans') and 1 in runner.plans,'Use single-tile CUDA graphs for every selected reader')
            graph,a,b,_=runner.plans[1]
            a.copy_(t)
            graph.replay()
            out.append(b[0])
        return torch.stack(out).cpu().numpy()

def weights(repeat,coherence):
    ensure(repeat.ndim==1 and repeat.shape==coherence.shape and len(repeat)>=1,'One pair of estimates per reader')
    ensure(np.isfinite(repeat).all()and np.isfinite(coherence).all(),'Non-finite reliability')
    # Keep a minority opinion even when another reader is more repeatable.
    s=np.clip(repeat,0.,1.)**2*np.clip(coherence,0.,1.)**2
    gain=.25+.75*s
    return gain/gain.sum()

def registration(h,w,tiles=None):
    if tiles is None:
        def offsets(n):return sorted(set(list(range(0,n-383,192))+[n-384]))
        tiles=[(i,j)for i in offsets(h)for j in offsets(w)]
    xy=np.asarray(tiles)
    ensure(xy.ndim==2 and xy.shape[1]==2 and len(xy)>0 and xy.dtype.kind in 'iu' and
          (xy>=0).all()and(xy<=np.asarray([h,w])-384).all()and len(np.unique(xy,axis=0))==len(xy),
          'Provide unique, fully supported 384 x 384 tile origins')
    return xy.tolist()

def render(ct,nets,readers,tiles=None,*,adapt=True,packed=False):
    ensure(ct.dtype==np.uint8 and ct.ndim==3 and ct.shape[0]==17 and min(ct.shape[1:])>=384,
           'Use a complete native uint8 stack of 17 planes in the correct depth order')
    ensure(0<len(readers)<=4 and len(set(readers))==len(readers) and set(readers)<=set(ORDER),'Unknown Reader plan')
    shape=ct.shape[1:]
    ensure(np.prod(shape)<=20_000_000,'Divide large grids into measured subregions')
    windows=registration(*shape,tiles)
    blend=np.hanning(384).astype('f4')
    taper=np.maximum(np.outer(blend,blend)/blend.max()**2,.001)
    s=np.zeros((len(readers),*shape),'f4')
    total=np.zeros(shape,'f4')
    stats=bool(adapt and len(readers)>1)
    moment=np.zeros_like(s)if stats else None
    coverage=np.zeros(shape,'u2')
    done=0
    for y,x in windows:
        roi=np.s_[y:y+384,x:x+384]
        data=ct[(slice(None),*roi)]
        if not data.any():continue
        for i,prediction in enumerate(single_tile(data,nets,readers,packed)):
            ensure(prediction.shape==(384,384)and np.isfinite(prediction).all()and prediction.min()>=0. and prediction.max()<=1.,'Bad Reader score')
            s[(i,*roi)]+=taper*prediction
            if stats:moment[(i,*roi)]+=taper*prediction**2
        total[roi]+=taper;coverage[roi]+=1
        done+=1
    ensure(done>0,'No measured native inputs')
    mask=total>0
    total[~mask]=1.
    s/=total
    joint=coverage>1
    count=int(joint.sum())
    w=np.full(len(s),1./len(s))
    summary=dict(readers=list(readers),requested=len(windows),tiles=done,observed=int(mask.sum()),
                 overlap=count,adaptive=bool(adapt),weights=w.tolist())
    if stats and count>100:
        # Fixed stride only for estimating agreement. Keep all pixels for blending.
        valid=joint[::3,::3]
        if valid.sum()>100:
            a=s[:,::3,::3][:,valid].astype('f8')
            b=moment[:,::3,::3][:,valid]/total[::3,::3][valid]
            scatter=np.maximum(0.,(b-a*a).mean(1))
            a-=a.mean(1,keepdims=True)
            cov=a@a.T/a.shape[1]
            var=np.maximum(0.,np.diag(cov))
            rep=var/np.maximum(1.e-8,var+scatter)
            corr=cov/np.sqrt(np.maximum(var[None]*var[:,None],1.e-12))
            coherent=(corr.sum(1)-corr.diagonal())/(len(s)-1)
            w=weights(rep,coherent)
            summary.update(weights=w.tolist(),repeat=rep.tolist(),coherence=coherent.tolist())
    q=np.zeros(shape,'f4')
    for i,a in enumerate(s):q+=np.float32(w[i])*a
    return np.rint(65535.*q.clip(0,1)).astype('u2'),mask,summary

def run(files,models,out,device,seconds,uniform,agreement=False):
    import torch
    from ink14 import engines,checkpoints
    def source(path):return np.load(path,mmap_mode='r',allow_pickle=False)
    count=sum(len(registration(*source(f).shape[1:]))for f in files)
    names=ORDER if uniform else plan(seconds,count)
    temp=outdir(out);rows=[]
    with torch.inference_mode():
        nets=engines(checkpoints(models,names),device,True)
        for j,p in enumerate(files):
            scores,valid,rec=render(source(p),nets,names,adapt=agreement,packed=device=='cuda')
            name=temp/f'{j:04}.npz'
            np.savez(name,scores=scores,valid=valid)
            with np.load(name,allow_pickle=False)as z:ensure(np.array_equal(scores,z['scores'])and np.array_equal(valid,z['valid']),'Score readback failed')
            rows.append(dict(rec,input=p.name,input_sha=sha(p),file=name.name,sha=sha(name)))
    meta=dict(algorithm='known-order',budget=seconds,readers=names,items=rows,packed=device=='cuda',
             note='Use only native, correctly ordered stacks. This does not identify the ink-bearing side or certify letters.')
    save(temp/'index.json',meta)
    commit(temp,out)
    return dict(completed=len(rows),readers=names,tiles=count)
