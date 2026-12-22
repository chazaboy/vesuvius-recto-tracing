"""Exact high-score queries for a frozen four-Reader arithmetic mean.
Only a threshold query is answered. Unevaluated orders are explicitly marked.
"""
import numpy as np
from choice14 import NAMES
def screen(rows,run,cutoff=.8,*,always=False):
    """Each row is a normalized tile and its mask. The backend must act on items independently.
    Keep the batch size at two even if one order is missing. No masked mean is used.
    """
    if not (0.<cutoff<=1.) or not 0<len(rows)<=16:raise ValueError('Check cutoff and batch size')
    for a,m in rows:
        if m.shape!=(384,384)or m.dtype!=bool:raise ValueError('Expected a registered boolean mask')
        if m.any()and(a is None or a.shape!=(17,384,384)or a.dtype!=np.float32 or not np.isfinite(a).all()):raise ValueError('Invalid normalized input')
    order=('v4','bhand','v3','argus')if cutoff>=.9 else ('v3','v4','bhand','argus')if cutoff>=.8 else NAMES
    size=len(rows)
    measured=np.zeros((size,4,2),bool)
    values=np.zeros((size,4,2,384,384),'f4')
    acc=np.zeros((size,2,384,384),'f4')
    bound=np.zeros((size,2),'f8')
    active=[(i,j)for i,(_,m) in enumerate(rows)if m.any()for j in (0,1)]
    billed=0
    for step,k in enumerate(order):
        if not active:break
        ix=NAMES.index(k)
        left=[]
        for t in range(0,len(active),2):
            ids=active[t:t+2]
            batch=[rows[i][0]if j==0 else rows[i][0][::-1]for i,j in ids]
            if len(batch)==1:batch.append(batch[0])
            y=run(k,batch)
            billed+=2
            if y.shape!=(2,384,384)or y.dtype!=np.float32 or not np.isfinite(y).all()or y.min()<0. or y.max()>1.:raise ValueError('Expected two finite probability fields in [0, 1]')
            for (i,j),p in zip(ids,y):
                values[i,ix,j]=p;measured[i,ix,j]=True
                acc[i,j]+=p
                if step<3:
                    # At most three additions and one comparison. The upward guard
                    # exceeds the fp32 rounding error even if the final order changes.
                    bound[i,j]=min(1.,(float(np.max(acc[i,j],where=rows[i][1],initial=0.))+3-step)*.25+2.e-6)
                    if always or bound[i,j]>=cutoff:left.append((i,j))
        active=left
    results=[]
    for i,(_,m) in enumerate(rows):
        exact=measured[i].all(0)
        z=values[i].sum(0,dtype=np.float32)*.25
        z[:,~m]=0.
        bound[i,exact]=z[exact].max((1,2))
        if not np.all(bound[i,~exact]<cutoff):raise ArithmeticError('Unresolved order cannot be excluded')
        take=exact[:,None,None]&(z>=cutoff)&m
        indices=np.flatnonzero(take).astype('i4')
        results.append(dict(index=indices,probability=z.ravel()[indices],upper=bound[i].copy(),measured=measured[i].copy(),exact=exact,valid=m))
    return results,billed
def files_cmd(files,weights,out,device,cutoff,batch_size):
    from io14 import ensure,sha,save,outdir,commit
    from ink14 import engines,checkpoints,measured
    from pathlib import Path
    ensure(0.<cutoff<=1 and len(files)>0 and 1<=batch_size<=16,'Check cutoff, batch and source tiles')
    paths=checkpoints(weights,NAMES)
    pool=engines(paths,device,device=='cuda')
    # In the reference path, two independent orders of one scan share a batch.
    # On CPU retain that exact composition in case a backend is batch dependent.
    if device=='cpu':batch_size=1
    temp=outdir(out)
    entries=[];total=0;charged=0
    for pos in range(0,len(files),batch_size):
        tiles=files[pos:pos+batch_size]
        samples=[];inputs=[]
        for src in tiles:
            h=sha(src)
            with np.load(src,allow_pickle=False)as t:x,v=t['ct'],t['valid']
            ensure(sha(src)==h,'An input tile changed')
            samples.append((measured(x,v),v));inputs.append(h)
        result,count=screen(samples,lambda k,b:pool[k].run(b),cutoff)
        charged+=count
        for j,pack in enumerate(result):
            f=temp/f'{pos+j:04}.npz'
            np.savez(f,**pack)
            with np.load(f,allow_pickle=False)as z:ensure(all(np.array_equal(z[k],v)for k,v in pack.items()),'Readback mismatch')
            total+=len(pack['index'])
            entries.append(dict(source=Path(tiles[j]).name,sha256=inputs[j],name=f.name,digest=sha(f),points=len(pack['index']),upper=pack['upper'].tolist(),
                                complete=pack['exact'].tolist(),calls=int(pack['measured'].sum())))
    note=dict(command='screen',cutoff=cutoff,models=list(NAMES),orders=['ascending','descending'],shape=[2,384,384],billable=charged,
       model_hashes={k:sha(f)for k,f in paths.items()},device=device,batch=batch_size,entries=entries,
       warning='Threshold query only. A skipped direction has an upper bound, not a measured full score. Use rank --full to inspect controls.')
    save(temp/'screen.json',note);commit(temp,out)
    return dict(points=total,tiles=len(entries),evaluations=charged,cutoff=cutoff)
