"""Progressive selection on one material. Preserve full coverage before adding any Reader."""
from pathlib import Path
import time
import numpy as np
from io14 import ensure,read,save,outdir,sha,commit
from ordered14 import ORDER,lookup,registration,normalize_tile
KNOWN=('argus','v3','bhand','v4')
now=time.perf_counter

def decide(rows,priority):
    if not priority:return rows
    def uncertain(row):
        a=row['prob']
        p=sum(a.values())*(1./len(a))
        if row['valid']is not None:p=p[:,row['valid']]
        return -float((p*(1.-p)).mean())
    return sorted(rows,key=uncertain)

def prepare(a,valid,nets,compact):
    import torch
    cpu=nets['v3'].device.type!='cuda'
    if valid is None and not cpu:
        if not a.any():return
        b=np.ascontiguousarray(a)
        if not b.flags.writeable:b=b.copy()
        dev=nets['v3'].device
        k=torch.from_numpy(lookup(b,packed=True)).to(dev)
        t=torch.from_numpy(b).to(dev)
        return (k,t) if compact else k.index_select(0,t.int().view(-1)).reshape(1,*b.shape)
    if valid is not None:
        from ink14 import measured
        t=measured(a,valid)
        if t is None:return
        p=np.stack([t,t[::-1]])
    else:
        if not a.any():return
        p=normalize_tile(a)[None]
    return p if cpu or compact else torch.from_numpy(p).to(nets['v3'].device)

def run_once(encoded,reader):
    import torch
    if isinstance(encoded,tuple):
        k,t=encoded
        encoded=k.index_select(0,t.int().view(-1)).reshape(1,*t.shape)
    if isinstance(encoded,np.ndarray):
        out=reader.run(list(encoded))
    else:
        ensure(hasattr(reader,'plans')and len(encoded)in reader.plans,'Provide captured single and paired Reader graphs')
        g,x,y,_=reader.plans[len(encoded)]
        x.copy_(encoded)
        g.replay()
        out=y.cpu().numpy()
    ensure(out.shape==(len(encoded),384,384) and np.isfinite(out).all() and float(out.min())>=0. and float(out.max())<=1.,'Invalid probability field')
    return out

def merge_ordered(shape,rows):
    # Sum each model separately on complete passes. A partial pass uses available tile means.
    small=min(len(r['prob'])for r in rows)
    big=max(len(r['prob'])for r in rows)
    subset=[m for m in ORDER if m in rows[0]['prob']]if small==big else []
    blend=np.hanning(384).astype('f4')
    taper=np.maximum(np.outer(blend,blend)/blend.max()**2,.001)
    s=np.zeros((max(1,len(subset)),*shape),'f4')
    total=np.zeros(shape,'f4')
    for r in rows:
        a=r['prob']
        y,x=r['tile']
        roi=np.s_[y:y+384,x:x+384]
        if subset:
            for i,m in enumerate(subset):s[(i,*roi)]+=taper*a[m][0]
        else:
            p=sum(a[m][0]for m in ORDER if m in a)/np.float32(len(a))
            s[(0,*roi)]+=taper*p
        total[roi]+=taper
    mask=total>0
    total[~mask]=1.
    s/=total
    q=np.zeros(shape,'f4')
    for a in s:q+=np.float32(1./len(s))*a
    return np.rint(65535.*q.clip(0,1)).astype('u2'),mask

def pair_map(v,rows):
    from routing14 import NAMES
    measured=np.zeros((4,2),bool)
    score=np.zeros((2,384,384),'f4')
    if rows:
        ensure(len(rows)==1,'One measurement stack per position')
        a=rows[0]['prob']
        for i,m in enumerate(NAMES):
            if m in a:
                measured[i]=True
                score+=a[m]
        score/=np.float32(len(a))
        score[:,~v]=0.
    return score,measured

def progress(keys,load,nets,write,seconds,known,*,priority=True,start=None,passes=4,deadline=True,clock=now):
    """load(id) returns (CT, origin list or mask). write(id, scores, valid, measurements) reopens the output.
    Model preparation is external. All latencies inside this function count against the warm budget.
    """
    import torch
    ensure(0<len(keys)<=512 and len(set(keys))==len(keys),'Choose a bounded list of distinct input IDs')
    ensure(np.isfinite(seconds)and seconds>0 and 1<=passes<=4,'A positive time and 1 to 4 passes are required')
    start=clock() if start is None else start
    plan=KNOWN if known else ORDER
    ensure(all(k in nets for k in plan),'All four Readers are required')
    dev=nets['v3'].device
    rows=[];book={};totalpix=0;active=0
    # Limit device and host buffers. The compressed path reuses exact LUTs.
    spare=max(0,torch.cuda.mem_get_info(dev)[0]-2*1024**3)if dev.type=='cuda'else 0
    spare=min(spare,4096*1024**2)
    with torch.inference_mode():
        for key in keys:
            a,info=load(key)
            ensure(a.dtype==np.uint8 and a.ndim==3,'Expected native uint8 data')
            if known:
                ensure(a.shape[0]==17 and min(a.shape[1:])>=384,'Expected an ordered stack of 17 planes')
                tiles=registration(*a.shape[1:],info)
                valid=None
            else:
                ensure(a.shape==(21,384,384)and info.dtype==bool and info.shape==(384,384),'Expected a native measurement and mask')
                tiles=[(0,0)];valid=info
            totalpix+=int(np.prod(a.shape[1:]))
            active+=len(tiles)
            ensure(totalpix<=28_000_000 and active*(1 if known else 2)<=448,'Use smaller groups for progressive inference')
            group=book[key]=dict(shape=a.shape[1:],valid=valid,requested=len(tiles),rows=[])
            for y,x in tiles:
                size=(1 if known else 2)*17*384*384
                compact=spare<4*size
                crop=a[:,y:y+384,x:x+384]
                z=prepare(crop,valid,nets,compact)
                if z is None:continue
                if dev.type=='cuda':spare-=size if compact else 4*size
                row=dict(key=key,tile=(y,x),valid=valid,ct=z,prob={})
                rows.append(row);group['rows'].append(row)
                row['prob'][plan[0]]=run_once(z,nets[plan[0]])
            if known:ensure(group['rows'],'No measured native inputs')
            del a
        first=clock()-start
        # Reserve time for native merge, file output and readback. Never cut a prediction in half.
        reserve=.085+(.061*totalpix/1e6+.0013*len(rows)if known else .008*len(keys))
        step=first/max(1,len(rows));counts=[len(rows)]
        stamp=[]
        for m in plan[1:passes]:
            if not rows or (deadline and clock()-start+reserve+step>=seconds):break
            n=0
            for r in decide(rows,priority):
                if deadline and clock()-start+reserve+step>=seconds:break
                t=clock()
                r['prob'][m]=run_once(r['ct'],nets[m])
                step=.85*step+.15*(clock()-t)
                n+=1
            counts.append(n)
            stamp.append(clock()-start)
            if n<len(rows):break
    for r in rows:del r['ct']
    prep=clock()-start
    results=[]
    for k in keys:
        v=book[k]['valid'];rr=book[k]['rows']
        if known:
            s,v=merge_ordered(book[k]['shape'],rr)
            calls=np.asarray([[*r['tile'],len(r['prob'])]for r in rr],dtype='i4')
        else:s,calls=pair_map(v,rr)
        receipt=write(k,s,v,calls)
        results.append(dict(id=k,completed=clock()-start,requested=book[k]['requested'],measured=len(rr),
                        passes=[sum(m in r['prob']for r in rr)for m in plan],receipt=receipt))
    elapsed=clock()-start
    return dict(seconds=elapsed,limit=seconds,on_time=elapsed<=seconds,measured=len(rows),passes=counts,
                plan=list(plan),inputs=len(keys),first=first,stamp=stamp,reserve=reserve,io=elapsed-prep,
                priority=bool(priority),known_order=bool(known),views=results)

def run(files,weights,out,device,seconds,known):
    from ink14 import engines,checkpoints
    paths=checkpoints(weights,ORDER)
    nets=engines(paths,device,True)
    root=outdir(out)
    ids=list(range(len(files)))
    sources=[]
    def load(i):
        f=Path(files[i])
        sources.append(dict(file=f.name,digest=sha(f)))
        if known:return np.load(f,allow_pickle=False,mmap_mode='r'),None
        with np.load(f,allow_pickle=False)as z:return z['ct'],z['valid']
    def save_view(i,scores,valid,calls):
        p=root/f'{i:04}.npz'
        np.savez(p,scores=scores,valid=valid,measured=calls)
        with np.load(p,allow_pickle=False)as z:
            ensure(all(np.array_equal(z[k],a)for k,a in [('scores',scores),('valid',valid),('measured',calls)]),'Map readback failed')
        return dict(file=p.name,sha=sha(p))
    meta=progress(ids,load,nets,save_view,seconds,known)
    meta.update(sources=sources,warning='Planning limit, not a timeout. Proposals only. Counts are tile origin row, column, number of Readers for known order. Otherwise model x order.',
                weights={k:sha(v)for k,v in paths.items()})
    save(root/'index.json',meta);commit(root,out)
    return {k:meta[k]for k in ('seconds','limit','on_time','measured','passes','plan')}
