"""Localized updates on a fixed UV chart. Published arrays never alias writable pages."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import hashlib
import time
import numpy as np
from .io import need
from .core import crop, dependencies, geometry, sample, starts


def _freeze(*arrays):
    for a in arrays:a.flags.writeable=False
    return arrays


def _overlap(a,b):
    y,x,h,w=a; j,i,v,u=b
    y0,x0=max(y,j),max(x,i)
    y1,x1=min(y+h,j+v),min(x+w,i+u)
    if y1<=y0 or x1<=x0:return None
    return (np.s_[y0-y:y1-y,x0-x:x1-x],np.s_[y0-j:y1-j,x0-i:x1-i])


def _normal(stack):
    """Exactly match frozen_reader.robust, including its zero-MAD reduction."""
    from reader.frozen_reader import robust
    counts=np.bincount(stack.reshape(-1),minlength=256)
    dist=np.cumsum(counts)
    def q(p):
        r=(stack.size-1)*p
        i,j=dist.searchsorted([int(r),int(np.ceil(r))],side='right')
        return i+(j-i)*(r-int(r))
    med=q(.5)
    deviation=np.abs(np.arange(256)-med)
    order=deviation.argsort()
    idx=np.cumsum(counts[order]).searchsorted([(stack.size-1)//2,stack.size//2],side='right')
    scale=float(1.4826*deviation[order[idx]].mean())
    if not scale:return robust(stack)
    lut=np.clip(np.arange(256,dtype='f4'),float(q(.01)),float(q(.99)))
    lut=(lut-med).astype('f4')/scale
    return lut[stack]


class _Bricks:
    def __init__(self,volume):
        self.volume=volume
        self.shape=volume.shape
        self.guard=Lock()

    def read_zyx(self,lo,hi):
        # The Volume LRU and its provenance ledger are single-writer.
        with self.guard:return self.volume.read_zyx(lo,hi)


class ContinuousSession:
    """FP32 or CT-only. Same fixed View and immutable reader contract as Session.

    Pages store independent slices of a single chart. The model windows are
    still defined on the complete UV raster, never restarted at page borders.
    """
    def __init__(self,volume,view,reader=None,window=384,stride=192,block=96,reverse=False,
                 allow_partial=False,*,workers=4,cache_mib=384):
        need(type(block)==int and 1<=block<=512 and type(workers)==int and 1<=workers<=16,
             'Invalid page size or worker count')
        need(type(cache_mib)==int and cache_mib>=0,'Invalid cache size')
        self.volume,self.view,self.reader=volume,view,reader
        self.partial,self.reverse=allow_partial,reverse
        self.block,self.workers,self.window=block,workers,window
        self.grid=self.mesh_shape=None
        self.predictions={}
        self._limit=cache_mib<<20
        self._history=OrderedDict()
        self._bytes=0
        self._pages={}
        self._dense={}
        self._maps={}
        self._lock=Lock()
        self._shapes={(y,x):(y,x,min(block,view.height-y),min(block,view.width-x))
            for y in range(0,view.height,block) for x in range(0,view.width,block)}
        self.windows=[]
        self._to_page=[]
        self._to_model={p:[]for p in self._shapes}
        if reader is not None:
            for y in starts(view.height,window,stride):
                for x in starts(view.width,window,stride):
                    idx=len(self.windows)
                    self.windows.append(np.s_[y:y+window,x:x+window])
                    parts=[]
                    for j in range(y//block*block,y+window,block):
                        for i in range(x//block*block,x+window,block):
                            loc,dst=_overlap(self._shapes[j,i],(y,x,window,window))
                            parts.append(((j,i),loc,dst))
                            self._to_model[j,i].append((idx,loc,dst))
                    self._to_page.append(parts)
            weight=np.hanning(window+2)[1:-1]
            self.weight=weight[:,None]*weight

    def _image(self,key):
        if self.grid is None:return None
        if key in self._dense:return self._dense[key]
        source=self._pages if key<2 else self._maps
        if not source:return None
        v=self.view
        shape=(v.height,v.width)
        if key==0:shape=(len(v.depths),*shape)
        dst=np.empty(shape,('u1','?','f4','?')[key])
        for p,(_,_,h,w) in self._shapes.items():
            y,x=p
            dst[...,y:y+h,x:x+w]=source[p][key%2]
        dst.flags.writeable=False
        self._dense[key]=dst
        return dst

    slab=property(lambda s:s._image(0))
    valid=property(lambda s:s._image(1))
    ink=property(lambda s:s._image(2))
    ink_valid=property(lambda s:s._image(3))

    def blocks(self):
        """Yield (y,x), immutable (slab,valid) and optional (scores,coverage)."""
        for p,page in self._pages.items():yield p,page,self._maps.get(p)

    def _blend(self,key,pred):
        h,w=self._shapes[key][-2:]
        sums=np.zeros((h,w),'f8')
        den=np.zeros_like(sums)
        for idx,loc,dst in self._to_model[key]:
            if idx in pred:
                wt=self.weight[dst]
                sums[loc]+=pred[idx][dst]*wt
                den[loc]+=wt
        valid=den>0
        np.divide(sums,den,out=sums,where=valid)
        return _freeze(sums.astype('f4'),valid)

    def update(self,mesh,*,full=False,coarse=False,resample_all=False,reuse_box=False):
        need(self._lock.acquire(False),'Concurrent revision on this chart')
        try:return self._update(mesh,full,coarse,resample_all,reuse_box)
        finally:self._lock.release()

    def _update(self,mesh,full,coarse,resample_all,reuse_box):
        t=time.perf_counter()
        v=self.view
        g,left,top=crop(mesh,v)
        first=self.grid is None
        need(first or self.mesh_shape==mesh.shape,'Chart dimensions changed')
        changed=np.ones(g.shape[:2],bool) if first else np.any(self.grid!=g,axis=2)
        all_pixels=first or full or resample_all
        dirty=None if all_pixels else dependencies(v,changed,left,top)
        if not all_pixels and coarse and dirty.any():
            j,i=np.nonzero(dirty)
            dirty[j.min():j.max()+1,i.min():i.max()+1]=True
        rays=v.width*v.height if all_pixels else int(dirty.sum())
        stat=dict(knots=int(changed.sum()),rays=rays,samples=0,bytes_changed=0,
                  windows=len(self.windows),forwards=0,eligible=len(self.predictions),
                  pages=len(self._shapes),sampled_pages=0,reblended=0,history_hits=0,cache_bytes=self._bytes)
        if not rays:
            self.grid=g
            return stat
        depths=v.depths
        bricks=_Bricks(self.volume)
        pages=self._pages.copy()
        queue=set()
        def render(task):
            p,how=task
            y,x,h,w=self._shapes[p]
            if first:
                a=np.zeros((len(depths),h,w),'u1')
                b=np.zeros((h,w),bool)
            else:
                a,b=(z.copy()for z in self._pages[p])
            if how is None:j,i=np.indices((h,w)).reshape(2,-1)
            else:j,i=np.nonzero(how)
            pos,n,ok=geometry(g,v,left,top,i+x,j+y)
            b[j,i]=ok
            a[:,j[~ok],i[~ok]]=0
            if ok.any():a[:,j[ok],i[ok]]=sample(bricks,pos[ok],n[ok],depths)
            if first:return p,_freeze(a,b),int(ok.sum()),a.size,None
            old,valid=self._pages[p]
            diff=a!=old
            return p,_freeze(a,b),int(ok.sum()),int(diff.sum()),diff.any(0)|(valid!=b)
        jobs=[]
        for p,(y,x,h,w) in self._shapes.items():
            m=None if all_pixels else dirty[y:y+h,x:x+w]
            if m is None or m.any():jobs.append((p,m))
        stat['sampled_pages']=len(jobs)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for p,ab,used,delta,diff in pool.map(render,jobs):
                stat['samples']+=used*len(depths)
                stat['bytes_changed']+=delta
                if self.reader is not None:
                    need(self.partial or ab[1].all(),'Incomplete derivative halo or mesh hole')
                if diff is not None and not diff.any() and not full and not coarse:continue
                pages[p]=ab
                for idx,loc,dst in self._to_model[p]:
                    if full or first or (coarse and not reuse_box) or diff[loc].any():queue.add(idx)
        middle=time.perf_counter()
        stat['ct_s']=middle-t
        pred=self.predictions.copy()
        history=self._history.copy()
        cost=self._bytes
        maps=self._maps.copy()
        rebuild=set(self._shapes) if first and self.reader is not None else set()
        edge=self.window
        fast=(self.reader is not None and type(self.reader).__module__=='reader.frozen_reader'
              and type(self.reader).__name__=='ReaderV3' and len(depths)==17 and edge%32==0 and edge>=64)
        def prepare(idx):
            parts=self._to_page[idx]
            if self.partial and any(not pages[p][1][loc].all() for p,loc,dst in parts):return None
            a=np.empty((len(depths),edge,edge),'u1')
            for p,loc,dst in parts:a[(slice(None),*dst)]=pages[p][0][(slice(None),*loc)]
            if self.reverse:a=a[::-1].copy()
            if self._limit:
                raw=a.tobytes()
                k=idx,hashlib.sha256(raw).digest()
                old=self._history.get(k)
                if not full and old is not None and old[0]==raw:return k,raw,None,old[1]
            else:k=raw=None
            return k,raw,_normal(a) if fast else a,None
        idxs=sorted(queue)
        with ThreadPoolExecutor(max_workers=1) as pool:
            if idxs:pending=pool.submit(prepare,idxs[0])
            for j,idx in enumerate(idxs):
                batch=pending.result()
                if j+1<len(idxs):pending=pool.submit(prepare,idxs[j+1])
                if batch is None:
                    if idx not in pred:continue
                    del pred[idx]
                else:
                    k,raw,tile,result=batch
                    if result is None:
                        output=np.asarray(self.reader.forward_normalized(tile) if fast else self.reader(tile))
                        need(output.shape==(edge,edge) and output.dtype.kind in 'fiub'
                             and np.isfinite(output).all() and np.max(np.abs(output.astype('f8')))<=np.finfo('f4').max,
                             'Invalid reader output')
                        result=output.astype('f4',copy=True)
                        result.flags.writeable=False
                        stat['forwards']+=1
                    else:stat['history_hits']+=1
                    if k is not None:
                        size=len(raw)+result.nbytes
                        if size<=self._limit:
                            if k in history:cost-=history.pop(k)[2]
                            while cost+size>self._limit:cost-=history.popitem(last=False)[1][2]
                            history[k]=raw,result,size
                            cost+=size
                    pred[idx]=result
                rebuild.update(p for p,_,_ in self._to_page[idx])
        after=time.perf_counter()
        for p in sorted(rebuild):maps[p]=self._blend(p,pred)
        stat.update(reblended=len(rebuild),eligible=len(pred),cache_bytes=cost,
                    reader_s=after-middle,blend_s=time.perf_counter()-after)
        dense=self._dense.copy()
        if queue or full or first or any(pages[k] is not self._pages[k]for k,_ in jobs):
            dense.pop(0,None);dense.pop(1,None)
        if rebuild:dense.pop(2,None);dense.pop(3,None)
        self._pages,self._maps,self._dense=pages,maps,dense
        self.grid,self.mesh_shape,self.predictions=g,mesh.shape,pred
        self._history,self._bytes=history,cost
        return stat
