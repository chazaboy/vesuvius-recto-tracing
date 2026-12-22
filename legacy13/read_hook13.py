"""Overlap measured-only preprocessing with serial five-condition inference."""
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
import hashlib
import numpy as np
from inkrefresh.io import need
from inkrefresh.regions import native_profiles
from inkrefresh.core import starts
from mask_normalize import normalize


class AdjacentViews:
    """A deterministic predictor processing one or two 384-square sites at a time.

    The same patch can recur in the central, rotated and shuffled checks.
    The normalizer uses integer histograms and per-plane medians, so rotation
    of the same pixels commutes with normalization. Each model evaluation
    still sees its original batch and memory layout. One object per worker.
    """
    def __init__(self,predict,weight,capacity=16):
        need(weight.shape==(384,384) and np.isfinite(weight).all() and weight.min()>=0,
             'Expected the original blending map')
        need(type(capacity)==int and 0<=capacity<=64,'Choose 0 to 64 retained patches')
        self.predict=predict
        self.weight=weight.copy()
        self.capacity=capacity
        self.last={}

    def __call__(self,pixels,mask):
        from fast12 import fast_views
        from demand13 import active
        a=native_profiles(pixels,mask)
        measured=np.where(mask[None],np.maximum(pixels,1),np.uint8(0))
        variants=fast_views(measured,'D3o')
        assert np.array_equal(variants[1],a[2:19])
        out=[]
        saved=OrderedDict()
        count=dict(normalizations=0,hits=0,sites=0,batches=0)
        def patch(stack,y,x,turn):
            raw=stack[:,y:y+384,x:x+384]
            if turn:raw=np.rot90(raw,-1,(1,2))
            raw=np.ascontiguousarray(raw)
            key=hashlib.sha256(raw).digest()
            prior=saved.get(key)
            if prior is not None and np.array_equal(raw,prior[0]):
                count['hits']+=1
                saved.move_to_end(key)
                z=prior[1]
            else:
                z=normalize(raw)
                count['normalizations']+=1
                if self.capacity:
                    saved[key]=(raw,z)
                    if len(saved)>self.capacity:saved.popitem(last=False)
            return np.rot90(z,1,(1,2)).copy() if turn else z
        def prepare(stack,group,turn):
            return [patch(stack,y,x,turn) for y,x in group]
        with ThreadPoolExecutor(max_workers=1) as pool:
            for name,d,k in [('center',0,1),('minus',-1,0),('plus',1,2),('turn',0,1),('perm',0,1),('c2',0,4),('m2',-1,3),('p2',1,5)]:
                turn=name=='turn'
                use=np.rot90(mask) if turn else mask
                # Cubic resampling can clip an observed site to zero. Reserve zero
                # for missing sites as in the native 21-plane masked Reader path.
                if k>=3 and len(variants)==3:
                    fired,n,h=active(out[0],mask)
                    count.update(fired=int(fired),eligible=n,high=h)
                    if not fired:break
                    variants=fast_views(measured,'D6_v2')
                stack=np.where(mask[None],np.maximum(variants[k],1),np.uint8(0))
                if turn:stack=np.rot90(stack,1,(1,2))
                sites=[(y,x)for y in starts(use.shape[0],384,192)
                       for x in starts(use.shape[1],384,192)if use[y:y+384,x:x+384].any()]
                groups=[sites[k:k+2] for k in range(0,len(sites),2)]
                perm=np.random.default_rng(358).permutation(17) if name=='perm' else None
                den=np.zeros(use.shape,'f4')
                total=np.zeros((2,*use.shape),'f4')
                if groups:pending=pool.submit(prepare,stack,groups[0],turn)
                for k,group in enumerate(groups):
                    z=pending.result()
                    if k+1<len(groups):pending=pool.submit(prepare,stack,groups[k+1],turn)
                    for order in range(2):
                        inp=z if order else [p[::-1]for p in z]
                        if perm is not None:inp=[p[perm]for p in inp]
                        result=np.asarray(self.predict(inp))
                        need(result.shape==(len(group),384,384) and np.isfinite(result).all()
                             and result.min()>=0 and result.max()<=1,'Invalid model predictions')
                        count['batches']+=1
                        count['sites']+=len(group)
                        for (y,x),r in zip(group,result):
                            total[order,y:y+384,x:x+384]+=r*self.weight
                            if not order:den[y:y+384,x:x+384]+=self.weight
                valid=den>1.e-6
                need(valid[use].all(),'Incomplete input')
                maps=np.zeros_like(total,'u1')
                for k in range(2):
                    maps[k,valid]=(np.clip(total[k,valid]/den[valid],0,1)*255).astype('u1')
                out.append(np.rot90(maps,-1,(1,2)) if turn else maps)
        fields=np.stack(out[:5])
        if len(out)==8:fields[:3]=((fields[:3].astype('u2')+np.stack(out[5:]).astype('u2'))//2).astype('u1')
        fields[:,:,~mask]=0
        self.last=count
        return fields





def predict(arm,pixels,mask,five):
    if arm!='rc13':raise ValueError(arm)
    routine=AdjacentViews(five.predict,five.weight,five.capacity)
    result=routine(pixels,mask)
    five.last=routine.last
    return result,routine.last
