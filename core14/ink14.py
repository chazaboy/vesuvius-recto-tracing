"""Frozen Reader pools and proposal scores. Uses only verified local checkpoints."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from io14 import ensure,sha,save,commit,outdir,read
from mask_normalize import normalize
from faster import Engine
from accel14 import Graph
from routing14 import schedule,combine,NAMES
class Reader:
    def __init__(self,name,path,device):
        expected={'v3':'ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a',
          'v4':'d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb',
          'bhand':'9abc43e04af97b1f575efd49cdf66230755f10f3b99618a3ef598a958cb743cc',
          'argus':'2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3'}
        ensure(name in expected and sha(path)==expected[name],'Unexpected checkpoint for '+name)
        raw=torch.load(path,map_location='cpu',weights_only=True,mmap=True)['model']
        self.device=torch.device(device)
        self.w={k:v.to(self.device)for k,v in raw.items()if '.all_modules.'not in k}
        ensure(len(self.w)==264 and sum(x.numel()for x in self.w.values())==34546498,'Unexpected Reader parameters')
def checkpoints(weights,plan):
    root=Path(weights)
    if root.is_dir():return {k:root/(k+'.pth') for k in plan}
    pairs=read(root)
    ensure(isinstance(pairs,dict)and all(k in pairs and isinstance(pairs[k],str) for k in plan),'The JSON file must map each selected model name to its path')
    return {k:root.parent/pairs[k]for k in plan}
def engines(paths,device,graph):
    backends={}
    for k,p in paths.items():
        engine=Engine(Reader(k,p,device),'fp16'if device=='cuda'else'fp32',4)
        if graph and device=='cuda':
            engine=Graph(engine)
            for batch in [1,2]:engine.capture(batch)
        backends[k]=engine
    return backends
def measured(x,v):
    ensure(x.dtype==np.uint8 and x.shape==(21,384,384)and v.shape==(384,384)and v.dtype==bool,'Expected 21 measured native planes and their boolean mask')
    if not v.any():return None
    return normalize(np.where(v[None],np.maximum(x[2:19],1),np.uint8(0)))
def inference(view,mask,nets,plan,policy='default'):
    return combine(measured(view,mask),mask,lambda k,z:nets[k].run(z),plan,policy)
def evidence(engine,x,v):
    """Measure all selected depth perturbations, two orders and four spatial flips. Order zero is reversed."""
    if not v.any():return np.zeros((5,2,384,384),'u1')
    ensure(x.shape==(21,384,384)and x.dtype==np.uint8,'Use a 384 x 384 x 21 native input in ZYX order')
    permutation=np.random.default_rng(358).permutation(17)
    results=[]
    for depth,rotate,shuffle in [(0,False,False),(-1,True,False),(1,True,False),(0,True,False),(0,False,True)]:
        a=normalize(np.where(v[None],np.maximum(x[2+depth:19+depth],1),np.uint8(0)))
        if rotate:a=np.rot90(a,1,(1,2))
        both=np.stack([a[::-1],a])
        if shuffle:both=both[:,permutation]
        def four():
            for axes in [(),(2,),(3,),(2,3)]:
                p=engine.run(np.flip(both,axes))
                yield np.flip(p,tuple(k-1 for k in axes))
        result=sum(four())*.25
        if rotate:result=np.rot90(result,-1,(1,2))
        results.append((result.clip(0.,1.)*255).astype('u1'))
    fields=np.stack(results)
    fields[:,:,~v]=0
    return fields
def strict(fields,v):
    ensure(fields.shape==(5,2,*v.shape),'All five checks in both orders are required')
    return v&(fields[:4].min(0)>=128)&(fields[:4].max(0)[::-1]<128)&(fields[4]<128)
@torch.inference_mode()
def rank(files,weights,dest,device,seconds,full,simple):
    # Schedule estimates can be transferred or recalibrated by supplying a new per-view cost.
    ensure(len(files)>0,'Provide at least one tile')
    def open_data(f):
        with np.load(f,allow_pickle=False)as z:return z['ct'],z['valid']
    n=sum(bool(open_data(p)[1].any()) for p in files)
    plan=('v3',)if simple else NAMES if full else schedule(seconds,max(n,1))
    paths=checkpoints(weights,plan)
    nets=engines(paths,device,True)
    out=outdir(dest);rows=[]
    for i,f in enumerate(files):
        x,v=open_data(f)
        z,calls=inference(x,v,nets,plan,'both'if full else'default')
        p=out/f'{i:04}.npz'
        np.savez(p,scores=z,measured=calls,valid=v)
        with np.load(p)as u:ensure(np.array_equal(u['scores'],z),'Score readback mismatch')
        rows.append(dict(file=p.name,input=Path(f).name,input_hash=sha(f),digest=sha(p),orders=calls.astype(int).tolist()))
    info=dict(methods=NAMES,used=plan,weight_hashes={k:sha(p)for k,p in paths.items()},seconds_estimate=seconds,
              orders=['ascending','descending'],items=rows,warning='Scores are proposals only. Missing model directions are unmeasured.')
    save(out/'index.json',info);commit(out,dest)
    return dict(outputs=len(rows),models=list(plan),measured=n)
