"""Compare short alternatives in a native 7.91 um scan. Never merge a proposal into the source."""
from pathlib import Path
import numpy as np
import torch
import link_model as link
import tighten
HERE=Path(__file__).resolve().parent
def models(device,first=None,second=None):
    return link.read(first or HERE/'link-10000.npz',device),tighten.load_local(second or HERE/'focus-8000.npz',device)
@torch.inference_mode()
def infer(ct,pairs,net):
    if ct.dtype!=np.uint8 or ct.ndim!=3 or min(ct.shape)<2:raise ValueError('Expected uint8 ZYX')
    pairs=np.asarray(pairs,dtype=np.float64)
    if len(pairs)==0 or pairs.shape!=(len(pairs),2,3)or not np.isfinite(pairs).all():raise ValueError('Expected finite B,2,3 pairs')
    if pairs.min()<0 or (pairs>np.asarray(ct.shape[::-1])-1).any():raise ValueError('Endpoint outside CT')
    dist=np.linalg.norm(pairs[:,0]-pairs[:,1],axis=1)
    if not ((dist>=32.)&(dist<=154.)).all():raise ValueError('Two clicks must be 32 to 154 native voxels apart')
    a=link.image_tensor(ct,next(net[0].parameters()).device)
    base,k,u=link.predict(a,net[0],pairs,4,1.)
    end,s,v=tighten.refine(a,net[1],base,4,1.)
    out={}
    for name,val,assoc,spread in [('coarse',base,k,u),('selected',end,(s+k)*.5,v)]:
        if not all(np.isfinite(w).all()for w in (val,assoc,spread)):raise ValueError('Nonfinite inference')
        outside=((val<0)|(val>np.asarray(ct.shape[::-1])-1)).any((1,2))
        val=np.clip(val.astype(float),0,np.asarray(ct.shape[::-1])-1)
        val[:,[0,-1]]=pairs
        out[name]=val
        out[name+'_score']=assoc
        out[name+'_spread']=spread
        out[name+'_clipped']=outside
    return out
