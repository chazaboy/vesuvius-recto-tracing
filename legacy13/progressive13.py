"""First complete the base queue. Then refine only eligible views before the deadline."""
import numpy as np
from fast12 import fast_views
from mask_normalize import normalize
from demand13 import active

def passes(reader,ct,valid,center=None):
    if ct.ndim!=3 or len(ct) not in (21,25) or ct.dtype!=np.uint8 or valid.dtype!=bool or valid.shape!=ct.shape[1:]:
        raise ValueError('native 21 or 25 plane uint8 stack with measured mask required')
    def once(a):
        norm=normalize(np.where(valid[None],np.maximum(a,1),np.uint8(0)))
        out=np.stack([reader.forward_normalized(norm),reader.forward_normalized(norm[::-1])])
        out[:,~valid]=0
        return out
    if center is None:
        if not valid.any():return np.zeros((2,*valid.shape),'f4')
        k=len(ct)//2
        return once(ct[k-8:k+9])
    if center.shape!=(2,*valid.shape) or not active(center,valid)[0]:raise ValueError('no eligible base')
    x=np.where(valid[None],np.maximum(ct,1),np.uint8(0))
    return np.mean([center if i==1 else once(a)for i,a in enumerate(fast_views(x,'D6_v2'))],axis=0,dtype='f4')

def scan(reader,items,load,commit,budget,clock):
    """Commit returns an immutable result handle. Only the returned index is current.
    load(item) returns two arrays and a content identifier. Never mix base and
    refinement from different source revisions. All timing includes commit.
    """
    if not 0<budget<1e5:raise ValueError('positive finite budget required')
    updates=[]; todo=[];selected={};start=clock()
    for phase in (0,1):
        for item in (items if phase==0 else todo):
            if clock()-start>=budget:break
            k=item if phase==0 else item[0]
            ct,valid,identity=load(k)
            if phase and identity!=item[2]:raise ValueError('source changed')
            outputs=passes(reader,ct,valid,item[1] if phase else None)
            if not phase and active(outputs,valid)[0]:todo.append((k,outputs,identity))
            handle=commit(k,outputs.max(0),phase)
            t=clock()-start
            updates.append(dict(id=k,phase=phase,seconds=t,in_time=t<=budget))
            if t<=budget:selected[k]=handle
    return selected,updates
