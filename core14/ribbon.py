"""Extend a single ordered row into a continuous CT surface.
Only four-point traces are consumed. Each such trace supplies two overlaps.
"""
import numpy as np
from scipy import ndimage as nd
from sheet import directions, trace
from rectify import densify
def unit(x):
    y=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(y,1.e-9)
def present(coords,ct,support):
    # Test all interpolation corners for the C=1 CT input; disallow synthetic
    # measurements in holes of a sparse Zarr read, including missing context.
    q=coords.reshape(-1,3)[:,::-1]
    a=np.floor(q.min(0)).astype(int)
    b=np.ceil(q.max(0)).astype(int)
    if (a<0).any() or (b>=ct.shape).any():return False
    if support is None:return True
    sl=tuple(slice(i//128,j//128+1)for i,j in zip(a,b))
    if support[sl].all():return True
    origin=np.floor(q).astype(int)
    lo=origin//128;hi=(origin+1)//128
    if not support[tuple(lo.T)].all():return False
    k=(lo!=hi).any(1)
    return all(support[tuple(np.where(t,hi[k],lo[k]).T)].all()for t in np.ndindex(2,2,2))
def unpack(points,rail):
    lengths=np.linalg.norm(np.diff(rail,axis=0),axis=-1)
    ix=np.r_[0,np.cumsum(np.ceil(lengths/2).astype(int))]
    if ix[-1]!=points.shape[1]-1:raise ValueError('Misregistered guide trace')
    pos=np.interp(np.arange(25),[0,8,16,24],ix)
    k=np.floor(pos).astype(int);j=np.ceil(pos).astype(int)
    y=points[:,k]+(pos-k)[None,:,None]*(points[:,j]-points[:,k])
    if np.nanmax(abs(y[12,::8]-rail))>.025:raise ValueError('Guide moved during tracing')
    return y
def strip(ct,anchor_line,solver,*,half=112,support=None):
    """Guide spacing approximately 16. Dense output spacing approximately 2.
    The output has a central row and grows out of both sides. Overlaps beyond
    4 voxels remain flagged. No access to an answer mesh or mask.
    """
    line=np.asarray(anchor_line,dtype=float)
    if line.ndim!=2 or line.shape[1:]!=(3,)or len(line)<4 or len(line)%2 or not np.isfinite(line).all():
        raise ValueError('Even number of finite ordered marks, at least four')
    if half<16 or half%16:raise ValueError('Use a half width divisible by 16')
    size=len(line)
    # Each block spans 24 output intervals, the next starts 16 later.
    starts=np.arange(0,size-3,2)
    cols=(size-1)*8+1
    middle=half//2
    output=np.full((2*middle+1,cols,3),np.nan)
    conflicts=np.zeros(output.shape[:2],dtype=bool)
    visits=np.zeros(output.shape[:2],dtype='u1')
    step=8
    weight=.01+np.minimum(np.arange(25),np.arange(24,-1,-1))
    count=0
    def solve(anchors,previous):
        nonlocal count
        slots=np.full((2,25,cols,3),np.nan)
        weights=np.zeros((2,25,cols))
        hint=None
        for j,start in enumerate(starts):
            mark=anchors[start:start+4]
            if not np.isfinite(mark).all():continue
            try:g,n=directions(ct,mark)
            except (ValueError,np.linalg.LinAlgError):continue
            u=unit(g[13,0]-g[12,0])
            context=np.stack([g+35*n,g-35*n])
            if not present(context,ct,None):continue
            if support is not None:
                # The normal ray can cross a missing interior chunk.
                a=context.min((0,1,2)).astype(int)//128
                b=context.max((0,1,2)).astype(int)//128
                sl=tuple(slice(i,jj+1)for i,jj in zip(a[::-1],b[::-1]))
                if not support[sl].all():
                    ray=densify(g)[...,None,:]+np.arange(-35,36)[:,None]*n
                    if not present(ray,ct,support):continue
            if previous is not None:
                motion=previous[start:start+4]
                finite=np.isfinite(motion).all(1)
                if not finite.any():continue
                forward=unit(motion[finite].mean(0))
                if abs(u@forward)<.35:continue
                flip=u@forward<0
            else:
                flip=(hint is not None and u@hint<0)
            if flip:u=-u
            hint=u
            z=solver(ct,mark)
            if not np.isfinite(z).any():continue
            count+=1
            y=unpack(z[::-1]if flip else z,mark)
            sel=np.s_[j%2,:,8*start:8*start+25]
            slots[sel]=y;weights[sel]=weight
        valid=np.isfinite(slots).all(-1)
        close=np.linalg.norm(slots[1]-slots[0],axis=-1)
        bad=(close>4.)&valid.all(0)
        alpha=weights*valid
        alpha[1,bad&(alpha[0]>=alpha[1])]=0
        alpha[0,bad&(alpha[0]<alpha[1])]=0
        total=alpha.sum(0)
        out=(np.nan_to_num(slots)*alpha[...,None]).sum(0)/np.maximum(1.e-9,total[...,None])
        out[total==0]=np.nan
        return out,bad,valid.sum(0)
    head,g0,t0=solve(line,None)
    output[middle]=head[12];conflicts[middle]=g0[12];visits[middle]=t0[12]
    for direction in (-1,1):
        position=0
        prev=line
        patch,flags,num=head,g0,t0
        while position<middle:
            take=np.arange(1,step+1)
            dest=middle+direction*(position+take)
            source=12+(take*direction if position==0 else take)
            output[dest]=patch[source];conflicts[dest]=flags[source];visits[dest]=num[source]
            position+=step
            if position>=middle:break
            anchors=output[middle+direction*position,::8].copy()
            motion=anchors-prev
            if not np.isfinite(anchors).all(-1).any():break
            patch,flags,num=solve(anchors,motion)
            prev=anchors
    return output,conflicts,visits,count
def run(ct,marks,model,*,half=112,support=None):
    return strip(ct,marks,lambda a,m:trace(a,m,model,cost=16.),half=half,support=support)
