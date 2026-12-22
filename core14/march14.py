"""Keep a long advancing line sampled at nearly uniform arc intervals.
This additional path is for exploration on larger sheets, separate from four-mark tracing.
"""
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline
from scipy.fft import dct,idct
import front14 as core
from front14 import norm,unit,smooth
def arclength(points):
    lengths=np.maximum(norm(np.diff(points,axis=1)),.01)
    return np.cumsum(np.pad(lengths,((0,0),(1,0))),axis=1)
def resample(q,ref):
    # Move tangentially on the measured front, never interpolate between separate sheets.
    length=arclength(q)
    w=q.shape[1]
    sample=2.*np.arange(w)[None]
    delta=sample-length
    freq=np.arange(w)*np.pi/w
    # Solve one penalized least-squares problem on the chain. Long-wave
    # stretch is allowed and very short-wave column crossings are discouraged.
    shift=delta-idct(dct(delta,type=2,norm='ortho')/(1.+384.*(1.-np.cos(freq))),type=2,norm='ortho')
    cap=np.arange(1,9)[:,None]*.74
    target=length+cap*np.tanh(shift/cap)
    # Keep endpoints in the observed interval and do not fold the sampling coordinates.
    upper=np.minimum(2.,length[:,-1:]/max(w-1,1))*.55
    low=upper*np.arange(w)[None]
    high=length[:,-1:]-low[:,::-1]
    target=low+np.maximum.accumulate(np.clip(target,low,high)-low,axis=1)
    idx=np.stack([np.searchsorted(x,y)for x,y in zip(length,target)]).clip(1,w-1)
    j=np.arange(len(q))[:,None]
    frac=((target-length[j,idx-1])/np.maximum(.01,length[j,idx]-length[j,idx-1])).clip(0.,1.)
    moved=q[j,idx-1]+frac[...,None]*(q[j,idx]-q[j,idx-1])
    # Use the displacement at the outermost row to avoid variable column shear.
    shear=(moved[-1]-q[-1])
    adjust=smooth(shear,1.35)
    return q+adjust[None]*np.arange(1,9)[:,None,None]/8.
def stabilize(raw,prior,nominal):
    axis=unit(smooth(np.gradient(prior,axis=0),6))
    travel=unit(smooth(raw[-1]-prior,6))
    normal=unit(np.cross(axis,travel))
    # Restore the edge metric, placing the strongest penalty along the
    # local tangent plane to avoid changing CT-determined relief.
    rows=core.regularize(raw,prior)
    rows=resample(rows,prior)
    target=unit(smooth(np.diff(rows,axis=1),4,axis=1))
    desired=2*target
    edge=np.diff(rows,axis=1)-desired
    force=np.zeros_like(rows)
    force[:,1:]+=edge;force[:,:-1]-=edge
    freq=np.arange(len(prior))*np.pi/len(prior)
    power=56.
    move=idct(dct(force,axis=1,norm='ortho')*(power/(1.+2.*power*(1.-np.cos(freq))))[None,:,None],axis=1,norm='ortho')
    axisward=normal[None]*np.sum(normal[None]*move,axis=-1,keepdims=True)
    move-=.7*axisward
    limit=np.arange(1,9)[:,None]*.34
    scale=np.minimum(1.,limit/np.maximum(1.e-7,norm(move)))
    rows-=move*scale[...,None]
    return rows
def run(ct,marks,net,*,width=624,support=None,half=True,flips=core.MIRRORS,step=16):
    line=np.asarray(marks,dtype=float)
    if ct.dtype!=np.uint8 or ct.ndim!=3 or line.ndim!=2 or line.shape[1:]!=(3,)or len(line)<4 or len(line)%2:raise ValueError('Expected an ordered line and a native scan')
    if width%16 or width<16:raise ValueError('Half-width must be a positive multiple of 16')
    spans=norm(np.diff(line,axis=0))
    if not np.isfinite(line).all()or spans.min()<1 or spans.max()>32 or (line<0).any()or(line>np.array(ct.shape[::-1])-1).any():raise ValueError('Invalid marks')
    if support is not None and (support.dtype!=bool or tuple(np.ceil(np.array(ct.shape)/128).astype(int))!=support.shape):raise ValueError('Invalid coverage')
    opt=dict(half=half,flips=flips,step=step)
    cols=(len(line)-1)*8+1;mid=width//2
    mesh=np.full((width+1,cols,3),np.nan)
    danger=np.zeros(mesh.shape[:2],bool)
    visits=np.zeros_like(danger,dtype='u1')
    origin=CubicSpline(np.arange(len(line))*8,line,bc_type='natural')(np.arange(cols))
    first=core.advance(ct,origin,None,net,support,True,**opt)
    if first is None:raise ValueError('No initial strip')
    g,risk,ok,calls=first
    g[12,::8]=line
    mesh[mid]=g[12];visits[mid]=ok
    initial=unit(smooth(g[-1]-g[0],14.))
    for sign in (1,-1):
        p=g[12].copy();valid=ok.copy();nominal=sign*initial
        motion=nominal
        for offset in range(0,mid,8):
            if offset==0:
                indices=np.arange(12,12+sign*13,sign)
                raw,f=core.segment(g[indices],risk[indices])
            else:
                stepinfo=core.advance(ct,p,motion,net,support,**opt)
                if stepinfo is None:break
                q,f2,observed,n=stepinfo;calls+=n
                valid&=observed
                if valid.sum()<16:break
                raw,f=core.segment(q[12:],f2[12:])
            active=stabilize(raw,p,nominal)
            row=mid+sign*(offset+np.arange(1,9))
            mesh[row]=active;visits[row]=valid
            danger[row]=f|(norm(active-raw)>6.)
            vel=unit(smooth(active[-1]-p,6.))
            long=unit(smooth(vel,30.))
            # Opposing velocities are unreliable where a ripple turns the columns back.
            turn=(vel*nominal).sum(-1)
            w=np.clip((.55-turn)*.9,0.,.85)[:,None]
            smooth_vel=unit(.50*vel+.32*motion+.18*long)
            motion=unit(smooth_vel*(1.-w)+w*nominal)
            p=active[-1].copy()
    mesh[visits==0]=np.nan
    return mesh,danger,visits,calls
