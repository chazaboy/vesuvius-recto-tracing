"""Use the exact arc-length front with a wider CT model. See the development comparison."""
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline
from front14 import frame,supported,MIRRORS,norm,unit,smooth
from march14 import stabilize,core

def advance(ct,p,previous,net,cover,initialize=False,*,half=False,flips=MIRRORS,step=16):
    axis,d,n=frame(ct,p,previous)
    ok=supported(ct,cover,p,d,n)&supported(ct,cover,p,np.full_like(p,.25),np.zeros_like(p))
    if ok.sum()<25:return None
    h,calls=net.response(ct,p,d,n,ok,cover,initialize,step,half)
    # Preserve the chosen posterior mode when regularizing sub-pixel jumps.
    h0=nd.median_filter(h,(3,3),mode='nearest')
    err=abs(h0-h)
    w=nd.gaussian_filter(np.where(err<4,h,h0),(.72,.88),mode='nearest')
    ref=h[12].copy()
    w[12]=ref
    xyz=p[None]+2*np.arange(-12,13)[:,None,None]*d[None]+w[...,None]*n[None]
    warn=(err>4.)|(np.abs(h-w)>3.5)|nd.maximum_filter1d(~ok,25)[None]
    return xyz,warn,ok,calls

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
    first=advance(ct,origin,None,net,support,True,**opt)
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
                stepinfo=advance(ct,p,motion,net,support,**opt)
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
