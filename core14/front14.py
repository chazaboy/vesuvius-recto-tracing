"""Extend parallel, locally oriented surface columns from a single sparse guide.
All points and directions are in native XYZ voxel coordinates. Missing CT is excluded.
"""
import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline
from guidenet import prepare
from sheet import MIRRORS,connect,choose
def norm(a):return np.linalg.norm(a,axis=-1)
def unit(a):return a/np.maximum(norm(a),1.e-8)[...,None]
def smooth(a,sigma,axis=0):
    return nd.gaussian_filter1d(a,sigma,axis=axis,mode='nearest')if sigma else a
def frame(ct,p,previous=None):
    # Estimate the surface normal from the dominant gradient orthogonal to
    # the operator line. Align neighboring eigenvectors before averaging.
    axis=unit(smooth(np.gradient(p,axis=0),6.))
    locations=p[:,None,:]+np.array(list(np.ndindex(3,3,3)))[None]*3.-3.
    def sample(q):
        loc=np.moveaxis(q[...,::-1],-1,0)
        if hasattr(ct,'samples'):return ct.samples(loc,'f8')
        return nd.map_coordinates(ct,loc,order=1,output='f8',prefilter=False)
    a=np.stack([sample(locations+t)-sample(locations-t)for t in np.eye(3)*2],-1)
    a-=(a*axis[:,None,:]).sum(-1,keepdims=True)*axis[:,None,:]
    tensor=smooth(np.einsum('abi,abj->aij',a,a),3.0)
    e,w=np.linalg.eigh(tensor)
    normal=w[:,:,-1]
    if previous is None:
        front=np.cross(axis,normal)
        # Local eigenvectors can turn through 180 degrees in a contact.
        # Orient toward the dominant unsigned transverse direction instead
        # of transferring its sign through that contact.
        confidence=np.clip(1.-e[:,1]/np.maximum(e[:,2],1.),0.,1.)
        tensor=(front.T*confidence)@front
        guide=np.linalg.eigh(tensor)[1][:,-1]
        guide*=np.sign(guide[np.argmax(abs(guide))])
        prior=unit(np.cross(guide,axis))
        cs=(prior*normal).sum(-1)
        blend=np.clip((abs(cs)-.42)*2,0,1)*confidence
        normal=unit((1.-blend[:,None])*prior+normal*(np.sign(cs)*blend)[:,None])
    else:
        ref=unit(np.cross(previous,axis))
        normal*=np.where((normal*ref).sum(-1,keepdims=True)<0,-1.,1.)
        coherence=np.clip(1.-e[:,1]/np.maximum(e[:,2],1.),0.,1.)
        blend=.7*coherence*np.minimum(1.,abs((normal*ref).sum(-1))/.85)
        normal=unit((1-blend[:,None])*ref+blend[:,None]*normal)
    n=smooth(normal,5.)
    n=unit(n-(n*axis).sum(1,keepdims=True)*axis)
    forward=unit(np.cross(axis,n))
    if previous is not None:
        prior=unit(smooth(previous,8.))
        prior=unit(prior-(prior*n).sum(1,keepdims=True)*n)
        forward=unit(.64*prior+.36*forward)
    return axis,forward,n
def supported(ct,cover,p,d,n):
    # A local column includes all 49 x 65 trilinear CT samples and their corners.
    radius=24*abs(d)+34*abs(n)
    low=np.floor(p-radius).astype(int)
    high=np.floor(p+radius).astype(int)+1
    ok=(low>=0).all(1)&(high<np.array(ct.shape[::-1])).all(1)
    if cover is not None:
        for choice in np.ndindex(2,2,2):
            ids=np.where(choice,low[ok],high[ok])
            ok[ok]=cover[tuple(ids[:,::-1].T//128)]
    return ok
def raw(ct,p,d,n,device):
    # A single oblique reslice per shared front. Use small CT crops on the GPU.
    def dense(y):
        a=np.empty((2*len(y)-1,3),'f4')
        a[::2]=y;a[1::2]=.5*(y[:-1]+y[1:])
        return a
    p,d,n=map(dense,(p,d,n))
    if device.type=='cpu':
        loc=p[None,:,None]+np.arange(-24,25)[:,None,None,None]*d[None,:,None]+np.arange(-34,35)[None,None,:,None]*n[None,:,None]
        index=np.moveaxis(loc[...,::-1],-1,0)
        a=ct.samples(index,'u1')if hasattr(ct,'samples')else nd.map_coordinates(ct,index,order=1,prefilter=False)
        return a
    parts=[]
    for start in range(0,len(p),192):
        sl=slice(start,start+192)
        radius=24*abs(d[sl])+34*abs(n[sl])
        low=np.maximum(0,np.floor((p[sl]-radius).min(0)).astype(int)-1)
        top=np.minimum(ct.shape[::-1],np.ceil((p[sl]+radius).max(0)).astype(int)+2)
        if (top-low<2).any():raise ValueError('No CT support')
        local=np.ascontiguousarray(ct[tuple(slice(i,j)for i,j in zip(low[::-1],top[::-1]))])
        to=lambda v:torch.as_tensor(v,device=device,dtype=torch.float32)
        q=to(p[sl]-low)[None,:,None,:]+to(np.arange(-24,25))[:,None,None,None]*to(d[sl])[None,:,None,:]+to(np.arange(-34,35))[None,None,:,None]*to(n[sl])[None,:,None,:]
        q=q*(2./to(top-low-1))-1
        a=F.grid_sample(to(local)[None,None],q[None],mode='bilinear',padding_mode='zeros',align_corners=True)
        parts.append((a[0,0]+.5).clamp(0,255).byte().cpu().numpy())
    return np.concatenate(parts,axis=1)
@torch.inference_mode()
def infer(net,x,z,flips=MIRRORS,step=16,half=False):
    dev=next(net.parameters()).device
    m=z.shape[1]
    start=list(range(0,m-24,step))
    if start[-1]!=m-25:start.append(m-25)
    inputs=[];marks=[];out_axes=[]
    for i in start:
        a=x[:,i*2:i*2+49]
        u=np.zeros((3,49,49,65),'u1');u[0]=a
        for row,col,depth in flips:
            axes=tuple(j for j,flag in enumerate([row,col,depth])if flag)
            inputs.append(np.flip(u,axis=tuple(j+1 for j in axes)))
            h=z[:,i:i+25].copy()
            if col:h=h[:,::-1]
            if depth:h[1]*=-1
            marks.append(h)
            out_axes.append(axes)
    pp=[]
    for k in range(0,len(inputs),24):
        t=prepare(torch.as_tensor(np.stack(inputs[k:k+24]),device=dev,dtype=torch.float32))
        mark=torch.as_tensor(np.stack(marks[k:k+24]),device=dev,dtype=torch.float32)
        with torch.autocast(device_type=dev.type,dtype=torch.float16,enabled=half and dev.type=='cuda'):
            logits=net(t,mark)
        pp.append(logits.float().softmax(1))
    y=torch.cat(pp)
    y=torch.stack([p.flip([j+1 for j in ax])if ax else p for p,ax in zip(y,out_axes)])
    votes=y.reshape(len(start),len(flips),3,25,25,65).mean(1).permute(0,2,3,4,1)[:,:,:,8:-8].contiguous().cpu().numpy()
    prob=np.zeros((25,m,49,3),'f4')
    counts=np.zeros(m,'f4')
    weight=np.minimum(np.arange(1,26),np.arange(25,0,-1)).clip(0,8)
    for j,t in enumerate(start):
        prob[:,t:t+25]+=votes[j]*weight[None,:,None,None]
        counts[t:t+25]+=weight
    return prob/counts[None,:,None,None],len(start)
def advance(ct,p,previous,net,cover,initialize=False,*,half=False,flips=MIRRORS,step=16):
    axis,d,n=frame(ct,p,previous)
    ok=supported(ct,cover,p,d,n)&supported(ct,cover,p,np.full_like(p,.25),np.zeros_like(p))
    if ok.sum()<25:return None
    x=raw(ct,p,d,n,next(net.parameters()).device)
    if not ok.all():
        good=np.zeros(x.shape[1],bool);good[::2]=ok
        good[1::2]=ok[:-1]&ok[1:]
        x[:,~good]=0
    z=np.zeros((2,len(p)),'f4');z[0,::8]=1
    if initialize:z[1]=connect(x[None,:,:,2:-2],z[0].astype(bool))
    if hasattr(net,'offset_adapter'):
        h,calls=net.offset_adapter(x,z)
    else:
        prob,calls=infer(net,x[:,:,2:-2],z,flips,step,half)
        h=choose(prob,np.ones(prob.shape[:-1],bool),z[1],16.)
    # Preserve the chosen posterior mode when regularizing sub-pixel jumps.
    h0=nd.median_filter(h,(3,3),mode='nearest')
    err=abs(h0-h)
    w=nd.gaussian_filter(np.where(err<4,h,h0),(.72,.88),mode='nearest')
    ref=h[12].copy()
    w[12]=ref
    xyz=p[None]+2*np.arange(-12,13)[:,None,None]*d[None]+w[...,None]*n[None]
    warn=(err>4.)|(np.abs(h-w)>3.5)|nd.maximum_filter1d(~ok,25)[None]
    return xyz,warn,ok,calls
def segment(a,b):
    # Re-space the step by arclength in each independent transverse column.
    length=np.cumsum(np.vstack([np.zeros(a.shape[1]),2.+.5*(norm(a[1:]-a[:-1])-2.)]),axis=0)
    q=np.arange(1,9)[:,None]*2.
    k=(length[None]<q[:,None,:]).sum(1).clip(1,len(a)-1)
    j=np.arange(a.shape[1])[None]
    t=((q-length[k-1,j])/np.maximum(1.e-6,length[k,j]-length[k-1,j])).clip(0,1)
    loc=a[k-1,j]+t[...,None]*(a[k,j]-a[k-1,j])
    return loc,b[k-1,j]|b[k,j]
def regularize(out,p):
    # Keep a nearly isometric advancing boundary before the next frame is measured.
    # Linear end continuation prevents gradual loss at the sides.
    step=np.concatenate([p[None],out])
    padded=np.pad(step,((0,0),(7,7),(0,0)),mode='reflect',reflect_type='odd')
    mid=smooth(padded,1.4,axis=1)[:,7:-7]
    shift=p-mid[0]
    weight=np.exp(-np.arange(1,9)[:,None,None]/2.5)
    q=mid[1:]+shift*weight
    # Discourage the compression of adjacent columns without snapping across the normal.
    for j in range(4):
        edge=q[:,1:]-q[:,:-1]
        diff=edge-unit(edge)*2.
        q[:,1:]-=.26*diff;q[:,:-1]+=.26*diff
    return q
def run(ct,marks,net,*,width=112,support=None,half=False,flips=MIRRORS,step=16):
    line=np.asarray(marks,dtype=float)
    if ct.dtype!=np.uint8 or ct.ndim!=3 or line.ndim!=2 or line.shape[1]!=3 or len(line)<4 or len(line)%2:raise ValueError('Need an even ordered set of native XYZ marks')
    if width%16 or width<16:raise ValueError('Width must be a positive multiple of 16')
    spans=norm(np.diff(line,axis=0))
    if not np.isfinite(line).all()or spans.min()<1 or spans.max()>32 or (line<0).any()or(line>np.array(ct.shape[::-1])-1).any():raise ValueError('Invalid marks')
    if support is not None and (support.dtype!=bool or tuple(np.ceil(np.array(ct.shape)/128).astype(int))!=support.shape):raise ValueError('Invalid coverage')
    options=dict(half=half,flips=flips,step=step)
    cols=(len(line)-1)*8+1
    mid=width//2
    result=np.full((width+1,cols,3),np.nan)
    risk=np.zeros(result.shape[:2],bool)
    counts=np.zeros_like(risk,dtype='u1')
    a=CubicSpline(np.arange(len(line))*8,line,bc_type='natural')(np.arange(cols))
    init=advance(ct,a,None,net,support,True,**options)
    if init is None:raise ValueError('No initial strip')
    ctx,err,ok,calls=init
    center=ctx[12].copy();center[::8]=line
    ctx[12]=center
    result[mid]=center;counts[mid]=ok
    for side in [1,-1]:
        p=center
        q=ok.copy()
        for j in range(0,mid,8):
            if j==0:
                rows=np.arange(12,12+side*13,side)
                out,flag=segment(ctx[rows],err[rows])
            else:
                formed=advance(ct,p,motion,net,support,**options)
                if formed is None:break
                xyz,w,ok1,n=formed
                q&=ok1
                if q.sum()<16:break
                calls+=n
                out,flag=segment(xyz[12:],w[12:])
            ids=mid+side*(j+np.arange(1,9))
            corrected=regularize(out,p)
            flag=flag|(norm(corrected-out)>4.)
            out=corrected
            result[ids]=out
            risk[ids]=flag
            counts[ids]=q
            motion=unit(smooth(out[-1]-p,4))
            p=out[-1].copy()
    result[counts==0]=np.nan
    if not np.allclose(result[mid,::8][ok[::8]],line[ok[::8]]):raise ArithmeticError('Moved a supplied mark')
    return result,risk,counts,calls
