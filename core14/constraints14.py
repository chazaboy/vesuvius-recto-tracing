"""A seeded path through CT cross sections. No roll-specific or phase labels."""
import numpy as np
from scipy import ndimage as nd
import front14 as f
from sheet import utility
from tracking import local_peak
import relax

def shifts(image):
    # Each adjacent pair of sections supplies an independent displacement
    # likelihood for every depth. Use a 5 x 11 patch across the local front.
    y=image[24:,:,:].astype('f4')
    avg=lambda z:nd.uniform_filter(z,size=(1,5,11),mode='nearest')
    u=avg(y)
    dev=1./np.sqrt(np.maximum(avg(y*y)-u*u,0.)+16)
    p=y[:-2:2]
    q=y[2::2]
    iw=dev[:-2:2];jw=dev[2::2]
    s=u[:-2:2];t=u[2::2]
    score=np.empty((12,(len(y[0])+1)//2,49,7),'f4')
    v=np.s_[:,::2,10:-10]
    for j in range(-3,4):
        # j is previous minus current depth. Boundaries are already trimmed.
        product=avg(q*np.roll(p,-j,axis=2))
        score[...,j+3]=((product-t*np.roll(s,-j,axis=2))*jw*np.roll(iw,-j,axis=2))[v]
    return score
def pass_energy(values,obs,seed,scale=2.):
    # Max-sum path through the forward half. 2 voxels per step, one per offset.
    rat=np.arange(-3,4,dtype='f4')
    link=scale*obs - .32*rat**2
    i=np.arange(49)[:,None]+np.arange(-3,4)
    link[..., (i<0)|(i>=49)]=-1.e4
    i=i.clip(0,48)
    unary=np.maximum(values[13:].astype('f4'),-6.)
    # links go from a depth at step j+1 to that depth plus a signed displacement at j.
    dp=np.empty_like(unary)
    state=(-1.e3*(np.arange(-24,25)[None,:]-seed[:,None])**2).astype('f4')
    for j in range(12):
        state=np.max(state[:,i]+link[j],axis=-1)+unary[j]
        state-=state.max(1,keepdims=True)
        dp[j]=state
    back=np.zeros_like(state)
    for j in range(11,0,-1):
        c=back+unary[j]
        back=np.max(c[:,i]+np.stack([link[j,:,n,6-m]for m,n in enumerate(i.T)],axis=-1).transpose(1,0,2),axis=2)
        back-=back.max(1,keepdims=True)
        dp[j-1]+=back
    q=values.copy()
    q[13:]=nd.gaussian_filter1d(dp,1.,axis=1)
    return q
class Oriented:
    def __init__(self,net,weight=2.):
        self.net=net
        self.weight=weight
    def parameters(self):return self.net.parameters()
    def offset_adapter(self,x,z):
        q,c=f.infer(self.net,x[:,:,2:-2],z)
        e=utility(q,16.)
        a=shifts(x) if self.weight else np.zeros((*e[13:].shape,7),'f4')
        return local_peak(pass_energy(e,a,z[1],self.weight),z[1]),c


def anchors(ct,net,raw,width=128,*,half=False,cover=None,start=None):
    if width<48 or width%16!=0:raise ValueError('Width must be a multiple of 16 and >=48')
    if raw.shape!=(65,25,3):raise ValueError('Use the first four-click pass with half width 64')
    center=width//2
    chart=np.full((width+1,41,3),np.nan)
    flags=np.zeros((width+1,41),bool)
    chart[center-8:center+17]=raw[8:49].transpose(1,0,2)
    if start is not None:flags[center-8:center+17]=start[8:49].T
    valid=np.zeros_like(flags)
    valid[center-8:center+17]=np.isfinite(chart[center-8:center+17]).all(-1)
    if not valid[center-8:center+17].all():raise ValueError('Missing support in the initial strip')
    calls=0
    for side,edge in [(-1,center-8),(1,center+16)]:
        ok=np.ones(41,bool)
        while 0<=edge+side*8<=width:
            p=chart[edge]
            motion=f.unit(f.smooth(p-chart[edge-8*side],4))
            ctx=f.advance(ct,p,motion,net,cover,half=half)
            if ctx is None:break
            xyz,bad,take,n=ctx
            calls+=n
            ok&=take
            if ok.sum()<16:break
            path,flag=f.segment(xyz[12:],bad[12:])
            corrected=f.regularize(path,p)
            rows=edge+side*np.arange(1,9)
            chart[rows]=corrected
            valid[rows]=ok
            flags[rows]=flag|(f.norm(corrected-path)>4.)
            edge+=side*8
    chart[~valid]=np.nan
    pin=np.zeros_like(valid);pin[center+np.array([-8,0,8,16]),24]=True
    reg,ok=relax.protect(chart,flags,pin)
    if not np.array_equal(reg[pin],raw[32,::8]):raise ArithmeticError('Operator mark changed')
    return reg,flags|~ok,calls
def extend(ct,net,raw,mode,width=128,cover=None):
    if mode not in ('anchored','path','texture'):
        raise ValueError('Choose anchored, path or texture')
    if mode!='anchored':
        net=Oriented(net,2. if mode=='texture'else 0.)
    # Use float32 regardless of the speed mode for the orthogonal estimate.
    return anchors(ct,net,raw,width,cover=cover)
