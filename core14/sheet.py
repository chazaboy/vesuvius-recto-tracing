"""RC14 standalone four-mark tracing. Native uint8 CT, ZYX axes, XYZ marks.
Only numpy, scipy and torch are needed. The model does not need a target mesh.
"""
import numpy as np
from scipy import ndimage as nd
from rectify import raw,guides
from guidenet import predict
from tracking import local_peak
MIRRORS=[(0,0,0),(1,1,0),(1,0,1),(0,1,1)]

def directions(ct,rail,extent=24):
    """Integrate a plane perpendicular to the marked chord, estimated from CT alone."""
    a=np.asarray(rail,dtype=float)
    if ct.ndim!=3 or ct.dtype!=np.uint8:raise ValueError('Expected native 3D uint8 CT')
    if a.shape!=(4,3)or not np.isfinite(a).all():raise ValueError('Need four finite XYZ marks')
    if (a<0).any() or (a>np.array(ct.shape[::-1])-1).any():raise ValueError('Mark outside CT')
    if extent<24 or extent%2:raise ValueError('The transverse half-width must be even and at least 24')
    span=np.linalg.norm(np.diff(a,axis=0),axis=-1)
    if span.min()<1 or span.max()>32 or np.linalg.norm(a[3]-a[0])<12:raise ValueError('Need ordered, well-separated points, preferably 16 voxels apart')
    chord=a[-1]-a[0]
    tangent=chord/np.linalg.norm(chord)
    # Interpolate at up to two voxel intervals, preserving the given vertices.
    pieces=[np.linspace(a[i],a[i+1],int(np.ceil(l/2)),endpoint=False)for i,l in enumerate(span)]
    line=np.vstack([*pieces,a[-1]])
    sites=line[:,None]+3.*np.array(list(np.ndindex(3,3,3)))[None]-3.
    def at(p):return nd.map_coordinates(ct,np.moveaxis(p[...,::-1],-1,0),order=1,output='f8',cval=np.nan,prefilter=False)
    delta=np.stack([at(sites+v)-at(sites-v) for v in 2.*np.eye(3)],-1).reshape(-1,3)
    delta=delta[np.isfinite(delta).all(-1)]
    delta-=np.outer(delta@tangent,tangent)
    eig,basis=np.linalg.eigh(delta.T@delta)
    if eig[-1]<1e-6:raise ValueError('The supplied CT has no detectable normal')
    n=basis[:,-1]
    n=n*np.sign(n[np.abs(n).argmax()])
    transverse=np.cross(tangent,n);transverse/=np.linalg.norm(transverse)
    g=line[None]+np.arange(-extent,extent+1,2.)[:,None,None]*transverse
    return g,n

def connect(x,markers):
    """Dynamic programming along the original guide. The four exact marks stay fixed."""
    c=x[0,x.shape[1]//2,::2].astype('f4')
    z=np.arange(-8,9)
    samples=c[:,32+z[:,None]+np.arange(-5,6)]
    samples-=samples.mean(-1,keepdims=True)
    samples/=np.maximum(1,np.linalg.norm(samples,axis=-1,keepdims=True))
    links=samples[1:]@samples[:-1].transpose(0,2,1)
    jump=(z[:,None]-z)**2
    links-=.125*jump
    penalty=-.015*z**2
    rewards=np.where(markers[:,None],np.where(z==0,0,-1.e5),penalty)
    trail=np.empty((len(c),len(z)),dtype=int)
    energy=rewards[0]
    for i,e in enumerate(links,1):
        state=e+energy
        trail[i]=state.argmax(1)
        energy=state.max(1)+rewards[i]
    best=[int(energy.argmax())]
    for i in range(len(c)-1,0,-1):best.append(trail[i,best[-1]])
    return z[best[::-1]].astype('f4')

def prepare(ct,marks,g,n,f=None,mode='follow'):
    x=raw(ct,f,g,n)
    z=guides(np.asarray(marks),g,n,g)
    if mode=='follow':z[1]=connect(x,z[0].astype(bool))
    elif mode!='flat':raise ValueError('Seed mode')
    return x,z

def utility(q,cost=13.):
    return nd.gaussian_filter(2*np.sqrt(np.maximum(q[...,2],0))-cost*q[...,1],(.30,.60,.65))

def choose(prob,valid,seeds,cost=13.,extra=None):
    if prob.shape[:-1]!=valid.shape or prob.shape[-1]!=3:raise ValueError('Shape mismatch')
    energy=utility(prob,cost)
    if extra is not None:energy+=extra
    # Select a mode, only then estimate its vertex. Never average separated sheets.
    h=local_peak(np.where(valid,energy,-100.),seeds)
    return np.where(valid.any(-1),h,np.nan)

def valid_grid(ct,g,n):
    end=np.asarray(ct.shape[::-1])-1
    p=g[...,None,:]+np.arange(-24,25)[:,None]*n
    return ((p>=0)&(p<=end)).all(-1)
def trace(ct,marks,model,*,fiber=None,cost=13.,mode='follow',flips=MIRRORS):
    g,n=directions(ct,marks)
    x,z=prepare(ct,marks,g,n,fiber,mode)
    prob=predict(model,x,z,flips=flips)
    h=choose(prob,valid_grid(ct,g,n),z[1],cost)
    xyz=g+h[...,None]*n
    inside=((xyz>=0)&(xyz<=np.array(ct.shape[::-1])-1)).all(-1)
    return np.where(inside[...,None],xyz,np.nan)
