"""Estimate the whole 128-voxel extension with the original four marks in view."""
import numpy as np
from scipy import ndimage as nd
from rectify import densify,guides
import guidenet,sheet
from tracking import local_peak

DEPTH=np.arange(-64,65)
def sampling(ct,g,n,marks):
    if ct.ndim!=3 or ct.dtype!='u1' or len(g)!=65 or n.shape!=(3,):
        raise ValueError('Need uint8 CT, a ±64-voxel plane and one normal')
    xyz=densify(g)
    a=np.zeros((3,*xyz.shape[:-1],145),'u1')
    for j in range(0,len(xyz),16):
        z=xyz[j:j+16,:,None]+np.arange(-72,73)[:,None]*n
        a[0,j:j+16]=nd.map_coordinates(ct,np.moveaxis(z[...,::-1],-1,0),order=1,prefilter=False)
    z=guides(marks,g,n,g)
    z[1]=sheet.connect(a[...,40:-40],z[0].astype(bool))
    p=g[:,:,None]+DEPTH[:,None]*n
    valid=((p>=0)&(p<=np.array(ct.shape[::-1])-1)).all(-1)
    return a,z,valid
def paths(energy,seed):
    # Score a complete curve on each side. Unlike smoothing the argmax, this
    # preserves alternative peaks until the final DP backtrack.
    count=len(energy)//2
    cols=np.arange(energy.shape[1])
    nx=energy.shape[-1]
    x=np.arange(nx)
    d=np.arange(-5,6)
    prev=x[:,None]+d
    cost=np.where((prev>=0)&(prev<nx),-.065*d**2,-1.e5).astype('f4')
    prev=prev.clip(0,nx-1)
    y=np.broadcast_to(np.rint(seed).astype(int)[None]+nx//2,energy.shape[:2]).copy()
    for s in [-1,1]:
        value=np.where(x==y[count,:,None],0.,-1.e5).astype('f4')
        steps=count+s*np.arange(1,count+1)
        trace=[]
        for i in steps:
            z=value[:,prev]+cost
            trace.append(np.argmax(z,-1).astype('i1')+int(d.min()))
            value=np.max(z,-1)+energy[i]
        j=np.argmax(value,-1)
        for row,delta in zip(steps[::-1],trace[::-1]):
            y[row]=j
            j=j+delta[cols,j]
    # Sub-pixel maximum within the selected ridge of the original posterior.
    median=nd.median_filter(y,3,mode='nearest')
    y=np.where(abs(median-y)>5,median,y)
    candidate=np.abs(x-y[...,None])<=2
    return local_peak(np.where(candidate,energy,-1.e5),seed,repair=0)
def potentials(ct,g,n,marks,net):
    x,z,ok=sampling(ct,g,n,marks)
    p=guidenet.predict(net,x,z,flips=sheet.MIRRORS)
    if not np.isfinite(p).all()or p.shape[:-1]!=ok.shape:raise ValueError('Invalid long-range prediction')
    return p,z[1],ok
def decode(p,seed,valid,algorithm='point',local=None):
    score=sheet.utility(p,16.)
    if local is not None:
        offset=DEPTH-local[...,None]
        score+=np.nan_to_num(.52*np.exp(-offset**2/9.)).astype('f4')
    if algorithm=='point':
        h=local_peak(np.where(valid,score,-100.),seed)
    elif algorithm=='path':
        h=paths(np.where(valid,np.maximum(score,-2.),-1.e5),seed)
    else:raise ValueError('Unknown decision rule')
    return np.where(valid.any(-1),h,np.nan)
