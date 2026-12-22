"""Estimate a bounded normal correction from four supplied marks, not adjacent surfaces."""
import numpy as np
from scipy import ndimage as nd
import axial14 as ax
from io14 import ensure
import relax
MARKS=np.array([56,64,72,80])
LEVELS=np.arange(-14,15,dtype=np.float32)
def field_values(z):
    v=z['valid']
    f=z['fiber'].astype('f4')
    y=np.stack([z['ct'].astype('f4')/60,f[...,0],f[...,1]-f[...,2],f[...,3],f[...,4]],axis=-1)
    den=nd.gaussian_filter(v.astype('f4'),(.9,1.2,.55))
    feat=nd.gaussian_filter(y*v[...,None],(.9,1.2,.55,0))/np.maximum(den[...,None],1.e-5)
    return den,feat
def score(den,feat,channels):
    # Center individual channels across each 17-voxel normal signature.
    # A single signature from the supplied marks is the only identity reference.
    eligible=nd.minimum_filter1d(den,17,axis=2)[:,:,10:-10]>.85
    y=feat[...,channels]
    ref=y[MARKS,24,16:33].mean(0)
    ref-=ref.mean(0)
    ref/=max(.05,np.linalg.norm(ref))
    a=np.zeros(den.shape,'f4')
    b=np.zeros_like(a)
    for w,v in zip(ref.T,np.moveaxis(y,-1,0)):
        a+=nd.correlate1d(v,w,axis=2)
        b+=17*(nd.uniform_filter1d(v*v,17,axis=2)-nd.uniform_filter1d(v,17,axis=2)**2)
    t=a[:,:,10:-10]/np.sqrt(np.maximum(b[:,:,10:-10],.01))
    return np.where(eligible,t,0),eligible
def route(values,support,sigma=6.):
    # Same path coordinate system for each chart column. Pool vertically over
    # nearby columns. Hard seed plane, then extend to both ends in one pass.
    roi=nd.gaussian_filter(values,(1.2,3.,0.))
    weights=nd.gaussian_filter(support.astype('f4'),(1.2,3.,0.))
    roi=np.where(weights>.6,roi/np.maximum(weights,.5),0)
    roi=roi-.5*(LEVELS/sigma)**2
    roi=np.where(support|(LEVELS==0),roi,-1.e4)
    delta=np.zeros(roi.shape[:2],'f4')
    x=np.arange(len(LEVELS))
    offsets=np.arange(-2,3)
    prev=(x[:,None]+offsets)
    move=np.where((prev>=0)&(prev<len(x)),-.40*offsets**2,-1.e4).astype('f4')
    prev=np.clip(prev,0,len(x)-1)
    cols=np.arange(roi.shape[1])
    for j,direction in [(56,-1),(80,1)]:
        rows=np.arange(j+direction,-1 if direction<0 else len(roi),direction)
        dp=np.broadcast_to(np.where(LEVELS==0,0.,-1.e4),roi.shape[1:]).astype('f4')
        path=[]
        for i in rows:
            p=dp[:,prev]+move
            dp=np.max(p,-1)+roi[i]
            path.append(np.take_along_axis(np.broadcast_to(prev,p.shape),np.argmax(p,-1)[...,None],axis=2)[...,0])
        ending=dp.argmax(-1)
        for i,source in zip(rows[::-1],path[::-1]):
            delta[i]=LEVELS[ending]
            ending=source[cols,ending]
    delta=nd.gaussian_filter(delta,(1.7,3.))
    delta[56:81]=0
    return delta
def apply(grid,delta,valid):
    pos,good,t,b,n=ax.frame(grid)
    ensure(delta.shape==good.shape and np.isfinite(delta).all(),'Bad displacement')
    # Preserve missing regions and refuse newly invalid cells. Existing defects
    # are never counted as resolved here.
    before=relax.quality(grid)[1]
    for scale in (1.,.5,.25,0.):
        result=grid.copy()
        off=scale*delta
        active=good & (np.abs(off)>.001)
        ij=np.where(active)
        near=np.floor(off[active]).astype(int)+24
        far=near+1
        if ((near<0)|(far>48)).any():continue
        if not np.all(valid[(*ij,near)]&valid[(*ij,far)]):continue
        result[active]+=off[active,None]*n[active]
        if (relax.quality(result)[1]&~before).any():continue
        ensure(np.array_equal(grid[MARKS,24],result[MARKS,24])and np.array_equal(np.isfinite(grid),np.isfinite(result)),'Changed anchors or coverage')
        return result,scale
    raise ArithmeticError('No legal correction')
def optimize(grid,z,variant='field',sigma=6.):
    modes={'density':slice(1),'appearance':slice(2),'presence':slice(1,2),'direction':slice(2,None),'field':slice(1,None),'joint':slice(None)}
    ensure(variant in modes,'Unsupported descriptor')
    den,feature=field_values(z)
    value,ok=score(den,feature,modes[variant])
    ensure(np.isfinite(value).all(),'Invalid template score')
    delta=route(value,ok,sigma)
    return apply(grid,delta,z['valid'])
def density(ct,grid):
    pos,good,_,_,n=ax.frame(grid)
    xyz=(pos[:,:,None,:]+ax.OFF[:,None]*n[:,:,None,:]).astype('f4')
    valid=good[...,None]&np.all((xyz>=0)&(xyz<np.array(ct.shape[::-1])-1),axis=-1)
    v=nd.map_coordinates(ct,np.moveaxis(xyz[...,::-1],-1,0),order=1,prefilter=False,output='f4')
    support=np.zeros_like(valid)
    for row in [20,64,108]:
        origin=np.clip(np.rint(pos[row,20]).astype(int)-64,0,np.array(ct.shape[::-1])-128)
        local=(xyz-origin).astype('f4')
        support|=np.minimum(local,127-local).min(-1)>=4
    return dict(ct=v.astype('f2'),valid=valid&support,fiber=np.zeros((*v.shape,5),'f2'))
