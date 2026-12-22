"""Extend four measured anchors in a fixed XY chart, recentering the short-range estimator."""
import numpy as np
from scipy import ndimage as nd
import guidenet,sheet
from rectify import raw
from tracking import local_peak

def norm(p):
    return np.linalg.norm(p,axis=-1)
def clipped(h):
    return np.abs(nd.median_filter(h,(3,3),mode='nearest')-h)>4
def profile(ct,g,n,rail,net,*,stride=8,slope=False,denoise=False,record=None):
    """Use the same rays as the initial surface. A shift changes the CT origin only.
    The input coordinate system, measured marks and eligible extent do not move.
    """
    width=len(g)-1
    if g.ndim!=3 or g.shape[-1]!=3 or width<24 or width>128 or width%2:raise ValueError('Unsupported plane size')
    if not 4<=stride<=10:raise ValueError('Step must be 4 to 10 rows')
    if n.shape!=(3,)or abs(norm(n)-1.)>1.e-6:raise ValueError('A unit normal is required')
    span=width//2
    grid=g[span-12:span+13]
    x,z=sheet.prepare(ct,rail,grid,n)
    inside=sheet.valid_grid(ct,grid,n)
    q=guidenet.predict(net,x,z,sheet.MIRRORS)
    energy=sheet.utility(q,16.)
    h=local_peak(np.where(inside,energy,-100.),z[1])
    if not np.isfinite(h).all():raise ArithmeticError('Invalid guide surface')
    valid=np.zeros(g.shape[:2],bool)
    out=np.zeros(g.shape[:2],float)
    alarm=np.zeros(g.shape[:2],float)
    out[span-12:span+13]=h
    valid[span-12:span+13]=inside.any(-1)
    alarm[span-12:span+13]=clipped(h)*4.
    if record is not None:record(span+np.arange(-12,13),np.zeros_like(h),q,inside)
    calls=1
    stops=list(range(stride,span-12,stride))
    if span>12:stops.append(span-12)
    for sign in (-1,1):
        for offset in stops:
            middle=span+sign*offset
            centre=out[middle]
            if not valid[middle].any():break
            # Linear continuation is optional for testing guided steep slopes.
            start=nd.gaussian_filter1d(centre,1.05,mode='nearest')
            prior=out[middle-3*sign]
            dz=np.clip(nd.gaussian_filter1d(centre-prior,2.5)*(.25*sign),-1.25,1.25)if slope else 0.
            shift=np.clip(start+np.arange(-12,13)[:,None]*dz,-width,width)
            box=g[middle-12:middle+13]+shift[...,None]*n
            view=raw(ct,None,box,n)
            guide=z.copy()
            guide[1]=np.clip(centre-start,-8,8)
            p=guidenet.predict(net,view,guide,sheet.MIRRORS)
            support=sheet.valid_grid(ct,box,n)
            support&=np.abs(shift[...,None]+np.arange(-24,25))<=width
            a=sheet.utility(p,16.)
            height=local_peak(np.where(support,a,-100.),guide[1])+shift
            if denoise:
                filt=nd.median_filter(height,(3,3),mode='nearest')
                height=np.where(abs(filt-height)>3.,filt,height)
            slots=sign*np.arange(1,13)
            pos=middle+slots
            both=valid[pos]&support[12+slots].any(-1)
            alarm[pos]=np.maximum(alarm[pos],np.where(both,abs(height[12+slots]-out[pos]),0.))
            out[pos]=height[12+slots]
            if record is not None:record(pos,shift[12+slots],p[12+slots],support[12+slots])
            valid[pos]=support[12+slots].any(-1)&valid[middle]
            calls+=1
    geom=g+out[...,None]*n
    valid&=((geom>=0)&(geom<=np.array(ct.shape[::-1])-1)).all(-1)
    out[~valid]=np.nan
    return out,alarm,calls
def trace(ct,marks,net,width=64,**kwargs):
    g,n=sheet.directions(ct,marks,extent=width)
    h,w,c=profile(ct,g,n,marks,net,**kwargs)
    return g+h[...,None]*n,w,c
