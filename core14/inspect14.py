"""Generate reproducible native CT slices, triangle intersections and texture samples."""
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageDraw
from io14 import ensure,save
def section(grid,z):
    """True intersection segments with Z=z. Half-open interval avoids double counting vertices."""
    p,q,r,t=grid[:-1,:-1],grid[1:,:-1],grid[1:,1:],grid[:-1,1:]
    valid=np.logical_and.reduce([np.isfinite(x).all(-1)&(x>=0).all(-1) for x in [p,q,r,t]])
    use=valid&(np.minimum.reduce([x[...,2]for x in [p,q,r,t]])<=z)&(np.maximum.reduce([x[...,2]for x in [p,q,r,t]])>z)
    a=np.stack([x[use]for x in [p,q,r,t]],1)
    b=a[:,[[0,1,2],[0,2,3]]].reshape(-1,3,3)
    end=np.roll(b,-1,axis=1)
    hit=(b[...,2]<=z)!=(end[...,2]<=z)
    left=b[hit];right=end[hit]
    d=(z-left[:,2])/(right[:,2]-left[:,2])
    return (left[:,:2]+(right[:,:2]-left[:,:2])*d[:,None]).reshape(-1,2,2)
def xy_crop(ct,origin,center,size,cover=None):
    k=int(round(center[2]-origin[2]))
    ensure(0<=k<len(ct),'No CT at selected height')
    left=np.clip(np.rint(center[:2]-origin[:2]).astype(int)-size//2,0,np.maximum(0,np.array(ct.shape[:0:-1])-size))
    area=ct[k,left[1]:left[1]+size,left[0]:left[0]+size]
    valid=np.ones(area.shape,bool)
    if cover is not None:
        y,x=np.indices(valid.shape)
        valid=cover[k//128,(left[1]+y)//128,(left[0]+x)//128]
    return area,valid,left+origin[:2],int(k+origin[2])
def gray(a,valid,span=None):
    lo,hi=span if span is not None else (np.percentile(a[valid],[.5,99.5])if valid.any()else(0.,255.))
    base=np.clip((a.astype(float)-lo)*(255./max(1.,hi-lo)),0.,255.).astype('u1')
    img=np.repeat(base[...,None],3,-1);img[~valid]=(30,48,62)
    return Image.fromarray(img)
def sample(data,xyz,valid):
    ct,origin,cover=data
    y=xyz[valid]-origin
    lo=np.floor(y[:,::-1]).astype(int)
    ok=(lo>=0).all(1)&(lo+1<ct.shape).all(1)
    if cover is not None:
        for side in np.ndindex(2,2,2):
            ok[ok]=cover[tuple(((lo[ok]+side)//128).T)]
    mask=valid.copy();mask[valid]=ok
    texture=np.zeros(valid.shape,'u1')
    if ok.any():
        pos=y[ok,::-1].T
        texture[mask]=ct.samples(pos,'u1')if hasattr(ct,'samples')else nd.map_coordinates(ct,pos,order=1,prefilter=False)
    return texture,mask
def snapshot(data,center,marks=None,previous=None,focus=None,size=320):
    def create(dst,a,v):
        cut=np.where(v[...,None],a,np.nan)
        if focus is not None:
            y,x=np.argwhere(focus).min(0);yy,xx=np.argwhere(focus).max(0)
            ix=np.s_[max(y-16,0):yy+17,max(x-16,0):xx+17]
            cut=cut[ix];v=v[ix]
        t,seen=sample(data,cut,v)
        gray(t,seen).save(dst/'texture.png')
        plane,m,offset,z=xy_crop(data[0],data[1],center,size,data[2])
        raw=gray(plane,m)
        raw.save(dst/'xy.png')
        base=raw.resize(tuple(i*3 for i in raw.size),Image.Resampling.NEAREST)
        changes=section(cut,z)
        draw=ImageDraw.Draw(base)
        def overlay(lines,color,width):
            for pair in (lines-offset+.5)*3:
                draw.line([tuple(a)for a in pair],fill=color,width=width)
        if previous is not None:overlay(section(previous,z),'#ff8a52',3)
        overlay(changes,'#45ffd0',2)
        if marks is not None:
            for p in marks:
                if abs(p[2]-z)>.55:continue
                x,y=(p[:2]-offset+.5)*3
                draw.ellipse([x-3,y-3,x+3,y+3],outline='#ffcc76',width=2)
        base.save(dst/'xy-overlay.png')
        save(dst/'section.json',dict(z=z,origin_xy=offset.tolist(),edges=int(len(changes)),observed_pixels=int(seen.sum()),
               display='Green is the proposal. Orange lines are the previous geometry where supplied. Blue indicates missing CT.'))
    return create
