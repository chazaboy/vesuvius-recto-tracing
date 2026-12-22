"""Sample a measured TIFXYZ patch at native pitch, with an optional four-Reader mosaic."""
from pathlib import Path
import itertools
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from io14 import sha,digest,read_mesh,physical,outdir,save,commit,ensure
from inspect14 import gray
from front14 import norm,unit

def parameterize(grid,visible,h,w,center=None):
    """Bilinear, two mesh voxels per site. An invalid corner cannot supply data."""
    ensure(h%128==w%128==0 and h>=384 and w>=384 and h*w<=6_291_456,'Use shape multiples of 128, sides >=384, area <=6291456')
    ensure(grid.shape==(*visible.shape,3)and visible.dtype==bool,'Invalid XYZ/mask pair')
    center=np.asarray(center if center is not None else np.asarray(visible.shape)//2,float)
    ensure(center.shape==(2,)and np.isfinite(center).all()and(center>=0).all()and(center<visible.shape).all(),'Bad center')
    iy=(np.arange(h+4)-h//2-2)*.5+center[0]
    ix=(np.arange(w+4)-w//2-2)*.5+center[1]
    coords=np.stack(np.broadcast_arrays(iy[:,None],ix[None,:]))
    def interpolate(a):return nd.map_coordinates(a,coords,order=1,mode='constant',output='f8',prefilter=False)
    p=np.empty((h+4,w+4,3),'f8')
    for j in range(3):p[...,j]=interpolate(np.where(visible,grid[...,j],0.))
    ok=nd.minimum_filter(interpolate(visible)>.9999999,5,mode='constant')[2:-2,2:-2]
    u=(p[2:-2,4:]-p[2:-2,:-4])*.25
    v=(p[4:,2:-2]-p[:-4,2:-2])*.25
    n=np.cross(u,v)
    for a,lo,hi in [(u,.57,1.52),(v,.57,1.52),(n,.45,1.7)]:
        s=norm(a);ok&=(s>lo)&(s<hi)
    return p[2:-2,2:-2],unit(n),ok,center

def sample_stack(data,pos,n,mask):
    """Group 21-sample normal rays by local CT block. Require measured trilinear support."""
    ct,org,support=data
    ids=np.flatnonzero(mask)
    a=pos[mask]-org
    t=n[mask]
    lo=np.floor(a-10*abs(t)).astype('i8')[:,::-1]
    hi=np.floor(a+10*abs(t)).astype('i8')[:,::-1]+1
    valid=(lo>=0).all(1)&(hi<np.asarray(ct.shape)).all(1)
    if support is not None:
        interior=(lo//128==hi//128).all(1)
        active=valid&interior
        valid[active]=support[tuple(lo[active].T//128)]
        edges=np.flatnonzero(valid&~interior)
        for corner in np.ndindex(2,2,2):
            xyz=np.where(corner,lo[edges],hi[edges])
            valid[edges]&=support[tuple(xyz.T//128)]
    ids=ids[valid];a=a[valid];t=t[valid]
    out=np.zeros((21,mask.size),'u1')
    seen=np.zeros_like(mask);seen.flat[ids]=True
    if len(ids):
        k=np.ravel_multi_index(tuple((a[:,::-1]//96).astype(int).T),tuple((np.array(ct.shape)+95)//96))
        perm=np.argsort(k,kind='stable')
        ks=k[perm]
        cut=np.r_[0,np.nonzero(np.diff(ks))[0]+1,len(k)]
        offsets=np.arange(-10,11)[:,None,None]
        for i,j in zip(cut[:-1],cut[1:]):
            index=perm[i:j]
            p=a[index];v=t[index]
            b=np.floor(np.min(p-10*abs(v),axis=0)).astype(int)
            e=np.floor(np.max(p+10*abs(v),axis=0)).astype(int)+2
            box=ct[tuple(slice(x,y)for x,y in zip(b[::-1],e[::-1]))]
            ray=(p[None]+offsets*v[None]-b)
            out[:,ids[index]]=nd.map_coordinates(box,ray[...,::-1].transpose(2,0,1),order=1,prefilter=False)
    return out.reshape((21,*mask.shape)),seen

def mosaic(x,v,models):
    """No direction selection. Preserve both plane orders and all four unthresholded maps."""
    from ink14 import measured,NAMES
    h,w=v.shape
    weight=np.sin((np.arange(384)+.5)*np.pi/384)**2
    weight[:16]=weight[-16:]=0.
    window=(weight[:,None]*weight).astype('f4')
    total=np.zeros((h,w),'f4')
    fields=np.zeros((len(NAMES),2,h,w),'f4')
    count=0
    for y,x0 in itertools.product(range(0,h-383,128),range(0,w-383,128)):
        sl=np.s_[y:y+384,x0:x0+384]
        valid=v[sl];wt=valid*window
        if not wt.any():continue
        a=measured(x[(slice(None),*sl)],valid)
        for j,k in enumerate(NAMES):
            z=models[k].run([a,a[::-1]])
            ensure(z.shape==(2,384,384) and np.isfinite(z).all(),'Nonfinite mosaic predictions')
            fields[(j,slice(None),*sl)]+=z*wt
        total[sl]+=wt;count+=1
    fields/=np.maximum(total,1.e-10)[None,None]
    ensure(count>0 and not fields[:,:,~v].any(),'No valid mosaic')
    return np.rint(255.*fields.clip(0,1)).astype('u1'),total>0,count

def run(data,src,dst,device,um,weights,shape,yx):
    grid,v,pitch,meta=read_mesh(src)
    size=physical(meta,um)
    ensure(abs(pitch-2.)<1.e-5,'Use a two-voxel TIFXYZ grid')
    if weights:ensure(size is not None and abs(size-9.362)<.03,'Mosaic inference is calibrated on 9.362 micron scans')
    p,n,ok,center=parameterize(grid,v,*shape,center=yx)
    stack,seen=sample_stack(data,p,n,ok)
    ensure(seen.any(),'No measured rays')
    temp=outdir(dst)
    np.savez(temp/'sampling.npz',ct=stack,valid=seen,center_yx=center)
    with np.load(temp/'sampling.npz')as d:ensure(np.array_equal(d['ct'],stack)and np.array_equal(d['valid'],seen),'CT readback failed')
    gray(stack[10],seen).save(temp/'texture.png')
    log=dict(command='panorama',mesh=digest(grid),center_yx=center.tolist(),shape=list(shape),
             measured=int(seen.sum()),sample_sha=sha(temp/'sampling.npz'),voxel_um=size,source_origin=data[1].tolist(),
             mapping='UV center at integer half-shape. Offset per pixel is 0.5 mesh steps. CT depths -10 to 10.',
             note='Review all input mesh warnings independently. These are intensity samples, not a layer identity test.')
    check=Path(src)/'check.png'
    if check.is_file():
        with Image.open(check)as im:flags=np.asarray(im)>0
        ensure(flags.shape==v.shape,'Mismatched warning mask')
        y,x=np.indices(seen.shape,dtype='f4')
        uv=np.stack([.5*(y-y.shape[0]//2)+center[0],.5*(x-x.shape[1]//2)+center[1]])
        warning=nd.map_coordinates(flags.astype('f4'),uv,order=1,prefilter=False)>0.
        Image.fromarray((seen&warning).astype('u1')*255).save(temp/'review.png')
        log['review_pixels']=int((warning&seen).sum())
    if hasattr(data[0],'verify'):log['source_access']=data[0].verify()
    if weights:
        import torch
        from ink14 import engines,checkpoints,NAMES
        with torch.inference_mode():
            models=engines(checkpoints(weights,NAMES),device,True)
            f,mask,c=mosaic(stack,seen,models)
        np.savez(temp/'views.npz',fields=f,measured=mask)
        with np.load(temp/'views.npz')as d:ensure(np.array_equal(d['fields'],f)and np.array_equal(d['measured'],mask),'Score readback failed')
        orders=['ascending','descending']
        for name,a in zip(orders,f.mean(0)):gray(a,mask,(0,255)).save(temp/(name+'.png'))
        log.update(readers=NAMES,orders=orders,blocks=c,scores_sha=sha(temp/'views.npz'),values='model,order,y,x. Divide by 255 for raw response.')
    save(temp/'notes.json',log)
    commit(temp,dst)
    return log
