"""Rank a wide regular chart without moving its surface or loading the instance labels."""
from pathlib import Path
import uuid
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import fixed14,span14,guidenet
from io14 import ensure,save,outdir,commit,read_mesh,check_points,digest,sha
from inspect14 import snapshot

def field(p,h,seen):
    ensure(p.shape==(*h.shape,129,3)and h.shape==seen.shape,'Expected wide-chart geometry')
    # Sample a three-voxel neighbourhood on the competitor channel. Suppress
    # edges where no chosen-layer evidence exists anywhere on that column.
    k=np.clip(np.nan_to_num(h)+64,0,128)
    i=np.floor(k).astype(int)
    frac=k-i
    comp=nd.gaussian_filter1d(p[...,1],.75,axis=2,mode='nearest',truncate=2.)
    def at(j):return np.take_along_axis(comp,j[...,None],axis=2)[...,0]
    foreign=(1-frac)*at(i)+frac*at(np.minimum(128,i+1))
    visible=p[...,2].max(-1)
    values=np.where(seen,(.05+visible)*foreign,0.)
    values[len(h)//2]=0
    score=float(values.sum())
    # Smooth only for locating one representative point. Preserve the rank
    # and individual vertex scores in the returned arrays.
    where=nd.gaussian_filter(values,.7,mode='nearest')
    where=np.where(seen,where,-1.)
    where[len(h)//2]=-1.
    ensure(where.max()>=0,'No noncenter CT support')
    ij=tuple(int(q)for q in np.unravel_index(where.argmax(),where.shape))
    return score,ij,values

def verify(ct,mesh,valid,b,n):
    ensure(mesh.shape==b.shape and valid.shape==b.shape[:2],'TIFXYZ must be the ±64 fixed-ray chart')
    ensure(np.isfinite(mesh[valid]).all()and np.all((mesh[valid]>=-.004)&(mesh[valid]<np.asarray(ct.shape[::-1])-.996)),
           'Output outside supplied CT')
    d=mesh-b
    h=d@n
    residual=np.linalg.norm((d-h[...,None]*n)[valid],axis=-1)
    ensure(np.max(residual)<.004,'TIFXYZ is not on these rays. Verify the guide, CT and crop origin.')
    return np.where(valid,h,np.nan)

def emit(folder,p,h,seen,absolute,*,label='RC14'):
    score,ij,values=field(p,h,seen)
    xyz=absolute[ij].tolist()
    supported=seen&(np.abs(h)<=64)
    item=dict(score=score,yx=list(ij),xyz=xyz,valid=int(seen.sum()),
              beyond=int((seen&~supported).sum()),units='ranking only',surface=label)
    save(folder/'review.json',item)
    rec=dict(uuid=str(uuid.uuid4()),name=label+' review',color=[.99,.46,.08],
             points={'1':dict(p=xyz,creation_time=0,wind_a=None)},metadata=dict(winding_is_absolute=False))
    save(folder/'review-points.json',dict(vc_pointcollections_json_version='1',collections={'1':rec}))
    np.savez(folder/'risk.npz',priority=values.astype('f4'),valid=seen,within_span=supported)
    Image.fromarray(np.minimum(values*255,255).astype('u1')).save(folder/'priority.png')
    return item
def command(data,marks,source,out,device):
    ct,org,cover=data
    ensure(cover is None or cover.all(),'Fixed rays need a complete CT crop')
    rail=check_points(marks,data,margin=5)
    mesh,valid,pitch,meta=read_mesh(source)
    ensure(abs(pitch-2.)<1.e-4,'Expected a two-voxel chart')
    base,n=fixed14.plane(ct,rail)
    h=verify(ct,mesh-org,valid,base,n)
    weights=Path(__file__).resolve().parent/'wide-5200.npz'
    p,_,ok=span14.potentials(ct,base,n,rail,guidenet.load(weights,device))
    p[~ok]=0.
    dest=outdir(out)
    r=emit(dest,p,h,valid,mesh,label=Path(source).stem)
    snapshot(data,np.array(r['xyz']),marks=np.array([r['xyz']]))(dest,mesh,valid)
    result=dict(command='review',mesh_hash=digest(mesh),weights=sha(weights),origin=org.tolist(),**r)
    save(dest/'rc14.json',result)
    commit(dest,out)
    return result
