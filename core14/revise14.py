"""Propose a complete registered replacement without changing the original grid or its support."""
from pathlib import Path
import numpy as np
import review14,axiswide14,fixed14,guidenet,relax
from inspect14 import snapshot
from io14 import ensure,read_mesh,write_mesh,sha,digest,physical,check_points

def decode(ct,rail,model,rapid):
    base,n=fixed14.plane(ct,rail)
    height,p=axiswide14.predict(ct,base,n,rail,model,None,'ct',rapid)
    return base,n,height,p

def measured(base,n,height,shape,origin):
    q=base+height[...,None]*n
    valid=np.isfinite(q).all(-1)&((q>=0)&(q<=np.asarray(shape)[::-1]-1)).all(-1)
    return np.where(valid[...,None],q+origin,-1.).astype('f4'),valid

def proposal(ct,org,decoded,mesh,v):
    b,n,h,p=decoded
    prior=review14.verify(ct,mesh-org,v,b,n)
    score,ij,values=review14.field(p,prior,v)
    new,good=measured(b,n,h,ct.shape,org)
    eligible=bool(good[v].all())
    if not eligible:new=mesh.copy()
    new[~v]=-1.
    updated=review14.verify(ct,new-org,v,b,n)
    ensure(np.array_equal((new>=0).all(-1),v),'A proposal cannot change support')
    return new,prior,updated,dict(eligible=eligible,score=score,yx=list(ij),xyz=mesh[ij].tolist(),
             after=new[ij].tolist(),supported=int(v.sum()),lost_if_applied=int((v&~good).sum()))

def command(data,marks,src,out,device,rapid,um):
    ct,org,cover=data
    ensure(cover is None or cover.all(),'Use a complete CT volume')
    rail=check_points(marks,data,margin=5)
    old,mask,step,meta=read_mesh(src)
    ensure(abs(step-2.)<1e-5,'Expected a two-voxel grid')
    path=Path(__file__).resolve().parent/'direct-6400.npz'
    decoded=decode(ct,rail,guidenet.load(path,device),rapid)
    proposed,before,after,entry=proposal(ct,org,decoded,old,mask)
    ensure(entry['eligible'],'This would remove part of the source. No replacement proposed.')
    changed=mask&(proposed!=old).any(-1)
    ensure(changed.any(),'The source already matches this proposal')
    shift=np.linalg.norm(proposed-old,axis=-1)
    risk=shift>4.
    _,bad,danger=relax.quality(np.where(mask[...,None],proposed,np.nan))
    for i,j in np.ndindex(2,2):risk[i:i+len(bad),j:j+bad.shape[1]]|=danger
    patch=dict(index=np.argwhere(changed),before=old[changed],after=proposed[changed],original=np.array(digest(old)),
               updated=np.array(digest(proposed)),spacing=np.asarray(step),warnings=risk[changed])
    report=dict(command='revise',input_hash=digest(old),weights=sha(path),marks=marks.tolist(),
       review_only=True,source=Path(src).name,review=entry,bad_quads=int(bad.sum()),origin=org.tolist(),
       shifts_over_four=int((shift>4).sum()),maximum=float(shift.max()),rapid=rapid)
    def draw(folder,g,v):
        info=review14.emit(folder,decoded[3],before,mask,old,label='Check source')
        ensure(info['xyz']==entry['xyz'],'Different review marker')
        snapshot(data,np.asarray(entry['xyz']),marks=np.asarray([entry['xyz']]),previous=old)(folder,g,v)
        np.savez(folder/'depths.npz',before=before,after=after,valid=v)
    return write_mesh(out,proposed,step,report,flags=risk,change=patch,proof=draw,um=physical(meta,um))
