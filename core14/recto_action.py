"""Trace or inspect a 2-voxel strip, and offer a support-preserving manual revision."""
from pathlib import Path
import uuid
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import fixed14,recto14 as net,review14,revise14,relax
from inspect14 import snapshot
from io14 import ensure,physical,check_points,sha,save,digest,read_mesh,outdir,commit,write_mesh
MODEL=Path(__file__).resolve().parent/'recto-joint.npz'
CTRL=MODEL.with_name('recto-ct.npz')
RULES={'Recto':('ct','mean'),'Plain':('ct','interval'),'Mass':('density','interval'),'Axis':('direction','interval')}
def load(device,name='Recto'):
    f=CTRL if name=='Plain'else MODEL
    ensure(sha(f)==('106bc45aa8a73a1ee073f268228fa3a06e13b2ce81a3f837cbf589ec3a1bb531' if f==CTRL
                 else '4dc8bede0f9ae48c00f5564d81eba4ec657f4eab08589de529684c57eaeaa9a3'),'Unexpected recto weights')
    return net.load(f,device)
@net.torch.inference_mode()
def decode(ct,rail,model,name='Recto',field=None):
    mode,rule=RULES[name]
    device=next(model.parameters()).device
    b,n=fixed14.plane(ct,rail)
    vol=net.torch.as_tensor(np.require(ct,requirements=['C','W']),device=device)[None]
    base,axis,marks=net.assemble(b,n,rail,device)
    prob=net.posterior(vol,base,axis,marks,model,mode,field,4)
    h,_=net.decode(prob,rule)
    height=h[0].cpu().numpy()
    # Preserve all four native clicks even with a broad or ambiguous posterior.
    height[32,marks[0].bool().cpu().numpy()]=0.
    return b,n,height,prob[0].cpu().numpy()

def mass(p,h):
    """Posterior mass within four voxels. Integrate partial 2-voxel bins."""
    ensure(p.shape==h.shape+(65,),'Posterior does not match the surface')
    diff=np.abs(np.arange(-64.,65.,2.)-h[...,None])
    return np.where(np.isfinite(h),np.sum(p*np.clip((5.-diff)*.5,0.,1.),-1),0.)
def priority(p,prior,updated,valid):
    keep=valid.copy()
    keep[32]=False
    ensure(keep.any()and np.isfinite(prior[keep]).all()and np.isfinite(updated[keep]).all(),'No supported off-line proposal')
    a=mass(p,prior);b=mass(p,updated)
    change=np.where(keep,b-a,0.)
    values=np.maximum(change,0.)
    pos=np.where(keep,ndi.gaussian_filter(values,.7,mode='nearest'),-1.)
    ij=tuple(map(int,np.unravel_index(np.argmax(pos),pos.shape)))
    return float(change.sum()),ij,change,a,b
def proposal(ct,org,decoded,mesh,v):
    b,n,h,p=decoded
    prior=review14.verify(ct,mesh-org,v,b,n)
    new,good=revise14.measured(b,n,h,ct.shape,org)
    eligible=bool(good[v].all())
    if not eligible:new=mesh.copy()
    new[~v]=-1.
    updated=review14.verify(ct,new-org,v,b,n)
    ensure(np.array_equal((new>=0).all(-1),v),'A revision cannot change support')
    score,ij,_,a,c=priority(p,prior,updated,v)
    return new,prior,updated,dict(eligible=eligible,score=score,yx=list(ij),xyz=mesh[ij].tolist(),after=new[ij].tolist(),
            prior_mass=float(a[ij]),proposed_mass=float(c[ij]),supported=int(v.sum()),lost_if_applied=int((v&~good).sum()))
def emit(folder,decoded,old,v,prior,updated,entry):
    xyz=entry['xyz']
    p=decoded[-1]
    score,ij,change,a,b=priority(p,prior,updated,v)
    ensure(score==entry['score']and list(ij)==entry['yx']and old[ij].tolist()==xyz,'Different review marker')
    save(folder/'review.json',dict(entry,units='signed total change in model mass within four voxels',review_only=True))
    rec=dict(uuid=str(uuid.uuid4()),name='Inspect source surface',color=[.99,.46,.08],
             points={'1':dict(p=xyz,creation_time=0,wind_a=None)},metadata=dict(winding_is_absolute=False))
    save(folder/'review-points.json',dict(vc_pointcollections_json_version='1',collections={'1':rec}))
    np.savez(folder/'depths.npz',before=prior,after=updated,valid=v)
    np.savez(folder/'risk.npz',priority=change.astype('f4'),valid=v,before=a.astype('f4'),after=b.astype('f4'))
    Image.fromarray(np.clip(change*255,0,255).astype('u1')).save(folder/'priority.png')
def command(action,data,marks,src,out,device,um):
    ct,org,cover=data
    ensure(cover is None or cover.all(),'The fixed grid needs a complete CT crop')
    rail=check_points(marks,data,margin=5)
    decoded=decode(ct,rail,load(device))
    base,n,h,p=decoded
    report=dict(command=action,mode='recto',origin=org.tolist(),weights=sha(MODEL),marks=marks.tolist(),
                device=device,views=4,rule='posterior mean',review_only=True)
    patch=None
    if action=='trace':
        mesh,mask=revise14.measured(base,n,h,ct.shape,org)
        support=mass(p,h)
        risk=~mask|(support<.5)
        def draw(folder,g,v):
            snapshot(data,marks.mean(0),marks=marks)(folder,g,v)
            np.savez(folder/'depths.npz',height=h,mass=support,valid=v)
    else:
        old,mask,step,meta=read_mesh(src)
        ensure(abs(step-2.)<1.e-5,'Expected two voxels between samples')
        um=physical(meta,um)
        mesh,before,after,entry=proposal(ct,org,decoded,old,mask)
        shift=np.linalg.norm(mesh-old,axis=-1)
        report.update(input_hash=digest(old),source=Path(src).name,review=entry,shifts_over_four=int((shift>4).sum()),
                      maximum=float(shift.max()))
        def draw(folder,g,v):
            emit(folder,decoded,old,v,before,after,entry)
            snapshot(data,np.asarray(entry['xyz']),marks=np.asarray([entry['xyz']]),previous=old)(folder,g,v)
        if action=='review':
            dest=outdir(out)
            draw(dest,mesh,mask)
            save(dest/'rc14.json',report)
            commit(dest,out)
            return report
        ensure(action=='revise'and entry['eligible'],'This would remove source points. No replacement proposed.')
        changed=mask&(mesh!=old).any(-1)
        ensure(changed.any(),'The source already matches the proposal')
        risk=(shift>4.)|(mass(p,after)<.5)
        patch=dict(index=np.argwhere(changed),before=old[changed],after=mesh[changed],original=np.array(digest(old)),
                   updated=np.array(digest(mesh)),spacing=np.asarray(step))
    valid,bad,danger=relax.quality(np.where(mask[...,None],mesh,np.nan))
    for i,j in np.ndindex(2,2):risk[i:i+len(bad),j:j+bad.shape[1]]|=danger
    if patch is not None:patch['warnings']=risk[changed]
    report.update(bad_quads=int(bad.sum()),complete_quads=int(valid.sum()))
    return write_mesh(out,mesh,2.,report,flags=risk,change=patch,proof=draw,um=um,
                      source_meta=meta if action!='trace'else None)
