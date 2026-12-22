"""Propose a correction on an existing UV grid and keep the previous review mask reversible."""
from pathlib import Path
from PIL import Image
import numpy as np
from io14 import read,save,digest,sha,write_mesh,read_mesh,registration,physical,ensure,check_points
import project14 as project
def identity(meta):
    meta=registration(meta)
    return meta.get('volume',meta.get('coordinates',{}).get('volume_uuid'))
def mask(src,v):
    p=Path(src)/'check.png'
    if not p.is_file():return np.zeros_like(v)
    with Image.open(p)as im:
        ensure(im.mode in ('L','1'),'Use a binary, registered review mask')
        a=np.asarray(im)
    ensure(a.shape==v.shape and np.isin(a,[0,1,255]).all(),'Invalid review mask')
    warn=a>0
    ensure(not(warn&~v).any(),'Review flag outside surface')
    return warn
def project_roi(old,v,q,live,risk,clicks,data=None):
    """Bound intermediate arrays to the physical support of the proposed correction."""
    lo=np.min(q[live],axis=0)-41.
    hi=np.max(q[live],axis=0)+41.
    local=v.copy()
    for i in range(3):local&=(old[...,i]>=lo[i])&(old[...,i]<=hi[i])
    if not local.any():return old.copy(),np.zeros_like(v),dict(reason='Areas do not overlap',changes=0)
    corners=np.argwhere(local)
    roi=tuple(slice(max(0,a-3),b+4)for a,b in zip(corners.min(0),corners.max(0)))
    part,flag,log,_=project.proposals(old[roi],v[roi],q,live,risk,clicks,data)
    new=old.copy()
    warn=np.zeros_like(v)
    new[roi]=part
    warn[roi]=flag
    return new,warn,log
def record(old,new,valid,before,after,step):
    changed=valid&(old!=new).any(-1)
    ensure(np.array_equal(valid,(new>=0).all(-1))and np.array_equal(old[~valid],new[~valid]),'Support or holes changed')
    ensure(not(before&~after).any(),'Review flags cannot be removed')
    return dict(index=np.argwhere(changed),before=old[changed],after=new[changed],
       original=np.asarray(digest(old)),updated=np.asarray(digest(new)),spacing=np.asarray(step),
       warnings=after[changed],flags_before=np.packbits(before),flags_after=np.packbits(after),
       flags_shape=np.asarray(valid.shape))
def reverse(src,out,redo):
    """Use the old format if a patch predates storage of original review flags."""
    import geometry14
    p=Path(src)
    receipt=read(p/'rc14.json')
    if receipt.get('review_version')!=1:return geometry14.reverse(src,out,redo)
    a,v,step,meta=read_mesh(p)
    ensure(digest(a)==receipt['mesh_hash']and sha(p/'change.npz')==receipt['patch_hash']
           and sha(p/'meta.json')==receipt['meta_hash'],'Geometry, change file or coordinates changed')
    with np.load(p/'change.npz',allow_pickle=False)as z:patch=dict(z)
    shape=tuple(patch['flags_shape'])
    ensure(shape==v.shape and abs(step-float(patch['spacing']))<1.e-6,'Different scale or shape')
    ij=patch['index']
    ensure(ij.ndim==2 and ij.shape[1]==2 and ij.dtype.kind in 'iu'and (ij>=0).all()and
           (ij<np.array(v.shape)).all()and len(np.unique(ij,axis=0))==len(ij),'Invalid change indices')
    rows=tuple(ij.T)
    before,after=('before','after')if redo else('after','before')
    prior,later=('original','updated')if redo else('updated','original')
    def warnings(stage):
        key=patch['flags_'+stage]
        ensure(key.dtype==np.uint8 and len(key)==(v.size+7)//8,'Corrupt warning archive')
        return np.unpackbits(key,count=v.size).astype(bool).reshape(shape)
    ensure(digest(a)==str(patch[prior])and np.array_equal(a[rows],patch[before])and
        np.array_equal(mask(p,v),warnings(before)),'The surface or its review mask changed')
    b=a.copy()
    b[rows]=patch[after]
    ensure(digest(b)==str(patch[later])and np.array_equal((b>=0).all(-1),v),'Different restoration')
    return write_mesh(out,b,step,dict(command='redo'if redo else'undo',source=p.name,input_hash=digest(a),
        review_only=True,review_version=1),flags=warnings(after),change=patch,um=meta.get('voxel_size_um'),source_meta=meta)
def run(data,a):
    import inspect14
    from revisit14 import valid_boxes
    old,v,step,meta=read_mesh(a.mesh)
    q,l,spacing,guide=read_mesh(a.proposal)
    linking=identity(meta)
    ensure(linking and linking==identity(guide),'Specify surfaces registered to the same level-zero volume')
    ensure(abs(step-2.)<1.e-6 and abs(spacing-2.)<1.e-6,'Use two-voxel source and proposal grids')
    size=physical(meta,a.um)
    physical(guide,size)
    receipt=read(a.proposal/'rc14.json')
    ensure(receipt.get('command')=='grow'and digest(q)==receipt['mesh_hash'],'Use an unmodified grow result')
    risk=mask(a.proposal,l)
    ensure(digest(risk)==receipt['review_mask'],'Replacement warnings changed')
    old_flags=mask(a.mesh,v)
    clicks=np.asarray(receipt['clicks'])
    check_points(clicks,data)
    updated,flags,report=project_roi(old,v,q,l,risk,clicks,data)
    ensure(report['changes']>0,report.get('reason','No supported correction. Keep the source unchanged.'))
    flags|=old_flags
    change=record(old,updated,v,old_flags,flags,step)
    lo=np.floor(np.minimum(change['before'],change['after'])).astype('i8')
    hi=np.floor(np.maximum(change['before'],change['after'])).astype('i8')+1
    ensure(valid_boxes(data,lo,hi).all(),'Unmeasured CT between current and proposed coordinates')
    focus=v&(old!=updated).any(-1)
    sites=np.linalg.norm(change['after']-change['before'],axis=1)
    i=int(sites.argmax())
    center=change['before'][i]
    proof=inspect14.snapshot(data,center,marks=clicks,previous=old,focus=focus,size=384)
    def show(dst,b,valid):
        proof(dst,b,valid)
        if hasattr(data[0],'verify'):save(dst/'input.json',data[0].verify())
        Image.fromarray(focus.astype('u1')*255).save(dst/'changed.png')
        save(dst/'inspect.json',dict(xyz=center.tolist(),proposal=change['after'][i].tolist(),yx=change['index'][i].tolist()))
    return write_mesh(a.out,updated,step,dict(command='project',review_only=True,review_version=1,
           source=a.mesh.name,input_hash=digest(old),replacement=digest(q),result=report,source_warnings=int(old_flags.sum())),
           um=size,flags=flags,change=change,source_meta=meta,proof=show)
