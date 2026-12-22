"""One-command local repair, native reslice, QC and optional reader review."""
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from io14 import ensure,sha,read_mesh,digest,write_mesh,physical,save,commit,outdir
import geometry14 as sheet
from conform14 import dense
from recheck14 import tile
from inspect14 import snapshot
def restore(data,src,yx,out,device,um,weights=None,rule='auto'):
    mesh,valid,pitch,meta=read_mesh(src)
    size=physical(meta,um)
    ensure(abs(pitch-20.)<1.e-5,'Use a 20-voxel TIFXYZ grid')
    ensure(size is not None and 8.6<=size<=9.4,'A known 8.64 or 9.36 micron voxel size is required')
    hole=sheet.gap_at(valid,*yx)
    indices=np.argwhere(hole)
    center=(indices.max(0)+indices.min(0))//2
    y,x=center
    ensure(np.all(center>=6) and np.all(center+6<valid.shape),'Provide six rows and columns of context around the gap center')
    ensure(np.all(abs(indices-center)<=4),'Use one central gap within nine by nine coarse nodes')
    roi=np.s_[y-6:y+7,x-6:x+7]
    ensure((valid|hole)[roi].all(),'Another hole or an open edge enters the 13 x 13 bank')
    temp=outdir(out)
    path=temp/'patch.tifxyz'
    rec=sheet.fill(data,src,yx,path,device,size,rule)
    b,observed,_,m=read_mesh(path)
    coarse=b[roi];a=dense(coarse)
    ensure(np.array_equal(a[::10,::10],coarse)and np.array_equal(mesh[valid],b[valid]),'Changed original anchor')
    ok,bad,flags=sheet.relax.quality(a)
    warn=np.zeros(a.shape[:2],bool)
    for j,i in np.ndindex(2,2):warn[j:j+120,i:i+120]|=flags
    if (path/'check.png').exists():
        with Image.open(path/'check.png')as im:extra=np.asarray(im)[roi]>0
        warn[::10,::10]|=extra
    q=write_mesh(temp/'dense.tifxyz',a,2.,dict(command='restore',source=rec['mesh_hash'],row_col=(center-6).tolist(),bad=int(bad.sum())),
               um=size,flags=warn,proof=snapshot(data,b[y,x],previous=mesh[roi]))
    ct,v,pos,n=tile(a,b[y,x],data)
    interior=nd.distance_transform_edt(np.pad(v,1))[1:-1,1:-1]>8
    ensure(interior.any(),'No fully sampled neighborhood')
    f=temp/'window.npz'
    np.savez(f,ct=ct,valid=v,inside=interior,xyz=pos,normal=n)
    with np.load(f)as z:ensure(np.array_equal(z['ct'],ct)and np.array_equal(z['inside'],interior),'Window write error')
    note=dict(command='restore',source=digest(mesh),center=center.tolist(),target_xyz=b[y,x].tolist(),coarse=rec['mesh_hash'],dense=q['mesh_hash'],
              warnings=int(warn.sum()),inferred=int(hole.sum()),measured=int(v.sum()),interior=int(interior.sum()),window=sha(f),orders=None,
              note='Preview only. Warnings do not equal confirmed wrong wraps. The grid between measured anchors is an interpolation.')
    if weights:
        from ink14 import engines,checkpoints,inference,NAMES
        paths=checkpoints(weights,NAMES)
        models=engines(paths,device,False)
        scores,seen=inference(ct,v,models,NAMES)
        p=temp/'rank.npz'
        np.savez(p,scores=scores,valid=v,measured=seen)
        with np.load(p)as z:ensure(np.array_equal(scores,z['scores']),'Bad score readback')
        note.update(orders=['ascending','descending'],readers=NAMES,calls=seen.astype(int).tolist(),scores=sha(p),
                    score_count_above_half=[int(((m>=.5)&interior).sum())for m in scores])
        for name,z in zip(note['orders'],scores):
            rgb=np.repeat((255*z).round().astype('u1')[...,None],3,axis=-1)
            rgb[~v]=[30,48,62]
            Image.fromarray(rgb).save(temp/(name+'.png'))
    save(temp/'restore.json',note)
    commit(temp,out)
    return note
