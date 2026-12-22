"""Grow a TIFXYZ patch and review a registered 384-pixel window around the four input marks."""
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image
import torch
import io14,inspect14,crossed14,bent14,curved14,recto_action as rc,revisit14 as revisit
from io14 import ensure,save,digest,sha
def render(data,src,dest,center,net=None):
    """Reopen exported coordinates, using only complete CT neighborhoods and measured surface cells."""
    grid,valid,spacing,meta=io14.read_mesh(src)
    ensure(abs(spacing-2.)<=1.e-6,'Use a two-voxel grid')
    center=np.asarray(center,float)
    ensure(center.shape==(2,)and np.isfinite(center).all()and (center>=0).all()and (center<valid.shape).all(),'Invalid chart center')
    p,n,mask=revisit.src.local(grid,valid,center)
    p=p.astype('f8')
    mask&=revisit.valid_boxes(data,np.floor(p-12),np.floor(p+12)+1)
    inside=nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]>24
    payload=np.zeros((25,384,384),'u1')
    if mask.any():payload[:,mask]=revisit.sample(data,p[mask],n[mask].astype('f8'))
    summary=dict(measured=int(mask.sum()),interior=int(inside.sum()),grid=digest(grid),
                 center=center.tolist(),source_ct=digest(payload),chart=digest(mask),
                 description='UV steps of half a grid cell. CT slices −12 through +12. Zero marks missing data. Native zeros inside are clamped to 1 for the reader.')
    with Image.open(src/'check.png')as im:raw=np.asarray(im)>0
    ensure(raw.shape==valid.shape,'Review shape')
    y,x=np.indices(mask.shape,dtype='f4')
    uv=np.stack([.5*(y-192)+center[0],.5*(x-192)+center[1]])
    warnings=mask&(nd.map_coordinates(raw.astype('f4'),uv,order=1,prefilter=False)>0)
    dst=io14.outdir(dest)
    inspect14.gray(payload[12],mask).save(dst/'texture.png')
    Image.fromarray(warnings.astype('u1')*255).save(dst/'review.png')
    summary.update(flagged=int(warnings.sum()))
    arrays=dict(ct=payload,valid=mask,inside=inside,warning=warnings,yx=center)
    if net is not None and mask.any():
        fields=revisit.score(net,payload,mask)
        strict=revisit.src.direction(fields)
        arrays.update(fields=fields,strict=strict)
        evidence=strict.any(0)&inside
        summary.update(strict=int(evidence.sum()),unflagged=int((evidence&~warnings).sum()),
            largest=revisit.src.big(evidence),orders=['descending','ascending'],views=['center','lower_rotated',
            'higher_rotated','center_rotated','permuted_depth'],scale=255,
            caution='Signal candidates only. A score does not identify the sheet or a readable character.')
        for k,direction in enumerate(summary['orders']):
            inspect14.gray(fields[0,k],mask,(0,255)).save(dst/(direction+'.png'))
        Image.fromarray(evidence.astype('u1')*255).save(dst/'responses.png')
    with (dst/'native.npz').open('xb')as f:np.savez(f,**arrays)
    with np.load(dst/'native.npz',allow_pickle=False)as out:
        ensure(set(out.files)==set(arrays)and all(np.array_equal(out[k],v)for k,v in arrays.items()),'Rendering changed on disk')
    summary['sha']=sha(dst/'native.npz')
    save(dst/'render.json',summary)
    io14.commit(dst,dest)
    return summary
def clean(g,flags,ct):
    inside=((g>=0)&(g<np.asarray(ct.shape[::-1])-1.)).all(-1)
    g[~inside]=np.nan
    return g,flags&inside
@torch.inference_mode()
def command(data,a,device):
    from scatter_action import points
    marks=points(a.marks,a.collection)
    ensure(len(marks)==4,'Choose four ordered marks, approximately 16 voxels apart along this sheet')
    ensure(a.volume.strip()and not any(t in a.volume for t in '/\\'),'Use the CT volume ID')
    ct,org,support=data
    q=io14.check_points(marks,data)
    m=bent14.LocalModel(rc.load(device))
    g,flags,log,other=crossed14.build(ct,q,curved14.run,m,a.width,half=False,support=support)
    g,flags=clean(g,flags,ct)
    ensure(np.isfinite(g).any(),'No supported surface')
    center=(np.asarray(g.shape[:2])//2).tolist()
    log.update(inside=int(np.isfinite(g).all(-1).sum()),center=center)
    # Generated guide positions are crop-local in the internal log. Include the origin explicitly.
    report=dict(command='grow',clicks=marks.tolist(),trace=log,origin=org.tolist(),model=sha(rc.MODEL),review_mask=digest(flags),
                review='Warnings include local deformation and disagreement between two routes. Agreement does not certify identity.')
    dest=io14.outdir(a.out)
    surface=dest/'surface.tifxyz'
    meta=dict(volume=a.volume,coordinates=dict(volume_uuid=a.volume,scale_factor=1.))
    proof=inspect14.snapshot(data,marks.mean(0),marks,size=384)
    io14.write_mesh(surface,g+org,2.,report,um=a.um,flags=flags,proof=proof,source_meta=meta)
    out,ok,spacing,reg=io14.read_mesh(surface)
    expected=((np.asarray(g.shape[:2])//2)[None]+np.stack([np.zeros(4,int),np.arange(-12,13,8)],1)).T
    ensure(np.array_equal(out[tuple(expected)],marks.astype('f4')),'Input marks changed')
    net,signature=revisit.engine(a.weights,device)if a.weights is not None else(None,None)
    scene=render(data,surface,dest/'window',center,net)
    record=dict(command='grow',valid=int(ok.sum()),warning=int(flags.sum()),reader=signature,
                center=center,placement=log['mode'],details=scene)
    if hasattr(ct,'verify'):record['source_access']=ct.verify()
    save(dest/'summary.json',record)
    io14.commit(dest,a.out)
    return record
