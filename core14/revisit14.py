"""Revisit same-location V3 responses on two separately seeded CT reconstructions."""
from pathlib import Path
import time,uuid
import numpy as np
from scipy import ndimage as nd
from PIL import Image
import torch
import io14,inspect14,recto_action,starts14 as src,ink14
from io14 import (read_mesh,registration,physical,ensure,sha,save,read,outdir,commit,digest)
from mask_normalize import normalize

def valid_boxes(data,low,high):
    """Both ends inclusive. Never assume that interior blocks exist."""
    ct,org,seen=data
    lo=np.asarray(low,dtype='i8')-org
    hi=np.asarray(high,dtype='i8')-org
    keep=((lo>=0)&(hi<ct.shape[::-1])&(hi>=lo)).all(-1)
    if seen is not None:
        ensure(np.max(hi-lo,initial=0)<128,'Use a smaller support test')
        for j in np.ndindex(2,2,2):
            p=np.where(j,hi[keep],lo[keep])
            keep[keep]=seen[tuple(p[:,::-1].T//128)]
    return keep

def sample(data,p,n):
    ct,org,seen=data
    q=p-org
    result=[]
    for i in range(-12,13):
        r=(q+i*n)[:,::-1].T
        if hasattr(ct,'samples'):v=ct.samples(r,output='u1')
        else:v=nd.map_coordinates(ct,r,order=1,mode='constant',prefilter=False)
        result.append(np.maximum(v,1))
    return np.stack(result)

def render(data,grid,valid,yx):
    center=np.asarray(yx if yx is not None else np.asarray(valid.shape)//2,float)
    ensure(center.shape==(2,)and np.isfinite(center).all()and (center>=0).all()and(center<valid.shape).all(),'Bad chart center')
    p,n,v=src.local(grid,valid,center)
    p=p.astype('f8')
    v&=valid_boxes(data,np.floor(p-12),np.floor(p+12)+1)
    inside=nd.distance_transform_edt(np.pad(v,1))[1:-1,1:-1]>24
    ensure(inside.any(),'No measured interior more than 24 voxels from a gap or edge')
    x=np.zeros((25,384,384),'u1')
    x[:,v]=sample(data,p[v],n[v].astype(float))
    return dict(p=p,n=n,v=v,pixels=x,inside=inside,offset=np.zeros(3),center_yx=center.tolist())

def native_box(data,start,partial=False):
    ct,org,seen=data
    lo=(start-org)[::-1];hi=lo+256
    if (lo<0).any()or(hi>ct.shape).any():return None
    if seen is not None and not partial:
        cells=tuple(slice(a//128,(b-1)//128+1)for a,b in zip(lo,hi))
        if not seen[cells].all():return None
    return ct[tuple(slice(a,b)for a,b in zip(lo,hi))]

def check_overlap(data,start,cube):
    ct,org,seen=data
    off=(start-org)[::-1]
    lo=np.maximum(off,0);hi=np.minimum(off+256,ct.shape)
    ensure((lo<hi).all(),'Supplementary CT disjoint from primary CT')
    count=0
    for z,y,x in np.ndindex(tuple((hi-1)//128-lo//128+1)):
        cell=lo//128+np.array([z,y,x])
        if seen is not None and not seen[tuple(cell)]:continue
        a=np.maximum(lo,cell*128);b=np.minimum(hi,cell*128+128)
        rect=lambda k:tuple(slice(i,j)for i,j in zip(a-k,b-k))
        ensure(np.array_equal(ct[rect(0)],cube[rect(off)]),'Supplementary CT disagrees at the same location')
        count+=int(np.prod(b-a))
    ensure(count>=4096,'Insufficient verified CT overlap')
    return count

def engine(path,device):
    if path.suffix.lower()=='.npz':
        from reader.frozen_reader import ReaderV3
        from faster import Engine
        h=sha(path)
        ensure(h in ('a77f0f8b30d8d2e1216ac70d77470ac495459b9f61c34fccf9bfe3d2d5099263',
           'a11f5abb6b4029584710a0f0895f5a089bb3eb094eca81a33c7c32e4860c5915'),'Use the pinned numeric V3 checkpoint')
        return Engine(ReaderV3(path,device=device),'fp16'if device=='cuda'else'fp32',4),h
    weights=ink14.checkpoints(path,['v3'])
    return ink14.engines(weights,device,False)['v3'],sha(weights['v3'])

def score(net,pixels,v):
    layers={d:normalize(np.where(v[None],np.maximum(pixels[4+d:21+d],1),np.uint8(0)))for d in [0,-1,1]}
    shuffle=np.random.default_rng(358).permutation(17)
    rows=[]
    for d,turn,perm in [(0,False,False),(-1,True,False),(1,True,False),(0,True,False),(0,False,True)]:
        p=layers[d]
        if turn:p=np.rot90(p,1,(1,2))
        both=[p[::-1],p]
        if perm:both=[x[shuffle]for x in both]
        res=src.batch(net,both)
        ensure(np.isfinite(res).all(),'Invalid Reader response')
        if turn:res=np.rot90(res,-1,(1,2))
        rows.append((np.clip(res,0,1)*255).astype('u1'))
    fields=np.stack(rows)
    fields[:,:,~v]=0
    return fields

def start(data,aux,model,rail,center,dest,size,meta):
    if rail is None:return None,dict(status='missing guide')
    org=src.center(rail)
    info=dict(marks=rail.tolist(),origin=org.tolist())
    ct=native_box(data,org)
    if ct is None and aux is not None:
        ct=native_box(aux,org)
        if ct is not None:info['verified_overlap']=check_overlap(data,org,ct)
    if ct is None:return None,dict(info,status='missing CT')
    info['ct_hash']=digest(ct)
    try:b,n,h,_=recto_action.decode(ct,rail-org,model)
    except ValueError as exc:return None,dict(info,status='invalid guide',reason=str(exc))
    raw=b+h[...,None]*n
    valid=np.isfinite(raw).all(-1)&((raw>=0.)&(raw<=255.)).all(-1)
    if not valid.any():return None,dict(info,status='no support')
    grid=np.where(valid[...,None],raw+org,np.nan)
    info.update(nodes=int(valid.sum()),depth_hash=digest(h))
    result=io14.write_mesh(dest,grid,2.,dict(command='revisit',review_only=True,**info),
            um=size,source_meta=meta,proof=inspect14.snapshot((ct,org,None),center,marks=rail,size=256))
    info.update(file=dest.name,mesh_hash=result['mesh_hash'])
    return grid,dict(info,status='computed')

def trace_side(data,aux,model,net,scene,points,rails,side,dest,size,meta):
    payload=scene['pixels'].copy()
    v=scene['v'];covered=np.zeros_like(v);changed=np.zeros_like(v);near=np.zeros_like(v)
    dist=np.full(v.shape,np.nan,'f4')
    normals=np.zeros((*v.shape,3),'f4')
    stats=[]
    y,x=np.mgrid[-16:17,-16:17]
    for i,pt in enumerate(points):
        j,k=pt['y'],pt['x'];at=(j+y,k+x)
        center=scene['p'][j,k]
        grid,entry=start(data,aux,model,rails[i][side],center,dest/f'look-{i+1}-{side+1}.tifxyz',size,meta)
        stats.append(entry)
        if grid is None:continue
        p=scene['p'][at];n=scene['n'][at].astype(float)
        d,nt=src.cross(grid,p.reshape(-1,3),n.reshape(-1,3))
        d=d.reshape(y.shape);nt=nt.reshape(p.shape)
        supported=v[at]&np.isfinite(d)
        ok=supported&(abs(d)<=4.)&((nt*n).sum(-1)>=.7)
        pos=p[ok]+d[ok,None]*n[ok]
        norms=nt[ok]
        if not valid_boxes(data,np.floor(pos-12*abs(norms)),np.floor(pos+12*abs(norms))+1).all():
            entry['status']='missing render'
            continue
        dist[at]=d
        covered[at]=supported
        if not ok.any():
            entry['status']='unregistered'
            continue
        use=(at[0][ok],at[1][ok])
        new=sample(data,pos,norms)
        changed[use]=(new[4:21]!=payload[(slice(4,21),*use)]).any(0)
        payload[(slice(None),*use)]=new
        normals[use]=norms
        near[use]=True
        entry.update(center=bool(ok[16,16]),registered=int(ok.sum()))
    good=near&changed&scene['core']
    fields=score(net,payload,v)if good.any()else np.zeros((5,2,*v.shape),'u1')
    return dict(covered=covered,changed=changed,dist=dist,normals=normals,good=good,
                fields=fields,passes=src.direction(fields)&good),stats

def points_json(centers):
    cols={}
    for i,entry in enumerate(centers,1):
        k=str(i)
        cols[k]=dict(uuid=str(uuid.uuid4()),name=f"Check {k} · "+entry['group'],color=[.98,.64,.21],
            points={k:dict(p=entry['xyz'],creation_time=0,wind_a=None)},metadata=dict(winding_is_absolute=False))
    return dict(vc_pointcollections_json_version='1',collections=cols)

@torch.inference_mode()
def run(data,a,device):
    t0=time.perf_counter()
    grid,valid,pitch,meta=read_mesh(a.mesh)
    size=physical(meta,a.um)
    ensure(size is not None and np.isfinite(size)and size>0,'Supply the scan voxel size in microns')
    ensure(abs(pitch-2.)<1.e-5,'Revisit needs a regular two-voxel grid')
    registration(meta)
    aux=None
    if a.supplement:
        cache=(a.cache_mib or 128)if a.supplement.suffix.lower()=='.json'else None
        aux=io14.ct_input(a.supplement,cache_mib=cache)
    net,weight=engine(a.weights,device)
    model=recto_action.load(device)
    scene=render(data,grid,valid,a.yx)
    v=scene['v']
    fields=score(net,scene['pixels'],v)
    pts,strict,_=src.targets(fields,scene['inside'],2/3)
    if a.focus:
        j,i=a.focus
        ensure(0<=j<384 and 0<=i<384 and scene['inside'][j,i],'Focus outside the measured interior')
        pts=[dict(y=j,x=i,group='manual',order=int(fields[0,:,j,i].argmax()))]
    rails=[src.rails(scene,pt)for pt in pts]
    core=np.zeros_like(v)
    for pt in pts:
        j,i=pt['y'],pt['x']
        core[j-8:j+9,i-8:i+9]=True
    scene['core']=core&scene['inside']
    dest=outdir(a.out)
    items=[trace_side(data,aux,model,net,scene,pts,rails,s,dest,size,meta)for s in (0,1)]
    (u,aa),(w,bb)=items
    same=(strict&u['passes']&w['passes']).any(0)
    opposite=(strict&(u['passes'][::-1]|w['passes'][::-1])).any(0)
    newly=~strict.any(0)&(u['passes']&w['passes']).any(0)
    both=u['good']&w['good']
    far=np.logical_or.reduce([r['covered']&(abs(r['dist'])>8)for r,_ in items])&scene['core']
    ensure(not (same&~both).any()and not(same&opposite).any(),'Invalid response correspondence')
    report=[]
    for k,pt in enumerate(pts):
        j,i=pt['y'],pt['x']
        ix=np.s_[j-8:j+9,i-8:i+9]
        xyz=scene['p'][j,i]
        report.append(dict(pt,xyz=xyz.tolist(),strict=int(strict[:,ix[0],ix[1]].sum()),same=int(same[ix].sum()),
               both=int(both[ix].sum()),far=int(far[ix].sum()),largest=src.big(same[ix]),
               opposite=int(opposite[ix].sum()),recovered=int(newly[ix].sum()),starts=[aa[k],bb[k]]))
    ensure(sum(p['same']for p in report)==int(same.sum()),'Overlapping searches')
    arrays=dict(fields=fields,valid=v,interior=scene['inside'],checked=scene['core'],strict=strict,
                same=same,opposite=opposite,recovered=newly,far=far,both=both)
    for idx,(pack,_)in enumerate(items):
        arrays.update({k+str(idx):val for k,val in pack.items()})
    f=dest/'evidence.npz'
    with f.open('xb')as handle:np.savez_compressed(handle,**arrays)
    with np.load(f,allow_pickle=False)as z:
        ensure(all(np.array_equal(z[k],v,equal_nan=True)for k,v in arrays.items()),'Evidence changed on readback')
    inspect14.gray(scene['pixels'][12],v).save(dest/'texture.png')
    for name,z in [('reversed',fields[0,0]),('stored',fields[0,1]),('changed',both*255),('same',same*255)]:
        Image.fromarray(z.astype('u1')).save(dest/(name+'.png'))
    result=dict(command='revisit',device=device,source=digest(grid),metadata=sha(a.mesh/'meta.json'),pitch_um=size,
           center_yx=scene['center_yx'],orders=['reversed','as stored'],origin=data[1].tolist(),
           measured=int(v.sum()),inside=int(scene['inside'].sum()),high=int(((fields[0].max(0)>=128)&scene['inside']).sum()),
           strict=int(strict.sum()),tried=int((strict&scene['core']).sum()),same=int(same.sum()),both=int(both.sum()),
           opposite=int(opposite.sum()),recovered=int(newly.sum()),far=int(far.sum()),points=report,
           paper_model=sha(recto_action.MODEL),reader=weight,input_samples=digest(scene['pixels']),evidence=sha(f),
           note='The two starts share a scan, a guide chart and surrounding CT. A persistent response alone cannot establish ink or lettering.')
    if abs(size-9.362)>.03:result['warning']='Voxel pitch outside the 9.362 micron primary study'
    for name,d in [('primary',data),('supplement',aux)]:
        if d and hasattr(d[0],'verify'):result[name]=d[0].verify()
    result['seconds']=time.perf_counter()-t0
    save(dest/'review-points.json',points_json(report))
    save(dest/'review.json',result)
    ensure(read(dest/'review.json')==result,'Evidence metadata changed')
    commit(dest,a.out)
    return {k:v for k,v in result.items()if k!='points'}|dict(targets=len(pts))
