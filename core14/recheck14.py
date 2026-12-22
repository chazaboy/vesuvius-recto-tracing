"""Trigger manual-review exports around a suspected mark, using disjoint remote guides."""
from pathlib import Path
import time
from scipy.spatial import cKDTree
from geometry14 import *
from inspect14 import sample

def query_grid(g,valid,indices):
    ij=np.asarray(indices,dtype=float)
    support=nd.map_coordinates(valid.astype('f4'),ij.T,order=1,prefilter=False,mode='constant')>.99999
    ensure(support.all(),'One or more guide positions are unmeasured')
    return np.stack([nd.map_coordinates(a,ij.T,order=1,prefilter=False)for a in g.transpose(2,0,1)],axis=1)
def positions(grid,v,ij):
    k=np.asarray(ij)
    take=lambda p:query_grid(grid,v,k+p)
    a=take([0.,1.])-take([0.,-1.]);b=take([1.,0.])-take([-1.,0.])
    normals=np.cross(a,b)
    ensure(np.all(front14.norm(normals)>.01),'A guide has no reliable normal')
    return take([0.,0.]),front14.unit(normals)
def second(a,limit=56):
    y,x=np.array(a.shape[:2])//2
    for k in range(limit,15,-2):
        idx=y+8*np.arange(k)-4*(k-1)
        if min(idx)<0 or max(idx)>=len(a):continue
        mark=a[idx,x];steps=front14.norm(np.diff(mark,axis=0))
        if np.isfinite(mark).all()and (steps>2.).all()and(steps<31.).all():return mark
    raise ValueError('No supported long guide through the primary trace')
def align(q,risk,axis,marks,n):
    # Find the layer order by registration only at the external guide.
    g=q.copy()
    valid=np.isfinite(g).all(-1)
    a,b,c=relax.quality(g)
    ok=nd.minimum_filter(valid,size=5,mode='constant')
    for j,i in np.ndindex(2,2):ok[j:j+len(c),i:i+c.shape[1]]&=~c
    ensure(ok.any(),'No regular core left')
    h=np.cross(np.roll(g,-2,axis=1)-np.roll(g,2,axis=1),np.roll(g,-2,axis=0)-np.roll(g,2,axis=0))
    h=front14.unit(h)
    d,ix=cKDTree(g[ok]).query(marks)
    cos=(n*h[ok][ix]).sum(-1)
    votes=(d<=6.)&(abs(cos)>.5)
    pos=int((votes&(cos>0)).sum());neg=int((votes&(cos<0)).sum())
    ensure(max(pos,neg)>=4 and max(pos,neg)>=3*min(pos,neg),'No reliable majority at the original guide for layer order')
    sign=1 if pos>=neg else -1
    if axis==0:g=g.transpose(1,0,2);risk=risk.T;sign*=-1
    ax=0 if axis else 1
    if np.nanmedian(np.diff(g,axis=ax)@(marks[-1]-marks[0]))<0:
        g=np.flip(g,ax);risk=np.flip(risk,ax);sign*=-1
    if sign<0:g=np.flip(g,1-ax);risk=np.flip(risk,1-ax)
    return g,risk,[pos,neg]
def tile(q,center,data,size=384):
    # A regular 2-voxel chart is sampled once per CT voxel in the UV plane.
    good=np.isfinite(q).all(-1)
    ensure(good.any(),'No finite surface')
    i=np.argwhere(good)[np.argmin(front14.norm(q[good]-center))]
    r=size//2
    ij=np.mgrid[-r-2:r+2,-r-2:r+2]*.5+i[:,None,None]
    visible=nd.map_coordinates(good.astype('f4'),ij,order=1,prefilter=False)>.99999
    a=np.where(good[...,None],q,-1.)
    grid=np.stack([nd.map_coordinates(z,ij,order=1,prefilter=False)for z in a.transpose(2,0,1)],-1)
    x=(grid[2:-2,4:]-grid[2:-2,:-4])*.25
    y=(grid[4:,2:-2]-grid[:-4,2:-2])*.25
    n=np.cross(x,y);area=front14.norm(n)
    v=nd.minimum_filter(visible,5)[2:-2,2:-2]&(area>.45)&(area<1.7)
    for z in (x,y):v&=(front14.norm(z)>.57)&(front14.norm(z)<1.52)
    normals=front14.unit(n);pos=grid[2:-2,2:-2]
    out=np.zeros((21,size,size),'u1')
    keep=v.copy()
    for t in range(21):
        out[t],valid=sample(data,pos+(t-10)*normals,v)
        keep&=valid
    out[:,~keep]=0
    return out,keep,pos,normals
def recheck(data,src,yx,dst,device,um,reader=None,half_extents=None,arc=False,adaptive=False,*,recto=False):
    run=front14.run
    if recto:
        from curved14 import run
        from bent14 import LocalModel
        from recto_action import load
    elif arc:
        from march14 import run
    mesh,v,pitch,meta=read_mesh(src)
    ensure(abs(pitch-2.)<1e-5,'Recheck requires two-voxel spacing')
    size=physical(meta,um)
    ensure(size is not None and 8.6<=size<=9.4,'Use a registered native 8.64 or 9.36 micron volume')
    if reader is not None:ensure(abs(size-9.362)<.03,'Optional automatic V3 confirmation is calibrated at 9.362 microns')
    if half_extents is not None:
        ensure(len(half_extents)==2 and all(160<=v<=1280 and v%16==0 for v in half_extents),'Expected two multiples of 16 between 160 and 1280')
    center=positions(mesh,v,np.array([yx]))[0][0]
    net=LocalModel(load(device)) if recto else geometry_model(device)
    ct,org,coverage=data
    dest=outdir(dst)
    tags=[];used=set();votes=[]
    plan=[dict(axis=i,sign=s)for i,s in ((0,-1),(1,1),(0,1),(1,-1))]
    start_selection=time.perf_counter()
    if adaptive:
        import guides14
        plan=guides14.choose(mesh,v,yx,center,data)
    duration=time.perf_counter()-start_selection
    for j,path in enumerate(plan):
        axis,sgn=path['axis'],path['sign']
        y,x=yx if axis==0 else yx[::-1]
        at=np.column_stack([np.full(16,y+48*sgn),x+np.arange(-60,61,8)])
        if axis:at=at[:,::-1]
        if adaptive:at=np.asarray(path['ij'])
        markers=set(map(tuple,at))
        if used&markers:raise RuntimeError('Overlapping guide point')
        used.update(markers)
        event=dict(index=j,**path)
        start=time.perf_counter()
        try:
            marks,n=positions(mesh,v,at)
            dist=front14.norm(marks-center)
            ensure(dist.min()>=72,'Guide is folded close to the target')
            event.update(distance=float(dist.min()),marks=marks.tolist())
            h1=496 if half_extents is None else half_extents[1-axis]+64
            h2=432 if half_extents is None else half_extents[axis]
            limit=56 if half_extents is None else half_extents[1-axis]//8
            first,first_risk,_,calls=run(ct,check_points(marks,data,5),net,width=h1,support=coverage,half=not recto)
            ensure(np.allclose(first[h1//2,::8],marks-org),'Missing initialization support')
            longline=guides14.transverse(first,limit)if adaptive else second(first,limit)
            raw,risk,_,count=run(ct,longline,net,width=h2,support=coverage,half=not recto)
            event.update(primary=h1,secondary=h2,guide_count=int(len(longline)))
            q,risk,dots=align(raw+org,risk,axis,marks,n)
            # Keep the unmodified geometry and the orientation for a reproducible second pass.
            np.savez(dest/f'raw-{j}.npz',xyz=q,flags=risk)
            change=relax.quality(q)[2]
            for a,b in np.ndindex(2,2):risk[a:a+len(change),b:b+change.shape[1]]|=change
            u,visible,pos,normal=tile(q,center,data)
            risk_at=nd.distance_transform_edt(np.pad(visible,1))[1:-1,1:-1]<=24
            radius=np.mgrid[-8:9,-8:9].reshape(2,-1).T
            base,bn=positions(mesh,v,radius*.5+np.asarray(yx))
            interior=visible&~risk_at
            ensure(interior.any(),'Insufficient interior to register')
            delta,ind=cKDTree(pos[interior]).query(base)
            aligned=(delta<=4)&((normal[interior][ind]*bn).sum(1)>=.7)
            details=dict(index=j,guide_votes=dots,registered=int(aligned.sum()),rays=int(calls+count),arc=arc)
            if recto:details.update(recto=True,half=False)
            p=dest/f'view-{j}.tifxyz'
            write_mesh(p,q,2.,dict(command='recheck',**details),flags=risk,um=size,proof=snapshot(data,center,marks=marks))
            np.savez(dest/f'guide-{j}.npz',xyz=first+org,flag=first_risk,secondary=longline+org)
            np.savez(dest/f'window-{j}.npz',ct=u,valid=visible,inside=interior,distance=delta,supported=aligned)
            event.update(details)
            if reader is not None:
                from ink14 import evidence,strict
                f=evidence(reader,u,visible)
                m=strict(f,interior)
                result=m[:,interior][:,ind]&aligned
                np.savez(dest/f'fields-{j}.npz',fields=f,votes=result)
                votes.append(result)
                event['same_order_counts']=result.sum(1).tolist()
            event['success']=True
        except ValueError as exc:event.update(success=False,reason=str(exc))
        event['seconds']=time.perf_counter()-start
        tags.append(event)
    summary=dict(command='recheck',arc=arc,adaptive=adaptive,planned=len(plan),selection_seconds=duration,
     source=digest(mesh),target=center.tolist(),views=tags,completed=sum(t['success']for t in tags),
     all_four=np.logical_and.reduce(votes).sum(1).tolist()if len(votes)==4 else None,
     message='Inspect all views. Measurements share one scan. Repeated responses do not identify letters.')
    if recto:summary.update(recto=True,half=False)
    if hasattr(data[0],'verify'):summary['source_access']=data[0].verify()
    save(dest/'review.json',summary)
    commit(dest,dst)
    return summary
