"""Offline surface proposals. No command edits its input."""
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage as nd
from io14 import ensure,sha,digest,read,save,check_points,write_mesh,read_mesh,physical,outdir,commit
from inspect14 import snapshot
import guidenet,sheet,front14,relax
import fastfield,refine14,stability14,tifxyz_infill
from fair import geometry_check
from collision import reject_contacts
here=Path(__file__).resolve().parent
def geometry_model(device,matched=False):
    return guidenet.load(here/('plain31'if matched else'native-guide')/'guide-16000.npz',device)
def operators(path):
    value=read(path)
    return np.asarray(value['marks']if isinstance(value,dict)else value,dtype=float)
def trace(data,line,network,*,mode='front',width=96):
    ct,origin,cover=data
    rail=check_points(line,data,margin=5)
    if mode=='patch':
        from ribbon import present
        from rectify import densify
        g,n=sheet.directions(ct,rail)
        loc=densify(g)[...,None,:]+np.arange(-32,33)[:,None]*n
        ensure(present(loc,ct,cover),'Missing CT within the requested 4-point patch')
        a=sheet.trace(ct,rail,network,cost=16.)
        flags=np.zeros(a.shape[:2],bool)
        return a+origin,flags,1
    if mode=='front':fn=front14.run
    elif mode=='strip':
        import ribbon
        return _strip(data,rail,network,width,ribbon)
    else:raise ValueError('Unknown trace method')
    a,w,v,n=fn(ct,rail,network,width=width,support=cover,half=True)
    ensure(np.allclose(a[len(a)//2,::8],rail),'Insufficient context at one of the marks')
    return a+origin,w,n
def _strip(data,rail,net,width,ribbon):
    a,w,v,n=ribbon.run(data[0],rail,net,half=width,support=data[2])
    ensure(np.allclose(a[len(a)//2,::8],rail),'Insufficient measured support along the operator line')
    return a+data[1],w,n
def occupancy(net,input_ct,device):
    # Use a single 256 cubed native crop, avoiding seam predictions.
    import volume
    ensure(input_ct.shape==(256,256,256),'The occupancy model requires a 256 cubed crop')
    ensure(torch.device(device).type=='cuda','The optional occupancy check needs CUDA')
    m=volume.load(here/'native-model/sheet-2000.npz')
    torch.cuda.empty_cache()
    previous=torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic=False
    try:return np.rint(volume.dense(m,input_ct,None)*255).astype('u1')
    finally:torch.backends.cudnn.deterministic=previous
def trace_cmd(data,marks,out,mode,width,device,matched,core,um,rapid=False):
    ensure(not rapid or mode=='wide','Fused sampling applies to wide traces only')
    if mode=='wide':
        ensure(width==64 and matched and not core,'Wide tracing is fixed to the original 31-region training set at ±64')
        import fixed14,review14
        ct,org,cover=data
        ensure(cover is None or cover.all(),'Fixed rays need a complete CT crop')
        rail=check_points(marks,data,margin=5)
        b,axis=fixed14.plane(ct,rail)
        long_model=guidenet.load(here/'wide-5200.npz',device)
    net=geometry_model(device,matched)
    if mode=='wide':
        if rapid:
            from rapid14 import propose
        else:propose=fixed14.propose
        h,disagreement,n,post=propose(ct,b,axis,rail,net,long_model)
        mesh=b+h[...,None]*axis
        valid=((mesh>=0.)&(mesh<=np.array(ct.shape[::-1])-1.)).all(-1)
        raw=np.where(valid[...,None],mesh+org,np.nan)
        flag=(disagreement>4.)|~valid
    else:raw,flag,n=trace(data,marks,net,mode=mode,width=width)
    if mode in ('patch','wide'):
        ensure(not core,'Core adjustment is defined on a regular advancing grid')
        a=raw.copy();okay=np.isfinite(a).all(-1)
    else:a,okay=relax.protect(raw,flag)
    if core:
        import core_shift
        ct,origin,support=data
        ensure(support is None or support.all(),'Occupancy projection requires complete CT')
        field=occupancy(net,ct,device)
        g=a-origin
        a=core_shift.settle(g,core_shift.sample(g,field),limit=2.,contact=.4)+origin
    # Export a QC mask without silently removing observations.
    valid,bad,danger=relax.quality(a)
    risk=flag|~okay
    for i,j in np.ndindex(2,2):risk[i:i+len(bad),j:j+bad.shape[1]]|=danger
    audit=dict(command='trace',mode=mode,marks=marks.tolist(),matched=matched,core=core,tiles=int(n),rapid=rapid,
               bad_quads=int(bad.sum()),complete_quads=int(valid.sum()),origin=data[1].tolist(),device=device)
    def draw(p,g,v):
        snapshot(data,marks.mean(0),marks=marks)(p,g,v)
        np.savez(p/'before-regularization.npz',xyz=raw,flag=flag)
        if mode=='wide':
            review14.emit(p,post,h,v,g)
            np.save(p/'disagreement.npy',disagreement.astype('f4'))
        if hasattr(data[0],'verify'):save(p/'access.json',data[0].verify())
    return write_mesh(out,a,2.,audit,um=um,flags=risk,proof=draw)
@torch.inference_mode()
def follow(data,marks,out,device,um,mode='cross',width=176,villa=None,sd2=None):
    """Trace across the original guide then along it. Do not supply further marks."""
    ensure(marks.shape==(4,3),'Use four ordered XYZ marks on the same sheet')
    ensure(48<=width<=512 and width%16==0,'Choose a multiple of 16 from 48 to 512')
    net=geometry_model(device)
    ct,org,support=data
    line=check_points(marks,data,5)
    profile=mode in ('density','appearance','joint')
    profiled=None
    if profile:
        ensure(width==128 and device=='cpu','Use CPU and half width 128 for the calibrated profile run')
        ensure(isinstance(ct,np.ndarray) and (support is None or support.all()),'Supply a complete dense CT crop for profile matching')
        ensure(min(ct.shape)>=128,'Need at least 128 voxels per dimension')
        if mode!='density':ensure(villa is not None and sd2 is not None,'Both --villa and --sd2 are required')
    def run(rail,width):
        a,f,_,n=front14.run(ct,rail,net,width=width,support=support,half=True)
        ensure(np.allclose(a[width//2,::8],rail),'Insufficient guide support')
        g,ok=relax.protect(a,f)
        ensure(np.allclose(g[width//2,::8],rail),'The initial anchor moved')
        return g,f|~ok,n
    g,f,n=run(line,64)
    guide=g[32+8*np.arange(-3,3),8]
    ensure(np.isfinite(guide).all() and np.allclose(guide[3],line[1]),'No measured cross-guide through the second point')
    if mode=='cross':
        a,risk,m=run(guide,width)
    else:
        from constraints14 import extend
        a,risk,m=extend(ct,net,g,'texture' if profile else mode,width,support)
        if profile:
            import lasagna14
            provider=lasagna14.initialize(villa,sd2)if mode!='density'else None
            initial=a
            a,profiled=lasagna14.correct(ct,a,provider,mode)
            shift=front14.norm(a-initial)
            risk=risk|(shift>4.)
            profiled.update(changed=int((shift>1.e-6).sum()),large=int((shift>4.).sum()),peak=float(np.nanmax(shift)))
            if provider:profiled.update(checkpoint=lasagna14.WEIGHT,source=lasagna14.SOURCES)
        ensure(np.array_equal(a[width//2+np.array([-8,0,8,16]),24],line),'Original marks moved')
    valid,bad,warn=relax.quality(a)
    temp=outdir(out)
    audit=dict(command='follow',mode=mode,half_width=width,all_marks_fixed=mode!='cross',
               marks=marks.tolist(),device=device,origin=org.tolist(),guide=(guide+org).tolist(),
               bad_quads=int(bad.sum()),complete_quads=int(valid.sum()),tiles=int(m+n),review_only=True)
    if profile:
        audit['profile']=profiled
        np.savez(temp/'before.npz',chart=initial+org,displacement=shift)
        audit['before']=sha(temp/'before.npz')
    first=write_mesh(temp/'cross.tifxyz',g+org,2.,dict(command='follow',stage=1),um=um,flags=f,proof=snapshot(data,marks[1],marks=marks))
    second=write_mesh(temp/'along.tifxyz',a+org,2.,dict(audit,stage=2),um=um,flags=risk,proof=snapshot(data,marks[1],marks=marks))
    np.savez(temp/'track.npz',first=g+org,first_flag=f,guide=guide+org,chart=a+org,risk=risk,n=np.array(n+m))
    with np.load(temp/'track.npz')as z:ensure(np.array_equal(z['chart'],a+org,equal_nan=True),'Error reading chart')
    if hasattr(ct,'verify'):audit['access']=ct.verify()
    report=dict(audit,first=first['mesh_hash'],second=second['mesh_hash'],flagged=second['warnings'],track=sha(temp/'track.npz'))
    save(temp/'follow.json',report)
    commit(temp,out)
    return report
def gap_at(v,y,x):
    ensure(0<=y<len(v)and 0<=x<v.shape[1]and not v[y,x],'Choose a missing vertex')
    components,n=nd.label(nd.binary_fill_holes(v)&~v)
    label=components[y,x]
    ensure(label>0,'The selected position connects to the exterior')
    return components==label
def fill(data,src,yx,out,device,um,rule='auto'):
    g,visible,step,meta=read_mesh(src)
    pitch=physical(meta,um)
    ensure(1<=step<=20.001,'Calibrated grid pitch is 1 to 20 native voxels')
    step=min(20.,step)
    if rule!='geometry':
        ensure(pitch is not None and 8.6<=pitch<=9.4,'CT adjustment expects an 8.64 or 9.36 micron scan')
    h=gap_at(visible,*yx)
    ensure(h.sum()<=2500,'Selected gap is beyond the tested capacity')
    cfg=tifxyz_infill.Config(max_nodes=2500)if step<8 else tifxyz_infill.Config()
    prop=tifxyz_infill.repair(g,cfg,blocked=~(visible|h))
    ensure(np.array_equal(h,prop.inferred),'The geometric solver withheld this patch. No coordinates written.')
    b=prop.xyz
    log=dict(status='geometry only')
    weights,rough=stability14.influence(b,visible,h,step)
    if rule=='tensor':ensure(abs(step-4.)<=1.e-5,'Native tensor correction requires pitch 4')
    if rule in ('auto','tensor')and not np.any(weights>.0001):log.update(status='retained smooth bank')
    elif rule!='geometry':
        ct,org,coverage=data
        model=refine14.read_model(device)
        result,log=fastfield.adjust(model,ct,org,coverage,b,visible,h,step)
        ensure(log['measured']>0,'No measured CT samples at the requested gap')
        if rule in ('auto','tensor'):
            b,score=stability14.blend(b,visible,h,step,result,refine14.verify)
            log.update(score)
        else:b=result
    if rule=='tensor':
        import tensor14
        b,extra=tensor14.refine(data,prop.xyz,b,visible,h)
        log.update(extra)
    ensure(np.array_equal(b[visible],g[visible])and np.isfinite(b[h]).all()and(b[h]>=0).all(),'Invalid proposal')
    geometry,bad,total=geometry_check(b,visible,h,pitch=step)
    contacts,num=reject_contacts(b,visible,h,gap=min(2.,step*.1))
    warnings=geometry|contacts
    if log.get('status')in('geometry fallback','partial context')or not log.get('geometry',True):warnings|=h
    b=b.astype('f4',copy=False)
    rec=dict(command='fill',rule=rule,source=Path(src).name,input_hash=digest(g),count=int(h.sum()),index=list(map(int,yx)),
             corners=int(total),suspect_quads=int(bad),possible_contacts=int(num),
             midpoint_deviation=rough,adjustment=log,review_only=True)
    arr=dict(index=np.argwhere(h),before=g[h],after=b[h],original=np.array(digest(g)),updated=np.array(digest(b)),
             spacing=np.asarray(step),warnings=warnings[h])
    proof=snapshot(data,b[h].mean(0),previous=g,focus=h)if data is not None else None
    return write_mesh(out,b,step,rec,flags=warnings,change=arr,um=pitch,proof=proof,source_meta=meta)
def reverse(src,out,redo=False):
    p=Path(src);receipt=read(p/'rc14.json');a,v,spacing,m=read_mesh(src)
    ensure(receipt.get('mesh_hash')==digest(a)and receipt.get('patch_hash')==sha(p/'change.npz'),'This copy or receipt changed')
    if 'meta_hash'in receipt:ensure(receipt['meta_hash']==sha(p/'meta.json'),'Surface registration or metadata changed')
    with np.load(p/'change.npz',allow_pickle=False)as z:
        data=dict(z)
    ij=data['index']
    ensure(ij.ndim==2 and ij.shape[1]==2 and ij.dtype.kind in 'ui'and len(ij)>0 and
           (ij>=0).all()and(ij<np.array(v.shape)).all()and len(np.unique(ij,axis=0))==len(ij),'Invalid patch indices')
    ix=tuple(ij.T)
    ensure(abs(spacing-float(data['spacing']))<1e-6,'Grid scale changed')
    before,after=('before','after')if redo else('after','before')
    frm,to=('original','updated')if redo else('updated','original')
    ensure(digest(a)==str(data[frm])and np.array_equal(a[ix],data[before]),'Wrong revision for this operation')
    b=a.copy();b[ix]=data[after]
    ensure(digest(b)==str(data[to]),'Restored coordinates do not match the original receipt')
    warn=np.zeros_like(v)
    if redo:warn[ix]=data['warnings']
    return write_mesh(out,b,spacing,dict(command='redo'if redo else'undo',source=p.name,input_hash=digest(a),review_only=True),
                      flags=warn,change=data,um=m.get('voxel_size_um'),source_meta=m)
def fiber(data,starts,out,device):
    from tracefiber import Follower,image_tensor
    from continuation import path
    if starts.ndim==2:starts=starts[None]
    ensure(starts.ndim==3 and starts.shape[1:]==(3,3)and len(starts)>0,'Supply one or more sets of three ordered positions')
    ct,org,cover=data
    ensure(cover is None or cover.all(),'Use a contiguous measured crop for tracing fibers')
    q=check_points(starts.reshape(-1,3),data,margin=18).reshape(starts.shape)
    net=Follower(c=48)
    with np.load(here/'fiber-14400.npz',allow_pickle=False)as z:net.load_state_dict({k:torch.from_numpy(z[k])for k in z.files})
    net=net.to(device,memory_format=torch.channels_last).eval().requires_grad_(False)
    image=image_tensor(ct,device)
    result=[]
    for i in range(0,len(starts),384):
        xyz,prob,sd=path(net,image,q[i:i+384],slow=.1,rotations=4)
        for j,(points,p,d)in enumerate(zip(xyz,prob,sd)):
            ok=((points>=18)&(points<np.asarray(ct.shape[::-1])-18)).all(1)
            valid=int(ok.cumprod().sum())
            confidence=p[:valid]*np.exp(-d[:valid]**2/4.5)
            result.append(dict(start=starts[i+j].tolist(),path=(points[:valid]+org).tolist(),
                   step_confidence=confidence.tolist(),status='complete'if valid==32 else'CT edge',score=float(np.percentile(confidence,10))if valid else None))
    dest=outdir(out);save(dest/'fibers.json',result);commit(dest,out)
    return dict(paths=len(result),complete=sum(len(r['path'])==32 for r in result))
