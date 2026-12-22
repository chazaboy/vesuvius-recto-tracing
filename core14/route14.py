"""Physical distance calibration for a five-section ScrollJoin walk.
Original moving-tilt estimator by Muhittin Yılmazer. See SCROLLJOIN-MIT.txt.
"""
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from ribbon_source import TraceField,unpack_slab
from io14 import save,read,outdir,commit,ensure,sha

def metric(path):
    if path.ndim!=3 or path.shape[1]<16 or path.shape[-1]!=2 or not np.isfinite(path).all():
        raise ValueError('Expected measured paths as N x steps x 2')
    p=np.pad(path,((0,0),(12,12),(0,0)),mode='reflect',reflect_type='odd')
    a=gaussian_filter1d(p,2.5,axis=1,mode='nearest')[:,12:-12]
    a[:,0]=path[:,0];a[:,-1]=path[:,-1]
    length=np.pad(np.cumsum(np.linalg.norm(np.diff(a,axis=1),axis=-1),1),((0,0),(1,0)))
    return a,length

def calibrated(path,retain_ends=False):
    shape,d=metric(path)
    ticks=np.arange(0,1025,4)
    ok=d[:,-1]>=1024.
    if retain_ends:ok=d[:,-1]>0
    profiles=[]
    for p,s in zip(shape,d):
        use=np.r_[True,np.diff(s)>1.e-9]
        if not use.any():raise ValueError('Empty curve')
        x=ticks*(s[-1]/1024. if retain_ends else 1.)
        profiles.append(np.stack([np.interp(x,s[use],v[use])for v in p.T],1))
    return np.asarray(profiles),ok,d[:,-1]

def track(slab,tail,tip,diagnostic=False):
    a=np.asarray(tail,float);b=np.asarray(tip,float)
    ensure(a.ndim==2 and a.shape[1:]==(2,)and b.shape==a.shape and len(a)>0 and np.isfinite([a,b]).all(),'Two registered YX click arrays required')
    ensure(np.all((a>=0)&(b>=0))and (np.linalg.norm(a-b,axis=1)>1.e-5).all(),'Invalid directed start')
    field=TraceField(slab)
    def solve(r,s):
        raw,e=field._walk(r,s,'ribbon')
        if diagnostic:
            raw=raw[:,:257]
            e=e[:,:256]
        path,ok,length=calibrated(raw,diagnostic)
        return path,ok,length,e,raw
    path,valid,span,support,raw=solve(a,b)
    z=path[:,-1]
    back,review,_,_,_=solve(2*z-path[:,-5],z)
    error=np.linalg.norm(path-back[:,::-1],axis=2).max(1)
    weakest=np.lib.stride_tricks.sliding_window_view(support[:,:256],8,axis=1).mean(2).min(1)
    return dict(path=path,reverse=error,weak=weakest,complete=valid,back_ok=review,raw=raw,span=span,support=support)

def command(sections,marks,dest,use_observed=False):
    with np.load(sections,allow_pickle=False)as z:slab=unpack_slab(z)
    z0=slab[2][0]
    doc=read(marks)
    pair=np.asarray(doc['pairs']if isinstance(doc,dict)else doc,float)
    if pair.shape==(2,3):pair=pair[None]
    ensure(pair.ndim==3 and pair.shape[1:]==(2,3)and len(pair)>0 and np.isfinite(pair).all(),'Expected ordered pairs of XYZ positions')
    ensure((pair[...,2]==z0).all(),'Both clicks must be in the middle section, in its native coordinate frame')
    tail,tip=pair[:,0,1::-1],pair[:,1,1::-1]
    eligible=np.ones(len(pair),bool)
    rawline=np.zeros((len(pair),257,2))
    keep=np.zeros(len(pair),bool)
    if use_observed:
        from line_source import observed,_raw
        field=TraceField(slab)
        t,p,eligible=observed(field,slab[2][1],tip,tail)
        rawline,keep=_raw(field,slab[2][1],tip,tail,t,p,eligible,calibrated=True)
        ensure(eligible.any(),'No observed start with enough history within six voxels')
        tail,tip=t[eligible],p[eligible]
        del field
    trace=track(slab,tail,tip)
    measured=trace['complete']|keep[eligible]
    review=trace['complete']&trace['back_ok']&~keep[eligible]
    pts=np.where(keep[eligible,None,None],rawline[eligible],trace['path'])[:,:,::-1]
    xyz=np.concatenate((pts,np.full((*pts.shape[:2],1),z0)),axis=2)
    temp=outdir(dest)
    file=temp/'walk.npz'
    with file.open('xb')as f:np.savez(f,xyz=xyz,eligible=eligible,keep=keep[eligible],tail_yx=tail,tip_yx=tip,**trace)
    with np.load(file)as z:ensure(np.array_equal(z['xyz'],xyz),'Trace readback failed')
    rows=[dict(pair=i,complete=False,method='no observed start',path_xyz=[])for i in range(len(pair))]
    for j,index in enumerate(np.flatnonzero(eligible)):
        i=int(index)
        rows[i]=dict(pair=i,complete=bool(measured[j]),method='original track'if keep[i]else'calibrated extension',
                measured_start_yx=[tail[j].tolist(),tip[j].tolist()],span=None if keep[i]else float(trace['span'][j]),
                reverse_error=float(trace['reverse'][j])if review[j]else None,
                weakest_support=None if keep[i]else float(trace['weak'][j]),path_xyz=xyz[j].tolist()if measured[j]else[])
    save(temp/'paths.json',rows)
    report=dict(command='walk',z=z0,observed=bool(use_observed),requested=len(pair),kept_original=int(keep.sum()),source=sha(sections),marks=sha(marks),paths=len(pts),complete=int(measured.sum()),reverse_checked=int(review.sum()),
                archive=sha(file),units='native voxels',review_only=True,
                note='Derived from machine tracks. Check the original CT before relying on any location. A closed return is not proof of winding identity.')
    save(temp/'report.json',report)
    commit(temp,dest)
    return report
