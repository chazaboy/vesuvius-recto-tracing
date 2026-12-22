"""Extend both ends of a short sheet without dropping the supplied positions."""
import numpy as np
import bent14,curved14 as curve,recto_action as recto,relax
from front14 import smooth,unit,norm,segment
from march14 import stabilize
from io14 import ensure
METHODS=('Bare','Density','Presence','Axis')
POSITIONS=np.array([56,64,72,80])
def load(device):
    return bent14.LocalModel(recto.load(device))
def raw(ct,guide,model):
    first,attention,_,calls=curve.run(ct,guide,model,width=64,half=False)
    shape=(129,41)
    result=np.full((*shape,3),np.nan)
    risk=np.zeros(shape,bool)
    result[56:81]=first[8:49].transpose(1,0,2)
    risk[56:81]=attention[8:49].T
    seen=np.isfinite(result).all(-1)
    ensure(seen[56:81].all(),'Incomplete CT at the initial crossing')
    for edge,side in [(56,-1),(80,1)]:
        p=result[edge].copy()
        nominal=unit(smooth(p-result[edge-8*side],4))
        velocity=nominal
        active=np.ones(41,bool)
        while 0<=edge+8*side<=128:
            step=curve.advance(ct,p,velocity,model,None,half=False)
            if step is None:break
            g,flag,valid,n=step
            calls+=n
            active&=valid
            if active.sum()<16:break
            rows=edge+side*np.arange(1,9)
            strip,danger=segment(g[12:],flag[12:])
            fit=stabilize(strip,p,nominal)
            result[rows]=fit
            seen[rows]=active
            risk[rows]=danger|(norm(fit-strip)>6.)
            local=unit(smooth(fit[-1]-p,6.))
            v=unit(.5*local+.32*velocity+.18*unit(smooth(local,30.)))
            w=np.clip((.55-(local*nominal).sum(-1))*.9,0.,.85)[:,None]
            velocity=unit(v*(1.-w)+nominal*w)
            p=fit[-1].copy()
            edge+=8*side
    result[~seen]=np.nan
    pinned=np.zeros_like(risk);pinned[POSITIONS,24]=True
    fitted,ok=relax.protect(result,risk,pinned)
    ensure(np.array_equal(fitted[POSITIONS,24],guide),'The supplied guide changed')
    return fitted,risk|~ok,dict(calls=calls)
def refine(ct,g,risk,method,provider):
    ensure(method in METHODS,'Unknown descriptor')
    if method=='Bare':return g,risk,dict(mode='unadjusted')
    import lasagna14
    variant={'Density':'density','Presence':'appearance','Axis':'joint'}[method]
    ensure(variant=='density'or provider is not None,'Lasagna SD2 is required for the selected mode')
    try:
        chart,info=lasagna14.correct(ct,g,provider,variant)
    except ValueError as exc:
        return g,risk,dict(mode='unchanged',reason=str(exc))
    ensure(np.array_equal(g[POSITIONS,24],chart[POSITIONS,24])and np.array_equal(np.isfinite(g),np.isfinite(chart)),
           'Guide or support modified')
    return chart,risk|(norm(chart-g)>4.),dict(mode=variant,**info)
def solve(ct,guide,model,method='Bare',provider=None):
    g,risk,rec=raw(ct,guide,model)
    out,flags,info=refine(ct,g,risk,method,provider)
    return out,flags,dict(rec,**info)
def command(data,marks,out,device,um,mode,villa=None,sd2=None):
    import io14,inspect14
    ct,org,coverage=data
    ensure(coverage is None or coverage.all(),'Use a fully measured input crop')
    rail=io14.check_points(marks,data,5)
    ensure(rail.shape==(4,3),'Use four ordered marks')
    method={'recto':'Bare','recto-ct':'Density','recto-presence':'Presence','recto-axis':'Axis'}[mode]
    field=None
    if method in ('Presence','Axis'):
        import lasagna14
        ensure(sd2 and villa,'Supply a local VILLA directory and SD2 checkpoint')
        field=lasagna14.initialize(villa,sd2,device)
    g,alert,info=solve(ct,rail,load(device),method,field)
    ok=np.isfinite(g).all(-1)&((g>=0)&(g<np.asarray(ct.shape[::-1])-1)).all(-1)
    ensure(ok[POSITIONS,24].all(),'Missing CT at marks')
    proof=inspect14.snapshot(data,marks[1],marks=marks)
    return io14.write_mesh(out,np.where(ok[...,None],g+org,np.nan),2.,
        dict(command='follow',mode=mode,weights=io14.sha(recto.MODEL),marks=marks.tolist(),
             source_origin=org.tolist(),details=info,review_only=True),flags=alert&ok,um=um,proof=proof)
