"""Generate extra initial positions by tracing across a four-click guide twice. Keep exact clicks."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from io14 import ensure
from front14 import norm
from relax import quality

def take(g,axis,count,path=0):
    n,m=g.shape[:2]
    i,j=n//2,m//2+path
    ensure(axis==0 and n%2==1 and m%2==1 and 0<=j<m,'Invalid crossing lattice')
    u=g[:,j];ok=np.isfinite(u).all(1)
    ends=0
    for k in range(min(count//2,(i+4)//8)):
        a,b=i-(4+8*k),i+4+8*k
        if a<0 or b>=n or not ok[a:b+1].all():break
        t=u[np.arange(a,b+1,8)]
        d=norm(np.diff(t,axis=0))
        if d.min()<=2. or d.max()>=31.:break
        ends=k+1
    if ends<2:return
    a,b=i-(8*ends-4),i+(8*ends-4)
    return u[np.arange(a,b+1,8)].copy()
def extend(marks,side):
    """Keep central user positions and as many consistent outer pairs as possible."""
    if side is None or len(side)<=4:return marks.copy(),dict(reason='short crossing',count=4)
    mid=len(side)//2
    chord=marks[-1]-marks[0]
    v=side[mid+1]-side[mid-2]
    reverse=bool(chord@v<0.)
    if reverse:side=side[::-1].copy()
    inner=side[mid-2:mid+2].copy()
    shift=norm(inner-marks)
    orient=float(abs(chord@v)/max(1.e-8,norm(chord)*norm(v)))
    detail=dict(reverse=reverse,return_error=shift.tolist(),orientation=orient,candidates=len(side))
    if shift.max()>8. or orient<.7:return marks.copy(),dict(detail,count=4,reason='return mismatch')
    out=side.copy()
    out[mid-2:mid+2]=marks
    for h in range(3,mid+1):
        z=out[mid-h:mid+h]
        edges=np.diff(z,axis=0)
        d=norm(edges)
        unit=edges/d[:,None].clip(1.e-6)
        if d.min()<4. or d.max()>30. or min(unit[0]@unit[1],unit[-1]@unit[-2])<.35:
            return out[mid-h+1:mid+h-1].copy(),dict(detail,count=2*(h-1),reason='shortened')
    return out,dict(detail,count=len(out),reason='extended')
def flags(g,raw):
    good=np.isfinite(g).all(-1)
    valid,bad,risk=quality(g)
    out=raw.astype(bool).copy()
    for j,i in np.ndindex((2,2)):
        out[j:j+len(risk),i:i+risk.shape[1]]|=risk
    return out&good,dict(points=int(good.sum()),cells=int(valid.sum()),bad=int(bad.sum()),warn=int((out&good).sum()))
def aligned(a,b,tol=4.):
    """Diagnostic only. A nearby second vertex does not certify the designated sheet."""
    known=np.isfinite(a).all(-1)
    source=np.isfinite(b).all(-1)
    d=np.full(known.shape,np.inf)
    if source.any():
        d[known]=cKDTree(b[source]).query(a[known])[0]
    return (d<=tol)&known
def build(ct,marks,run,net,width,half=False,support=None,closure=True):
    marks=np.asarray(marks,dtype='f8')
    ensure(marks.shape==(4,3)and width%16==0 and 48<=width<=768,'Use four marks and a half-width of 48 to 768 in steps of 16')
    def step(line):
        q,f,_,calls=run(ct,line,net,width=width,half=half,support=support)
        ensure(np.array_equal(q[width//2,::8],line),'Incomplete CT at a guide')
        return q,f,calls
    first,warn,calls=step(marks)
    out=first;middle=None
    n=width//8
    log=dict(first=calls,second=0,third=0,requested=n,generated=0,mode='first')
    guides=marks.copy()
    try:
        rail=take(first,0,n)
        ensure(rail is not None and len(rail)>=6,'Short transverse trace')
        second,_,u=step(rail);calls+=u;log.update(second=u,crossings=len(rail))
        middle=second
        new,detail=extend(marks,take(second,0,n))
        log.update(check=detail)
        if len(new)>4:
            out,warn,u=step(new);calls+=u
            guides=new
            log.update(generated=len(new)-4,third=u,mode='extended')
    except ValueError as exc:log['failure']=str(exc)
    combined,quality0=flags(out,warn)
    valid=np.isfinite(out).all(-1)
    if closure and middle is not None and log['mode']=='extended':
        back=aligned(out,middle)
        log['return_4']=int(back.sum())
        interior=aligned(out,middle,12.)
        combined|=~back&valid
        log['return_12']=int(interior.sum())
    elif closure:
        combined|=valid
        log['return_4']=log['return_12']=0
    click_indices=np.arange(out.shape[1]//2-12,out.shape[1]//2+13,8)
    ensure(np.array_equal(out[width//2,click_indices],marks),'Supplied marks lost')
    log.update(quality=quality0,valid=int(valid.sum()),flagged=int(combined.sum()),calls=calls,
            published_width=out.shape[1],guide=guides.tolist())
    return out,combined,log,middle
