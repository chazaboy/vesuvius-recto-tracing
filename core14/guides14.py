"""Choose remote, disjoint guide lines using measured support, before any Reader inference."""
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist
import front14
from io14 import check_points,ensure

def points(uv,mesh,valid):
    # Only a continuous, measured line may seed a pass. Interpolate the stencil,
    # including points between the eventual knots.
    test=np.array([[0.,0.],[0.,-1.],[0.,1.],[-1.,0.],[1.,0.]])
    aim=(uv[:,None]+test[None]).transpose(2,0,1)
    ok=nd.map_coordinates(valid,aim,order=1,prefilter=False,cval=0.)
    if not (ok>.99999).all():return
    val=np.stack([nd.map_coordinates(axis,aim,order=1,prefilter=False,cval=-1.)
                  for axis in mesh.transpose(2,0,1)],axis=-1).astype(float)
    dx=(val[:,2]-val[:,1])*.5;dy=(val[:,4]-val[:,3])*.5
    normal=np.cross(dx,dy)
    if (front14.norm(normal)<1).any()or max(front14.norm(dx).max(),front14.norm(dy).max())>4:return
    return val[:,0],front14.unit(normal)

def clear(marks,data):
    ct,_,v=data
    try:local=check_points(marks,data,margin=5)
    except ValueError:return False
    n=len(local)
    line=CubicSpline(8*np.arange(n),local,bc_type='natural')(np.arange(8*(n-1)+1))
    if v is not None:
        p=line[:,::-1]
        low=np.floor(p-4).astype(int);high=np.floor(p+4).astype(int)+1
        if np.any(low<0)or np.any(high>=ct.shape):return False
        for choice in np.ndindex(2,2,2):
            if not v[tuple(np.where(choice,low,high).T//128)].all():return False
    try:
        axis,d,n=front14.frame(ct,line)
        return bool(front14.supported(ct,v,line,d,n).all())
    except (ValueError,np.linalg.LinAlgError):return False

def candidates(angle,mesh,valid,yx,center,already,data):
    phi=np.deg2rad(angle)
    away=np.round([np.cos(phi),np.sin(phi)],12)
    along=away[::-1]*np.array([-1,1])
    axis=int(np.argmax(abs(away)))
    if along[1-axis]<0:along=-along
    offsets=[0,-8,8,-16,16,-24,24,-32,32]
    for count in [16,14,12,10,8,6]:
        t=np.arange(8*(1-count),8*(count-1)+1,2)/2
        for d in (48,44,52,40,56,60,64):
            for k in offsets:
                if abs(k)>t[-1]:continue
                whole=yx+away*d+(k+t[:,None])*along
                if (whole<1).any()or (whole>np.array(valid.shape)-2).any():continue
                ans=points(whole,mesh,valid)
                if ans is None:continue
                track,vn=ans
                marks=track[::8];m=vn[::8]
                steps=front14.norm(np.diff(marks,axis=0))
                if len(marks)!=count or steps.min()<3. or steps.max()>31.5:continue
                if np.min(np.sum(vn[1:]*vn[:-1],axis=1))<.5:continue
                if front14.norm(track-center).min()<72.:continue
                if already and cdist(marks,np.concatenate(already)).min()<5.:continue
                if not clear(marks,data):continue
                return dict(axis=axis,sign=int(np.sign(away[axis])),angle=int(angle),offset=int(d),shift=int(k),
                            direction=away.tolist(),ij=whole[::8].tolist(),count=count)

def choose(mesh,v,yx,center,data):
    yx=np.array(yx,dtype=float)
    ensure(yx.shape==(2,)and np.isfinite(yx).all(),'Invalid target chart indices')
    valid=v.astype('f4')
    selected=[];used=[]
    # Try the four original directions before supplementing with the most
    # separated remaining feasible angles. Never inspect an inferred surface.
    angles=[180,90,0,270,135,45,315,225,150,120,60,30,330,300,240,210]
    while angles and len(selected)<4:
        if not selected or any(t%90==0 for t in angles):q=angles[0]
        else:
            def gap(t):return min(abs((s['angle']-t+180)%360-180)for s in selected)
            q=max(angles,key=gap)
            if gap(q)<30:break
        angles.remove(q)
        c=candidates(q,mesh,valid,yx,center,used,data)
        if c is not None:
            selected.append(c)
            used.append(points(np.asarray(c['ij']),mesh,valid)[0])
    return selected

def transverse(first,maximum):
    # A compact contiguous run can be offset from the middle on a partial
    # trace. It still has to straddle the original supplied line.
    cy,cx=np.asarray(first.shape[:2])//2
    longest=None
    step=np.arange(4,cy,8)
    positions=cy+np.r_[-step[::-1],step]
    for shift in [0,4,-4,8,-8,12,-12,16,-16]:
        x=cx+shift
        if x<4 or x>=first.shape[1]-4:continue
        ok=np.isfinite(first[:,x]).all(-1)
        if not ok[cy]:continue
        lo=np.where(~ok[:cy])[0].max(initial=-1)+1
        hi=cy+np.where(~ok[cy:])[0].min(initial=len(ok)-cy)
        seq=positions[(positions>=lo)&(positions<hi)]
        for count in range(min(maximum,len(seq))//2*2,11,-2):
            for start in range(len(seq)-count+1):
                trial=seq[start:start+count]
                if min(cy-trial[0],trial[-1]-cy)<20:continue
                line=first[trial,x]
                dist=front14.norm(np.diff(line,axis=0))
                if np.min(dist)<=2 or np.max(dist)>=31:continue
                merit=(count,-abs(float(trial.mean()-cy))-.5*abs(shift),-abs(shift))
                if longest is None or merit>longest[0]:longest=merit,line
            if longest is not None and longest[0][0]>=count:break
    if longest is None:raise ValueError('No continuous measured run crosses the guide')
    return longest[1]
