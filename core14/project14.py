"""Remap a registered replacement onto a different two-voxel TIFXYZ grid in absolute XYZ."""
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage as nd
from io14 import ensure
def norm(a):return np.linalg.norm(a,axis=-1)
def dot(a,b):return np.sum(a*b,axis=-1)
def corners(g):return np.stack((g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]),axis=2)
def incident(areas):
    v=np.zeros(np.asarray(areas.shape)+1,bool)
    for i,j in np.ndindex(2,2):v[i:i+areas.shape[0],j:j+areas.shape[1]]|=areas
    return v
def quality(g,v):
    q=corners(g)
    live=corners(v).all(-1)
    size=norm(np.roll(q,-1,axis=2)-q)
    n=np.cross(q[...,1,:]-q[...,0,:],q[...,2,:]-q[...,0,:])
    t=np.cross(q[...,2,:]-q[...,0,:],q[...,3,:]-q[...,0,:])
    a=norm(n);b=norm(t)
    d=dot(n,t)/np.maximum(a*b,1.e-12)
    fail=live&((size.max(-1)>4.)|(d<=0.)|(np.minimum(a,b)<1.e-6))
    low=live&((size.max(-1)>3.6)|(size.min(-1)<.6)|(d<.35))
    return fail,low
def faces(g,v,warn):
    q=corners(g)
    fail,low=quality(g,v)
    use=corners(v).all(-1)&~fail&~low
    a=q[use][:,[0,1,2]]
    b=q[use][:,[0,2,3]]
    risk=corners(warn).any(-1)[use]
    return np.concatenate([a,b]),np.tile(risk,2)
def frame(tri):
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n/=np.maximum(norm(n)[:,None],1.e-9)
    e,m=np.linalg.eigh(n.T@n)
    ensure(e[-1]>1.5*e[-2]and e[-1]>0.,'Use a smaller replacement with one dominant normal')
    axis=m[:,-1]
    axis*=np.sign(axis[abs(axis).argmax()])
    return axis,m[:,:2],abs(n@axis)
def project(p,tri,risk):
    """Intersect every existing vertex ray with all overlapping replacement faces."""
    ensure(len(tri)>0,'No usable replacement cells')
    normal,uv,cos=frame(tri)
    offset=tri[0,0].copy()
    short=(tri-offset)@uv
    center=short.mean(1)
    radius=float(norm(short-center[:,None]).max())+1.e-5
    tree=cKDTree(center)
    low=np.full(len(p),np.inf);high=-low
    flagged=np.zeros(len(p),bool)
    for first in range(0,len(p),8192):
        loc=(p[first:first+8192]-offset)@uv
        candidates=tree.query_ball_point(loc,radius)
        sizes=np.fromiter(map(len,candidates),int,len(loc))
        if not sizes.sum():continue
        i=np.repeat(np.arange(len(loc)),sizes)
        j=np.concatenate(candidates).astype('i8')
        def det(a,b):return a[:,0]*b[:,1]-a[:,1]*b[:,0]
        a,b,c=short[j].transpose(1,0,2)
        x=b-a;y=c-a;r=loc[i]-a
        den=det(x,y)
        ok=abs(den)>1.e-8
        s=np.where(ok,den,1.)
        u=det(r,y)/s;t=det(x,r)/s
        ok&=(u>=-1.e-7)&(t>=-1.e-7)&(u+t<=1.0000001)
        k=i[ok]+first;j=j[ok]
        a,b,c=tri[j].transpose(1,0,2)
        h=dot(a-p[k]+(b-a)*u[ok,None]+(c-a)*t[ok,None],normal)
        np.minimum.at(low,k,h);np.maximum.at(high,k,h)
        np.logical_or.at(flagged,k,risk[j]|(cos[j]<.7))
    present=np.isfinite(low)
    multiple=(high-low)>1.e-4
    valid=present&~multiple
    d=np.zeros(len(p))
    d[valid]=(low[valid]+high[valid])*.5
    return normal,d,valid,flagged|multiple
def prefer_change(data,marks,old,delta,axis,usable):
    """Veto spatially coherent edits lacking independent local profile support."""
    from revisit14 import valid_boxes
    ct,origin,_=data
    accepted=np.zeros_like(usable)
    if not usable.any():return accepted
    radius=12*abs(axis)
    def valid(p):
        return valid_boxes(data,np.floor(p-radius),np.floor(p+radius)+1)
    def profile(p):
        # Unlike a Reader input, volume zeros are observed samples and stay zero.
        q=p.astype('f8')-origin
        vals=[]
        for i in range(-12,13):
            u=(q+i*axis)[:,::-1].T
            v=(ct.samples(u,output='f4') if hasattr(ct,'samples')else
                nd.map_coordinates(ct,u,output='f4',order=1,mode='constant',prefilter=False))
            vals.append(v)
        return np.stack(vals,axis=1).astype('f8')
    def z(a):
        centered=a-a.mean(axis=1,keepdims=True)
        size=norm(centered)
        return centered/np.maximum(size[:,None],1.e-8),size>1.e-6
    if not valid(marks).all():return accepted
    samples=usable.copy()
    a=old[usable]
    b=a+delta[usable,None]*axis
    ok=valid(a)&valid(b)
    samples[usable]=ok
    if not ok.any():return accepted
    template=profile(marks)
    before=profile(a[ok]);after=profile(b[ok])
    important=np.ones(len(before),dtype=bool)
    diff=[]
    levels=(template,before,after)
    slopes=tuple(p[:,2:]-p[:,:-2]for p in levels)
    for g,u,v in (levels,slopes):
        t,x=z(g);original,y=z(u);candidate,w=z(v)
        if not x.all():return accepted
        important&=y&w
        diff.append((candidate-original)@t.T)
    sites=samples.copy()
    sites[samples]=important
    adequate=nd.uniform_filter(sites.astype(float),size=9,mode='constant')>=.5
    vote=np.ones((len(important),4),bool)
    for d in diff:
        for j in range(4):
            pad=np.zeros_like(usable,dtype=float)
            pad[sites]=d[important,j]
            vote[:,j]&=nd.uniform_filter(pad,9,mode='constant')[samples]>1.e-6
    accepted[samples]=(vote.sum(-1)>=3)&important
    return accepted&adequate
def proposals(old,valid,target,seen,warn,marks,data=None):
    """No input mask removal. Invalid coordinates remain exactly as supplied."""
    ensure(old.shape==(*valid.shape,3)and target.shape==(*seen.shape,3)and warn.shape==seen.shape,'Mesh dimensions')
    ensure(np.isfinite(old[valid]).all()and np.isfinite(target[seen]).all()and np.isfinite(marks).all(),'Nonfinite input')
    ensure(marks.shape==(4,3),'Use four observed clicks')
    initial=old.copy()
    bad0,before_distortion=quality(old,valid)
    near=np.zeros_like(valid)
    near[valid]=cKDTree(marks).query(old[valid])[0]<=5.
    empty=np.zeros_like(valid)
    if not seen.any():return old.copy(),empty,dict(reason='missing replacement',changes=0),initial
    if not valid.any():return old.copy(),empty,dict(reason='missing source',changes=0),initial
    labels,_=nd.label(valid)
    distance,indices=cKDTree(old[valid]).query(marks)
    chosen=np.unique(labels[valid][indices])
    if distance.max()>3.5 or len(chosen)!=1:
        return old.copy(),empty,dict(reason='the four source anchors do not identify a single component',changes=0),initial
    tri,flags=faces(target,seen,warn)
    if len(tri)<8:return old.copy(),empty,dict(reason='no usable target',changes=0),initial
    try:axis,move,hit,uncertain=project(old[valid],tri,flags)
    except ValueError as err:
        if 'dominant normal'not in str(err):raise
        return old.copy(),empty,dict(reason=str(err),changes=0),initial
    delta=np.zeros(valid.shape)
    reliable=np.zeros_like(valid)
    observed=np.zeros_like(valid)
    delta[valid]=move
    observed[valid]=hit
    reliable[valid]=hit&~uncertain
    reliable&=(abs(delta)<=40.)&~near&(labels==chosen[0])
    conflict=observed&(abs(delta)>4.)&(labels==chosen[0])
    trusted=int(reliable.sum())
    if data is not None:reliable=prefer_change(data,marks,old,delta,axis,reliable)
    seed=reliable&conflict
    combined=seed& (nd.uniform_filter(seed.astype(float),size=5,mode='constant')>=.24)
    admit=reliable&nd.maximum_filter(combined,13,mode='constant')
    naive=valid&observed&~near&(abs(delta)<=40.)
    initial[naive]=(old[naive]+delta[naive,None]*axis).astype(old.dtype)
    def candidate(shift):
        a=old.copy()
        use=shift!=0.
        a[use]=(old[use]+shift[use,None]*axis).astype(a.dtype)
        return a
    def new_damage(a):
        hard,dist=quality(a,valid)
        return (hard&~bad0)|(dist&~before_distortion)
    # No abrupt change at the border of the allowed area. Recede if the local
    # transition damages a cell. Do not alter unobserved or off-chart points.
    allow=admit.copy()
    updated=old.copy();rejected=0
    for turn in range(10):
        if not allow.any():break
        dist=nd.distance_transform_edt(np.pad(allow,1))[1:-1,1:-1]
        shift=np.where(allow,np.clip(delta,-1.25*dist,1.25*dist),0.)
        demo=candidate(shift)
        harm=new_damage(demo)
        below=((demo<0.).any(-1)&valid)
        if not harm.any()and not below.any():
            updated=demo
            break
        discard=incident(harm)|below
        rejected+=int((allow&discard).sum())
        allow&=~discard
    altered=valid&(old!=updated).any(-1)
    ensure(not (altered&~admit).any()and not new_damage(updated).any(),'Unsafe change')
    need=valid&(conflict|altered)
    log=dict(axis=axis.tolist(),observed=int(observed.sum()),unique_trusted=trusted,
        checked_ct=data is not None,admissible=int(reliable.sum()),
        potential=int(conflict.sum()),clusters=int(combined.sum()),allowed=int(admit.sum()),rejected=rejected,
        new_bad_cells=int(new_damage(updated).sum()),unprotected_damage=int(new_damage(initial).sum()),
        changes=int(altered.sum()),over_four=int((norm(updated[valid]-old[valid])>4.).sum()),
        maximum=float(norm(updated[valid]-old[valid]).max(initial=0.)))
    return updated,need,log,initial
