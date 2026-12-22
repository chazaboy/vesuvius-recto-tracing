"""Registered sampling and guide selection shared with the prospective recheck."""

from scipy import ndimage as nd

from scipy.spatial import cKDTree

import numpy as np

def direction(fields):
    """Check both depth orders independently. Preserve the shuffled counterexample."""
    if fields.ndim!=4 or fields.shape[:2]!=(5,2) or fields.dtype!=np.uint8:
        raise ValueError('Byte predictions required for five conditions and two orders')
    return ((fields[:4]>=128)&(fields[:4,::-1]<128)).all(0)&(fields[4]<128)

def local(g,v,center=None,size=384):
    cy,cx=np.array(v.shape)//2 if center is None else center
    r=size//2
    y,x=np.mgrid[-r-2:r+2,-r-2:r+2].astype('f4')*.5
    uv=np.stack([y+cy,x+cx])
    ok=nd.map_coordinates(v.astype('f4'),uv,order=1,prefilter=False)==1.
    base=np.stack([nd.map_coordinates(z,uv,order=1,prefilter=False)for z in np.moveaxis(g,-1,0)],-1)
    u=(base[2:-2,4:]-base[2:-2,:-4])*.25
    w=(base[4:,2:-2]-base[:-4,2:-2])*.25
    n=np.cross(u,w);area=np.linalg.norm(n,axis=-1)
    lengths=[np.linalg.norm(t,axis=-1)for t in [u,w]]
    valid=(nd.minimum_filter(ok,5)[2:-2,2:-2]&(area>.45)&(area<1.7)
        &(np.minimum(*lengths)>.57)&(np.maximum(*lengths)<1.52))
    n/=np.maximum(area[...,None],1.e-5)
    q=base[2:-2,2:-2].copy();q[~valid]=-1
    return q,n,valid

def targets(fields,inside,weight):
    strict=direction(fields)&inside
    # Use the less favorable of the two flanks for evidence, and a weighted
    # average only to prioritize review. Scores stay separate by depth order.
    consensus=np.minimum.reduce(fields[:4]).astype('f4')/255
    veto=np.maximum(fields[:4,::-1].max(0),fields[4]).astype('f4')/255
    rank=(fields[0].astype('f4')*(1-weight)+fields[1:3].mean(0)*weight)/255
    priority=(.55*consensus+.45*rank)*(1-veto*.65)
    score=priority.max(0)
    density=nd.uniform_filter(inside.astype('f4')*score,13)
    smooth=.6*score+.4*density
    points=[];available=inside.copy()
    yy,xx=np.indices(inside.shape)
    def next_point(group,subset):
        take=subset&available
        if not take.any():return
        j,i=map(int,np.unravel_index(np.where(take,smooth,-np.inf).argmax(),smooth.shape))
        o=int(priority[:,j,i].argmax())
        points.append(dict(y=j,x=i,group=group,priority=float(smooth[j,i]),order=o,high=int(strict[:,j,i].any())))
        available[(yy-j)**2+(xx-i)**2<=52**2]=False
    for k in range(2):next_point('strict',strict.any(0))
    if len(points)<2:next_point('partial',((fields[0]>=128)&(fields[0,::-1]<128)).any(0))
    next_point('low',fields[0].max(0)<128)
    return points,strict,rank

def cross(grid,origin,normal):
    # Intersect actual triangles with the native normal rays. Reject folds and
    # multiple hits instead of projecting to the nearest competing vertex.
    a,b,c,d=grid[:-1,:-1],grid[1:,:-1],grid[:-1,1:],grid[1:,1:]
    faces=np.stack([np.stack(q,-2)for q in ((a,b,c),(b,c,d))]).reshape(-1,3,3)
    faces=faces[np.isfinite(faces).all((1,2))]
    empty=np.full(len(origin),np.nan)
    if not len(faces):return empty,np.zeros_like(origin)
    mid=faces.mean(1)
    radius=np.linalg.norm(faces-mid[:,None],axis=-1).max(1)
    indices=cKDTree(mid).query_ball_point(origin,12+radius.max())
    rows=np.repeat(np.arange(len(origin)),[len(q)for q in indices])
    ids=np.concatenate(indices).astype(int)
    use=np.linalg.norm(origin[rows]-mid[ids],axis=-1)<=12+radius[ids]
    rows=rows[use];ids=ids[use];tri=faces[ids]
    u,v=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    p=origin[rows]-tri[:,0]
    dot=lambda a,b:(a*b).sum(-1)
    h=np.cross(normal[rows],v);q=np.cross(p,u)
    det=dot(h,u);den=np.where(abs(det)>1.e-8,det,1.)
    a,b,t=dot(h,p)/den,dot(q,normal[rows])/den,dot(q,v)/den
    take=(abs(det)>1.e-8)&(a>=-1.e-6)&(b>=-1.e-6)&(a+b<=1.000001)&(abs(t)<=12)
    low=np.full_like(empty,np.inf);high=np.full_like(empty,-np.inf)
    np.minimum.at(low,rows[take],t[take]);np.maximum.at(high,rows[take],t[take])
    ok=np.isfinite(low)&(high-low<.04)
    norm=np.cross(u,v)
    norm/=np.maximum(1.e-8,np.linalg.norm(norm,axis=-1,keepdims=True))
    norm*=np.sign(dot(norm,normal[rows]))[:,None]
    n=np.zeros_like(origin)
    np.add.at(n,rows[take],norm[take])
    n/=np.maximum(1.e-8,np.linalg.norm(n,axis=-1,keepdims=True))
    return np.where(ok,low,np.nan),n

def batch(engine,tiles):
    # Four spatial flips exactly as in the previous first-read surveys.
    groups=[np.stack(tiles)]
    for a in [(2,),(3,),(2,3)]:groups.append(np.flip(groups[0],axis=a))
    o=engine.run(np.concatenate(groups))
    p,q,r,z=np.split(o,4)
    return (p+q[:,::-1]+r[:,:,::-1]+z[:,::-1,::-1])*.25

def big(mask):
    ids,m=nd.label(mask,np.ones((3,3),'u1'))
    return int(np.bincount(ids.ravel())[1:].max(initial=0))

def center(rail):return np.floor(np.mean(rail,0)).astype(int)-128

def rails(a,pt,near=False):
    j,i=pt['y'],pt['x'];l=np.arange(-21,22,14)
    def mark(ij):
        y,x=ij
        if np.min(y)<0 or np.max(y)>=384 or np.min(x)<0 or np.max(x)>=384 or not a['v'][ij].all():return None
        guide=a['p'][ij]+a['offset']
        if not near and np.linalg.norm(guide-a['offset']-a['p'][j,i],axis=-1).min()<24:return None
        lengths=np.linalg.norm(np.diff(guide,axis=0),axis=1)
        if lengths.min()<1 or lengths.max()>32 or np.linalg.norm(guide[0]-guide[-1])<12:return None
        return guide
    if near:return [mark((j-10,i+l)),mark((j+l,i+10))]
    # Longest balanced run on the measured A chart. Never score the ink again to decide an axis.
    alts=[]
    for axis,vector in enumerate((a['v'][j,:],a['v'][:,i])):
        origin=(i if axis==0 else j)
        lo=np.nonzero(~vector[:origin])[0];hi=np.nonzero(~vector[origin:])[0]
        extent=min(origin-(lo[-1]if len(lo)else -1),hi[0]if len(hi)else len(vector)-origin)
        lines=[mark((j+l,i+d)if axis==0 else(j+d,i+l))for d in (-44,44)]
        alts.append((int(all(x is not None for x in lines)),int(extent),-axis,lines))
    best=max(alts,key=lambda s:s[:3])
    return best[-1]if best[0]else [None,None]
