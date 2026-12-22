"""Batch the same views and overlapping subpatches from one proposal. Preserve physical coordinates."""
import numpy as np
from scipy import ndimage as nd
from refine14 import grid,extract,place,verify
import torch
@torch.inference_mode()
def estimates(model,prepared,views):
    if views not in (1,2,4,8,16):raise ValueError('Unsupported view count')
    if not prepared:return
    device=next(model.parameters()).device
    stack=torch.from_numpy(np.stack([t[1]for t in prepared])).to(device).float().permute(0,3,1,2)
    stack=(stack-128.)/48.
    valid=torch.from_numpy(np.stack([t[2]for t in prepared])).to(device)
    dist=torch.from_numpy(np.stack([t[0]['dist']for t in prepared])).to(device).float()
    # CPU work is limited to a couple of the 51-pixel tiles per batch.
    cap=64 if device.type=='cuda'else 8
    chunk=max(1,cap//views)
    for start in range(0,len(stack),chunk):
        sl=slice(start,start+chunk)
        a,v,d=stack[sl],valid[sl],dist[sl]
        images=[];masks=[];distances=[];inverse=[]
        for k in range(views):
            rot=k%4 if views>=4 else 2*k
            flip=k//4%2==1
            negative=k>=8
            def f(x):return (x.flip(-1)if flip else x).rot90(rot,(-2,-1))
            images.append(f(a.flip(1)if negative else a))
            masks.append(f(v));distances.append(f(d));inverse.append((rot,flip,negative))
        x=torch.cat(images);y=torch.cat(masks);z=torch.cat(distances)
        q=[];s=[]
        for j in range(0,len(x),cap):
            t=slice(j,j+cap)
            u,h=model(x[t],y[t],z[t])
            q.append(u);s.append(h)
        u=torch.cat(q).reshape(views,len(a),51,51)
        h=torch.cat(s).reshape(u.shape)
        means=[];conf=[]
        for j,(rot,flip,negative)in enumerate(inverse):
            def inv(x):
                t=x.rot90(-rot,(-2,-1));return t.flip(-1)if flip else t
            means.append(inv(-u[j]if negative else u[j]))
            conf.append(inv(h[j]))
        values=torch.stack(means).mean(0).cpu().numpy()
        dev=torch.stack(conf).mean(0).cpu().numpy()
        for vert,err in zip(values,dev):yield vert,err
def adjust(model,ct,origin,support,g,v,h,pitch=20.,*,views=16):
    if g.shape!=v.shape+(3,)or h.shape!=v.shape or not h.any()or (v&h).any()or not (v|h).any():raise ValueError('One non-empty missing patch is required')
    if nd.label(h)[1]!=1 or nd.binary_fill_holes(v)[h].sum()!=h.sum():raise ValueError('One internal component only')
    if not isinstance(ct,np.ndarray)or ct.ndim!=3 or ct.dtype!=np.uint8:raise ValueError('Expected native uint8 ZYX data')
    if not 1<=pitch<=20:raise ValueError('Grid spacing outside the supported 1-20 range')
    if len(origin)!=3 or not np.isfinite(origin).all():raise ValueError('XYZ scan offset required')
    if support is not None and (support.dtype!=bool or tuple(np.ceil(np.array(ct.shape)/128).astype(int))!=support.shape):raise ValueError('Coverage expects a boolean for each 128-cubed tile')
    loc=np.argwhere(h)
    center=np.rint((loc.min(0)+loc.max(0))/2).astype(int)
    if abs(loc-center).max()*pitch<=92:
        centers=[center]
    else:
        # Strips are predicted independently from the same initial grid.
        jump=max(1,int(90/pitch))
        centers=[np.rint(tt.mean(0)).astype(int)for q in np.unique((loc-loc.min(0))//jump,axis=0)
                 if len(tt:=loc[(((loc-loc.min(0))//jump)==q).all(1)])]
    numer=np.zeros_like(g,dtype=float);den=np.zeros_like(v,dtype=float)
    uncertainty=np.zeros_like(den)
    prepared=[]
    for center in centers:
        local=h.copy()
        local[h]=abs(loc-center).max(1)*pitch<=92
        # Other inferred coordinates define only the provisional chart. They must
        # never enter the distance to an observed anchor.
        t=grid(g,v|(h&~local),local,pitch,center)
        a=np.zeros_like(t['good'])
        ij=np.rint((np.argwhere(v)-center)*pitch/4).astype(int)+25
        ij=ij[((ij>=0)&(ij<=50)).all(1)]
        if not len(ij):continue
        a[tuple(ij.T)]=True
        t['dist']=nd.distance_transform_edt(~a)*4.
        x,m=extract(ct,np.asarray(origin),support,t)
        prepared.append((t,x,m,local))
    for (t,x,m,local),(avg,s) in zip(prepared,estimates(model,prepared,views),strict=True):
        z=nd.gaussian_filter(avg,1.6)
        # Approaching a measured edge on a dense mesh, taper continuously to zero.
        if pitch<20:
            dist=nd.distance_transform_edt(h)*pitch
            band=nd.map_coordinates(dist,t['uv'],order=1,prefilter=False)
            z*=np.minimum(1.,band/16)
        q,ok=place(g,local,t,z,m)
        weight=ok.astype(float)
        if len(centers)>1:weight*=np.clip((100-abs(t['ij']-25).max(1)*4.)/30.,0.,1.)
        numer[local]+=weight[:,None]*(q[local]-g[local])
        den[local]+=weight
        uncertainty[local]+=weight*nd.map_coordinates(s,t['ij'].T,order=1,prefilter=False)
    candidate=g.copy()
    candidate[h]=g[h]+numer[h]/np.maximum(1.e-9,den[h,None])
    stable=bool(np.isfinite(candidate[h]).all()and(candidate[h]>=0).all()and verify(candidate,v,h,pitch))
    if not stable:candidate=g.copy()
    coverage=int((den[h]>0).sum())
    s=np.where(den[h]>0,uncertainty[h]/np.maximum(den[h],1.e-8),np.nan)
    summary=dict(views=views,status=('applied'if coverage==h.sum()else'partial context')if stable else'geometry fallback',
                 measured=coverage,count=int(h.sum()),tiles=len(centers),max_shift=float(np.max(np.linalg.norm(candidate[h]-g[h],axis=1))),
                 mean_scale=float(np.nanmean(s))if coverage else None)
    if not np.array_equal(candidate[~h],g[~h],equal_nan=True):raise AssertionError('Moved a known position')
    return candidate,summary
