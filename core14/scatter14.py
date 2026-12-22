"""Estimate a signed displacement at each vertex from its CT profile and the marked face.

All distances and tensor coordinates are in source voxels or the registered two-voxel
mesh frame. The model never sees reference coordinates outside the entered marks.
"""
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from io14 import ensure
from recto14 import Recto,load
import scatter_profile as profile
DEPTH=24
def axis(device):return torch.arange(-DEPTH,DEPTH+1,device=device,dtype=torch.float32)
def prepared(sample,device):
    live=profile.active(sample)
    check=live[...,profile.RADIUS]
    ensure(np.any(check)and live.shape==sample['raw'].shape,'CT support mismatch')
    data=dict(raw=sample['raw'],ok=live,gradient=sample['gradient'],dist=sample['dist'],
              profile=sample['profile'],profile_ok=sample['profile_ok'])
    return {k:torch.as_tensor(np.ascontiguousarray(v),device=device)for k,v in data.items()}

def inputs(raw,ok,gradient,dist,tpl,visible,delta=None,reverse=False,ablate=False,augment=False):
    """One CT sample per voxel. Use no filled CT in the working volume."""
    z=raw.device
    shift=torch.arange(-28,29,device=z)
    if reverse:shift=-shift
    if delta is None:
        idx=shift+profile.RADIUS
        val=raw.index_select(-1,idx).float()
        live=ok.index_select(-1,idx)
    else:
        q=delta[...,None]+shift+profile.RADIUS
        i=q.floor().long().clamp(0,2*profile.RADIUS-1)
        u=raw.gather(-1,i).float()
        val=u+(q-i)*(raw.gather(-1,i+1).float()-u)
        live=ok.gather(-1,i)&ok.gather(-1,i+1)
    anchor=tpl.index_select(-1,shift+profile.RADIUS)
    anchor_ok=visible.index_select(-1,shift+profile.RADIUS)
    if augment:
        a=.83+.34*torch.rand((len(raw),1,1,1),device=z)
        b=20*(torch.rand_like(a)-.5)
        val=val*a+b+torch.randn_like(val)*torch.rand_like(a)*4
        anchor=anchor*a[:,0,0]+b[:,0,0]
    def standard(v,m):
        n=m.sum(-1,keepdim=True).clamp_min(1)
        x=(v-(v*m).sum(-1,keepdim=True)/n)*m
        return x/(x.square().sum(-1,keepdim=True)/n+16).sqrt()
    x=standard(val,live)
    template=standard(anchor,anchor_ok)
    if ablate:template=template*0.
    def blur(x,k):
        t=F.avg_pool3d(x[:,None],(k,k,1),stride=1,padding=(k//2,k//2,0),count_include_pad=True)
        return t[:,0]
    def diff(t):
        left=torch.cat([t[...,:1],t[...,:-1]],-1)
        right=torch.cat([t[...,1:],t[...,-1:]],-1)
        return (right-left)*.5,(left-2*t+right)
    dx,lap=diff(x)
    near=blur(x,3);wide=blur(x,9)
    dnear,_=diff(near)
    t=template[:,None,None,:]
    ref=template[:,22:35]
    center=ref-ref.mean(1,keepdim=True)
    kernels=(center/(center.square().mean(1,keepdim=True)+.25).sqrt())
    # Cross-correlation with the CT around the entered marks, at each offset.
    corr=torch.zeros_like(wide)
    pad=F.pad(near,(6,6))
    for a in range(13):corr=corr+pad[...,a:a+57]*kernels[:,None,None,a:a+1]/13.
    d=torch.arange(-28.,29.,device=z)[None,None,None]
    close=torch.exp(-dist.square()/72.)
    feat=torch.broadcast_tensors(((val-110.)/52.)*live,x,dx,lap,near,wide,dnear,
          live.float(),t,diff(t)[0],corr,torch.exp(-d.square()/30.),d/24.,
          close[...,None],(dist/64.).clamp(max=1.)[...,None],gradient.clamp(max=1.5)[...,None])
    data=torch.stack(feat,1)
    return data.contiguous(memory_format=torch.channels_last_3d),live[...,4:-4]

def infer_patch(model,parts,views=2,ablate=False):
    raw,ok,grad,dist,t,v=parts
    aug=[]
    ensure(views in (1,2,4),'Unexpected number of views')
    for i in range(views):
        x,m=inputs(raw,ok,grad,dist,t,v,reverse=i%2==1,ablate=ablate)
        # The first two views have opposite normal and spatial orientations.
        axes=[2,3]if i==1 else [2]if i==2 else [3]if i==3 else []
        if axes:x=x.flip(axes)
        z=model(x.contiguous(memory_format=torch.channels_last_3d)).float()
        if axes:z=z.flip([u-1 for u in axes])
        p=z.masked_fill(~m,-1.e4).softmax(-1)*m
        aug.append(p.flip(-1)if i%2 else p)
    return torch.stack(aug).mean(0)
@torch.inference_mode()
def estimate(model,sample,views=2,ablate=False):
    device=next(model.parameters()).device
    fields=prepared(sample,device)
    mask=np.isfinite(sample['dist'])&profile.active(sample)[...,40]
    size=80
    def starts(n):
        if n<=size:return [0]
        return list(range(0,n-size,48))+[n-size]
    acc=torch.zeros((*mask.shape,49),device=device)
    weight=torch.zeros((*mask.shape,1),device=device)
    for y in starts(len(mask)):
        for x in starts(mask.shape[1]):
            ix=np.s_[y:y+size,x:x+size]
            if not mask[ix].any():continue
            patch=[fields[k][ix][None]for k in ('raw','ok','gradient','dist')]+[
                  fields[k][None] for k in ('profile','profile_ok')]
            pred=infer_patch(model,patch,views,ablate)[0]
            def win(n):return torch.hann_window(n+2,periodic=False,device=device)[1:-1].clamp_min(.04)
            w=(win(pred.shape[0])[:,None]*win(pred.shape[1]))[...,None]
            weight[ix]+=w
            acc[ix]+=w*pred
    prob=acc/weight.clamp_min(1.e-9)
    d=axis(device)
    mean=(prob*d).sum(-1)
    p=F.avg_pool1d(prob.view(-1,1,49),9,1,4).view_as(prob)
    mode=d[p.argmax(-1)]
    q=prob*((d-mode[...,None]).abs()<=7.)
    peak=(q*d).sum(-1)/q.sum(-1).clamp_min(1.e-8)
    mass=(prob*((d-mean[...,None]).abs()<=4.)).sum(-1)
    mean,peak,mass,sums=torch.stack([mean,peak,mass,prob.sum(-1)]).cpu().numpy()
    ensure(np.allclose(sums[mask],1,atol=2e-5),'Not all measured vertices were inferred')
    return dict(mean=mean,peak=peak,mass=mass)
def update(mods,obj,mesh,marks,sample,pred,rule='mean',strength=1.):
    ensure(rule in ('mean','peak','reliable') and 0<strength<=1,'Unknown adjustment')
    valid=np.isfinite(mesh).all(-1)
    delta=pred['mean'] if rule!='peak'else pred['peak']
    if rule=='reliable':delta=delta*np.minimum(pred['mass']*1.4,1.)
    mass=ndi.gaussian_filter(valid.astype('f4'),1.2)
    smooth=ndi.gaussian_filter(np.where(valid,delta,0.),1.2)/np.maximum(mass,.01)
    tie=mods.ink_tie
    # Do not move unsupported regions. Reduce the change near every mark.
    fade=1.-np.exp(-sample['dist']**2/24.)
    delta=strength*smooth*fade
    uvh,seeds,uv=tie.chart(obj,marks)
    height=(mesh.astype(float)-obj.center)@obj.ax[2]
    base=obj.center+uv@obj.ax[:2]
    try:
        h=tie.enforce(np.nan_to_num(height)+delta,seeds,uvh[:,2])
        new=tie.connect(obj,base,h,valid.copy(),seeds,marks)
    except ValueError as e:
        return mesh,dict(fallback=str(e))
    live=np.isfinite(new).all(-1)
    ensure(not (live&~valid).any(),'Proposed extension into unsupported area')
    shift=np.linalg.norm(new[live]-mesh[live],axis=-1)
    return new,dict(median_shift=float(np.median(shift)),p95_shift=float(np.percentile(shift,95)),
       maximum=float(shift.max()),over4=int((shift>4).sum()),low_mass=int((pred['mass'][live]<.5).sum()),
       removed=int((valid&~live).sum()),retained=int(live.sum()))
def refine(mods,obj,cubes,marks,mesh,model,*,views=2,rule='mean',strength=1.,ablate=False):
    pack=profile.sample(obj,cubes,mesh,marks)
    prediction=estimate(model,pack,views,ablate)
    return update(mods,obj,mesh,marks,pack,prediction,rule,strength)
