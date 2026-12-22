"""Optional single-thread fused CPU sampler for the same fixed four-mark model.
PyTorch uses the original four views, without reduced precision.
"""
import numpy as np
from numba import njit
from scipy import ndimage as nd
import torch
import guidenet,sheet,wide14,span14,pairfield14
from rectify import guides,densify
from tracking import local_peak

@njit(nogil=True)
def _sample(ct,g,n,r):
    """A trilinear, constant-zero, order-1 sample. Match ndimage Z/Y/X weights."""
    sz,sy,sx=ct.shape
    rows,cols,_=g.shape
    v=np.empty((rows,cols,2*r+1),np.uint8)
    valid=np.empty((rows//2+1,cols//2+1,2*r-15),np.bool_)
    for j in range(rows):
        for i in range(cols):
            ax,ay,az=g[j,i]
            for k in range(2*r+1):
                x=ax+(k-r)*n[0]
                y=ay+(k-r)*n[1]
                z=az+(k-r)*n[2]
                ok=0.<=x<=sx-1 and 0.<=y<=sy-1 and 0.<=z<=sz-1
                if j%2==0 and i%2==0 and 8<=k<=2*r-8:
                    valid[j//2,i//2,k-8]=ok
                if not ok:
                    v[j,i,k]=0
                    continue
                x0,y0,z0=int(x),int(y),int(z)
                x1,y1,z1=min(sx-1,x0+1),min(sy-1,y0+1),min(sz-1,z0+1)
                a,b,c=1.-(z-z0),1.-(y-y0),1.-(x-x0)
                d,e,f=1.-a,1.-b,1.-c
                p=ct[z0,y0,x0]*a*b*c+ct[z0,y0,x1]*a*b*f
                p+=ct[z0,y1,x0]*a*e*c
                p+=ct[z0,y1,x1]*a*e*f
                p+=ct[z1,y0,x0]*d*b*c
                p+=ct[z1,y0,x1]*d*b*f
                p+=ct[z1,y1,x0]*d*e*c
                p+=ct[z1,y1,x1]*d*e*f
                v[j,i,k]=min(255,int(p+.5))
    return v,valid
def sample(ct,g,n,r):
    if (ct.ndim!=3 or ct.dtype!=np.uint8 or g.ndim!=3 or g.shape[2]!=3 or
        g.shape[0]%2!=1 or g.shape[1]<1 or n.shape!=(3,) or r not in (32,72)):
        raise ValueError('Invalid CT or fixed normal lattice')
    return _sample(ct,densify(g.astype('f8',copy=False)),n.astype('f8',copy=False),int(r))

def _markers(v,g,n,rail):
    z=guides(rail,g,n,g)
    m=(v.shape[-1]-65)//2
    z[1]=sheet.connect(v[None,...,m:m+65],z[0].astype(bool))
    return z

@torch.inference_mode()
def dispatch(net,v,z):
    """Run the unmodified network. Overlap the next CPU crop with model evaluation."""
    a=next(net.parameters()).device
    ct=torch.as_tensor(v,device=a,dtype=torch.float32)
    b=torch.zeros((1,3,*v.shape),device=a,dtype=torch.float32)
    b[0,0]=ct
    x=guidenet.prepare(b)[0]
    u=torch.as_tensor(z,device=a,dtype=torch.float32)
    args=[];starts=[];axes=[]
    for row,col,depth in sheet.MIRRORS:
        d=[i+1 for i,f in enumerate([row,col,depth])if f]
        args.append(x.flip(d) if d else x)
        h=u.clone()
        if col:h=h.flip(-1)
        if depth:h[1]*=-1
        axes.append(d);starts.append(h)
    scores=net(torch.stack(args).contiguous(memory_format=torch.channels_last_3d),torch.stack(starts)).float().softmax(1)
    q=torch.stack([p.flip(ix)if ix else p for ix,p in zip(axes,scores)]).mean(0)
    return q.permute(1,2,3,0).contiguous()[:,:,8:-8]
def result(x):
    return x.cpu().numpy()

def _extend(ct,b,n,net,initial,valid,marker,field):
    h=np.zeros(b.shape[:2],float);live=np.zeros_like(h,bool)
    alarm=np.zeros_like(h)
    h[20:45]=initial
    live[20:45]=valid.any(-1)
    alarm[20:45]=wide14.clipped(initial)*4.
    calls=1
    for offset in (8,16,20):
        todo=[]
        for sign in (-1,1):
            middle=32+sign*offset
            if not live[middle].any():continue
            start=nd.gaussian_filter1d(h[middle],1.05,mode='nearest')
            shift=np.broadcast_to(np.clip(start,-64,64),(25,len(start)))
            box=b[middle-12:middle+13]+shift[...,None]*n
            view,ok=sample(ct,box,n,32)
            z=marker.copy()
            z[1]=np.clip(h[middle]-start,-8,8)
            q=dispatch(net,view,z)
            ok&=np.abs(shift[...,None]+np.arange(-24,25))<=64
            todo.append((sign,middle,shift,z,ok,q))
            calls+=1
        for sign,middle,shift,z,ok,response in todo:
            q=result(response)
            a=sheet.utility(q,16.)
            y=local_peak(np.where(ok,a,-100.),z[1])+shift
            slots=sign*np.arange(1,13)
            rows=middle+slots
            mask=ok[12+slots].any(-1)
            alarm[rows]=np.maximum(alarm[rows],np.where(live[rows]&mask,abs(y[12+slots]-h[rows]),0.))
            h[rows]=y[12+slots]
            field(rows,shift[12+slots],q[12+slots],ok[12+slots])
            live[rows]=mask&live[middle]
    mesh=b+h[...,None]*n
    live&=((mesh>=0)&(mesh<=np.array(ct.shape[::-1])-1)).all(-1)
    h[~live]=np.nan
    return h,alarm,calls

@torch.inference_mode()
def propose(ct,b,n,rail,short_net,wide_net):
    if b.shape[0]!=65 or b.dtype!=np.float64 or n.dtype!=np.float64:
        raise ValueError('Expected the original float64 plane with 65 rows')
    field=pairfield14.Field(b)
    g=b[20:45]
    v,valid=sample(ct,g,n,32)
    marker=_markers(v,g,n,rail)
    response=dispatch(short_net,v,marker)
    outer,ok=sample(ct,b,n,72)
    z=_markers(outer,b,n,rail)
    q=result(response)
    global_response=dispatch(wide_net,outer,z)
    initial=local_peak(np.where(valid,sheet.utility(q,16.),-100.),marker[1])
    if not np.isfinite(initial).all():raise ArithmeticError('Invalid guide surface')
    field(np.arange(20,45),np.zeros_like(initial),q,valid)
    local,alarm,calls=_extend(ct,b,n,short_net,initial,valid,marker,field)
    p=result(global_response)
    if not np.isfinite(p).all()or p.shape[:-1]!=ok.shape:raise ValueError('Invalid long-range prediction')
    h=pairfield14.combine(field,p,z[1],ok,local)
    changes=np.maximum(alarm,np.where(np.isfinite(local),abs(h-local),np.inf))
    p[~ok]=0.
    return h,changes,calls+1,p
