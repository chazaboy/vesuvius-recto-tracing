"""A guide-only API for following individual centerlines in a native 3-D CT cube."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

def unit(a):
    return F.normalize(a,dim=-1,eps=1e-6)

def image_tensor(ct,device):
    if ct.ndim!=3 or ct.dtype!=np.uint8:raise ValueError('Expected a native uint8 Z,Y,X scan')
    return torch.tensor(ct,device=device,dtype=torch.float32)[None,None]

def axes(t,angle=None):
    # Robust to up/down or a nearly vertical trajectory.
    w=F.one_hot(abs(t).argmin(-1),3).float()
    u=unit(torch.linalg.cross(w,t))
    v=torch.linalg.cross(t,u)
    if angle is not None:
        a=angle[:,None].sin();b=angle[:,None].cos()
        u,v=b*u+a*v,b*v-a*u
    return torch.stack((u,v,t),1)

def lattice(device):
    z,y,x=torch.meshgrid(torch.arange(-10,16,2,device=device),torch.arange(-8,9,device=device),torch.arange(-8,9,device=device),indexing='ij')
    return torch.stack((x,y,z),-1).float()

def sample(a,center,basis,grid,history):
    """Rectify the native CT around the incoming trajectory, with measured history marks."""
    n=len(center)
    uv=grid[0,:,:,:2]
    coord=(grid.view(-1,3)@basis)+center[:,None,:]
    extent=coord.new_tensor(list(a.shape[-1:1:-1]))-1
    norm=(coord*2/extent-1).view(1,n*len(grid),17,17,3)
    slab=F.grid_sample(a,norm,align_corners=True,padding_mode='border',mode='bilinear').view(n,len(grid),17,17)
    hist=(history-center[:,None,:])@basis.transpose(1,2)
    marks=(-.25*(uv-hist[:,:,None,None,:2]).square().sum(-1)).exp()
    ct=(slab-slab.mean((1,2,3),keepdim=True))*(1/36)
    return torch.cat((ct,marks),dim=1)
class Res(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c),nn.SiLU(),
                                nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c))
    def forward(self,x):
        return F.silu(x+self.body(x))
class Follower(nn.Module):
    def __init__(self,c=32):
        super().__init__()
        self.model=nn.Sequential(nn.Conv2d(16,c,3,padding=1,bias=False),nn.BatchNorm2d(c),nn.SiLU(),
                                  Res(c),Res(c),Res(c),Res(c),nn.Conv2d(c,4,1))
    def forward(self,x):
        return self.model(x)
def load(path,device):
    m=Follower()
    with np.load(path,allow_pickle=False)as z:m.load_state_dict({k:torch.from_numpy(z[k])for k in z.files})
    return m.to(device,memory_format=torch.channels_last).eval().requires_grad_(False)

@torch.inference_mode()
def follow(m,ct,starts,nsteps=32,mode='learned',angles=1,limit=4,temperature=.8):
    """Only 3 prior positions at about -10,-5,0 voxels and image data enter this function."""
    if starts.ndim!=3 or starts.shape[1:]!=(3,3)or not np.isfinite(starts).all():raise ValueError('need three start points')
    a=image_tensor(ct,next(m.parameters()).device) if isinstance(ct,np.ndarray)else ct
    points=list(torch.as_tensor(starts,device=a.device,dtype=torch.float32).unbind(1))
    grid=lattice(a.device)
    probs=[];uv=grid[0,:,:,:2].reshape(-1,2)
    for i in range(nsteps):
        center=points[-1]
        hist=torch.stack(points[-3:],dim=1)
        t=unit(center-points[-3])
        if mode=='line':
            points.append(center+5*t);probs.append(t[:,0]*0)
            continue
        predictions=[];certainty=[]
        for k in range(angles):
            basis=axes(t,None if k==0 else t.new_full((len(t),),k*np.pi/angles))
            x=sample(a,center,basis,grid,hist)
            if mode=='peak':
                near=x[:,6:10].mean(1,keepdim=True)
                smooth=F.avg_pool2d(near,3,stride=1,padding=1)
                score=smooth.flatten(1)*4-uv.square().sum(-1)/9
                heat=score[:,None,:].expand(-1,4,-1)
            elif mode=='learned':
                heat=m(x.contiguous(memory_format=torch.channels_last)).float().flatten(2)
            else:raise ValueError(mode)
            prob=(heat/temperature).softmax(-1)
            av=prob@uv
            perp=.78*av[:,1]+.18*av[:,2]*.5+.04*av[:,0]
            conf=(prob[:,1]*((uv[None]-perp[:,None]).square().sum(-1)<6.25)).sum(-1)
            predictions.append((perp[:,None,:]@basis[:,:2]).squeeze(1))
            certainty.append(conf)
        residual=torch.stack(predictions).mean(0)
        length=torch.linalg.vector_norm(residual,dim=-1,keepdim=True)
        residual=residual*torch.clamp(limit/length.clamp_min(1e-5),max=1.)
        points.append(center+5*t+residual)
        probs.append(torch.stack(certainty).mean(0))
    return torch.stack(points[3:],1).cpu().numpy(),torch.stack(probs,1).cpu().numpy()
