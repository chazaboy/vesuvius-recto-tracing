"""Transport oriented cross sections in the local CT frame at fixed arc length."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tracefiber import *

@torch.inference_mode()
def path(model,a,starts,steps=32,rotations=4,arc=True,lateral=.78,temp=.8,short=0.,step=5.,slow=0.):
    """Predict the full line. Three history points at length -10, -5 and 0 are visible."""
    if starts.ndim!=3 or starts.shape[1:]!=(3,3) or not np.isfinite(starts).all():raise ValueError('Expected Bx3x3 finite starts')
    device=a.device
    points=list(torch.as_tensor(starts,device=device,dtype=torch.float32).unbind(1))
    if (torch.linalg.norm((points[-1]-points[0]),dim=1)<1.).any():raise ValueError('Degenerate start')
    grid=lattice(device)
    uv=grid[0,:,:,:2].reshape(-1,2)
    n=len(starts)
    scores=[];cert=[]
    angle=(torch.arange(rotations,device=device)[:,None]*(np.pi/rotations)).expand(-1,n).flatten()
    for j in range(steps):
        center=points[-1]
        hist=torch.stack(points[-3:],dim=1)
        t=unit((1-short)*unit(center-points[-3])+short*unit(center-points[-2]))
        basis=axes(t.repeat(rotations,1),angle)
        x=sample(a,center.repeat(rotations,1),basis,grid,hist.repeat(rotations,1,1))
        prob=(model(x.contiguous(memory_format=torch.channels_last)).float().flatten(2)/temp).softmax(-1)
        av=prob@uv
        perp=lateral*av[:,1]+(.96-lateral)*av[:,2]*.5+.04*av[:,0]
        confidence=(prob[:,1]*((uv[None]-perp[:,None]).square().sum(-1)<6.25)).sum(-1)
        mov=(perp[:,None,:]@basis[:,:2]).view(rotations,n,3)
        residual=mov.mean(0)
        length=torch.linalg.vector_norm(residual,dim=-1,keepdim=True)
        residual=residual*torch.clamp(4./length.clamp_min(1e-5),max=1.)
        vec=step*t+residual
        if arc:vec=unit(vec)*(step-slow)
        new=center+vec
        scores.append(confidence.view(rotations,n).mean(0))
        cert.append((mov-residual).square().sum(-1).mean(0).sqrt())
        points.append(new)
    return tuple(torch.stack(z,1).cpu().numpy()for z in (points[3:],scores,cert))
