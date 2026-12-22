"""Train a separate ±64 guide on the original 31 training blocks. No other regions are opened."""
from pathlib import Path
import os,sys,time,json,argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from inputs import check,locate,require,note,sha,cube,BASE,META,np
from scipy import ndimage as nd
import torch,guidenet,sheet
import torch.nn.functional as F

def guide(ct,rail):
    g,n=sheet.directions(ct,rail,64)
    p=g[32]
    m=np.linalg.norm(p[:,None]-rail[None],axis=-1).min(1)<1e-5
    require(m.sum()==4,'Expected four anchors')
    line=nd.map_coordinates(ct,np.moveaxis((p[:,None]+np.arange(-32,33)[:,None]*n)[...,::-1],-1,0),order=1,prefilter=False)
    dense=np.zeros((1,1,2*len(p)-1,65),'u1')
    dense[0,0,::2]=line
    return p,n,(g[33,0]-p[0])/2,np.stack([m,sheet.connect(dense,m)])
def bank(a):
    groups=check()['original31']
    require(len(groups)==31,'Training split changed')
    panel,_=locate(a.scroll_trace)
    from surface_spatial_data import extra_guides
    store=a.work/'frames'
    store.mkdir(exist_ok=True,parents=True)
    regions=groups[:1]if a.probe else groups
    N=len(regions)
    # Float32 trilinear reads from a contiguous bank. Out-of-volume samples are
    # explicitly suppressed, so adjacent blocks never supply training context.
    images=torch.empty((N,256,256,256),device='cuda',dtype=torch.float32)
    labels=torch.empty_like(images,dtype=torch.int32)
    lines=[]
    for i,k in enumerate(regions):
        x,y=(cube(a.cubes,k,j,a.fetch)for j in ('volume','mask'))
        images[i].copy_(torch.from_numpy(x.copy()))
        labels[i].copy_(torch.from_numpy(y.astype('i4')))
        items=list(panel.guides(y))+list(extra_guides(y))
        f=store/(k+'.npz')
        desc=dict(inputs=META['hashes'][k],code=sha(Path(__file__)),regions=regions)
        if not f.exists():
            curves=[]
            for target,rail in items:
                line,n,b,z=guide(x,rail)
                row=np.zeros((40,5),'f4')
                row[:len(line),:3]=line
                row[:len(line),3:]=z.T
                curves.append((row,[*n,*b,float(target),len(line)]))
            with f.open('xb')as h:np.savez(h,data=np.stack([v[0]for v in curves]),aux=np.array([v[1]for v in curves],'f4'))
            note(f.with_suffix('.json'),dict(**desc,hash=sha(f)))
        require(json.loads(f.with_suffix('.json').read_bytes())==dict(**desc,hash=sha(f)),'Different chart inputs')
        with np.load(f,allow_pickle=False)as z:
            require(len(z['data'])==len(items),'Missing guides')
            lines.extend((i,row,pose)for row,pose in zip(z['data'],z['aux']))
        print('block',i+1,len(lines),flush=True)
    ids=np.array([v[0]for v in lines])
    line=torch.as_tensor(np.stack([v[1]for v in lines]),device='cuda')
    pose=torch.as_tensor(np.stack([v[2]for v in lines]),device='cuda')
    size=np.array([int(v[2][-1])for v in lines])
    require(a.probe or len(lines)==4509,'Unexpected guide count')
    return images.reshape(1,1,-1,256,256),labels,ids,line,pose,size
def batch(pack,rng,idx,length=19,origin=False):
    images,labels,ids,line,pose,size=pack
    take=np.floor(rng.random(len(idx))*(size[idx]-length+1)).astype(int)
    if origin:take*=0
    device=line.device
    block=torch.as_tensor(ids[idx],device=device)
    cols=torch.arange(length,device=device)
    rows=torch.as_tensor(idx,device=device)
    records=line[rows[:,None],cols+torch.as_tensor(take,device=device)[:,None]]
    g=records[:,:,:3]
    z=records[:,:,3:].transpose(1,2).contiguous()
    frame=pose[rows]
    dens=g.new_empty((len(idx),2*length-1,3))
    dens[:,::2]=g;dens[:,1::2]=.5*(g[:,:-1]+g[:,1:])
    q=dens[:,None,:,None]+torch.arange(-64,65,device=device)[None,:,None,None,None]*frame[:,None,None,None,3:6]
    q=q+torch.arange(-72,73,device=device)[None,None,None,:,None]*frame[:,None,None,None,:3]
    inside=(q.amin(-1)>=0)&(q.amax(-1)<=255)
    u=q[:,::2,::2].round().long()
    ok=(u.amin(-1)>=0)&(u.amax(-1)<256)
    x,y,t=u.clamp(0,255).unbind(-1)
    actual=labels[block[:,None,None,None],t,y,x]
    b=torch.where(actual==frame[:,6,None,None,None],2,(actual>0).long())
    b[~ok]=-1
    # PyTorch expects the final coordinate to be z. Align centers exactly.
    q[...,2]+=256*block[:,None,None,None]
    q*=q.new_tensor([2/255,2/255,2/(images.shape[2]-1)])
    q-=1.
    shape=q.shape[:-1]
    v=F.grid_sample(images,q.reshape(1,-1,*q.shape[2:]),mode='bilinear',padding_mode='zeros',align_corners=True).reshape(shape)
    v[~inside]=0
    if origin:return v,z,b
    axes=[k+1 for k in range(3)if rng.random()<.5]
    if axes:
        v=v.flip(axes);b=b.flip(axes)
        if 2 in axes:z=z.flip(-1)
        if 3 in axes:z[:,1]*=-1
    a=torch.zeros((len(idx),3,*shape[1:]),device=device)
    a[:,0]=((v.round()-128.)/48.)*(.84+.32*torch.rand(len(idx),1,1,1,device=device))
    a[:,0]+=torch.randn(len(idx),1,1,1,device=device)*.17
    if rng.random()<.33:z[:,1]=0.
    return a.contiguous(memory_format=torch.channels_last_3d),z,b
def test_bank(pack,a):
    rng=np.random.default_rng(356)
    images,labels,ids,line,pose,size=pack
    # Check interpolation, nearest labels, origin, and orientation on first and last.
    for i in (0,len(ids)//2,len(ids)-1):
        v,z,b=batch(pack,rng,np.array([i]),origin=True)
        k=check()['original31'][int(ids[i])]
        ct=cube(a.cubes,k,'volume',False)
        lab=cube(a.cubes,k,'mask',False)
        guide=line[i,:19].cpu().numpy()
        frame=pose[i].cpu().numpy()
        along=guide[:,:3]
        m=np.empty((37,3),'f4');m[::2]=along;m[1::2]=.5*(along[1:]+along[:-1])
        points=(m[None,:,None]+np.arange(-64,65,dtype='f4')[:,None,None,None]*frame[3:6])
        points=points+np.arange(-72,73,dtype='f4')[:,None]*frame[:3]
        raw=nd.map_coordinates(ct,np.moveaxis(points[...,::-1],-1,0),order=1,prefilter=False,output='f4')
        diff=abs(raw-v[0].cpu().numpy())
        from surface_benchmark import labels_at
        got=labels_at(lab,points[::2,::2])
        y=np.where(got==frame[6],2,np.sign(got))
        disagree=int((y!=b[0].cpu().numpy()).sum())
        print('grid',i,'max, mean, label disagreements',float(diff.max()),float(diff.mean()),disagree,flush=True)
        require(diff.max()<.25 and diff.mean()<.02 and not disagree,'Unexpected frame displacement')
        require(np.array_equal(z[0].cpu().numpy().T,guide[:,3:]),'Unexpected marker order')
def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(231421)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    rng=np.random.default_rng(231421)
    pack=bank(a)
    test_bank(pack,a)
    weights=BASE/'core14/plain31/guide-16000.npz'
    model=guidenet.load(weights,'cuda').train().requires_grad_(True)
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.015)
    w=torch.tensor([1.,1.,1.35],device='cuda')
    n=6 if a.probe else 5200
    size=2
    cfg=dict(seed=231421,steps=n,batch=size,blocks=check()['original31'],initial=sha(weights),file=sha(__file__))
    dest=a.work/'train';dest.mkdir(exist_ok=True)
    plan=dest/'config.json'
    if not plan.exists():note(plan,cfg)
    require(json.loads(plan.read_bytes())==cfg,'Changed fit plan')
    start=0
    checkpoint=dest/'resume.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        start=state['done']
        rng.bit_generator.state=state['generator']
        torch.cuda.set_rng_state(state['cuda'])
        del state
    t=time.perf_counter()
    history=[]
    for step in range(start+1,n+1):
        for g in opt.param_groups:g['lr']=(.00003+.00048*(.5+.5*np.cos(np.pi*step/n)))*min(1.,step/80)
        opt.zero_grad(set_to_none=True)
        x,z,y=batch(pack,rng,rng.integers(len(pack[-1]),size=size))
        with torch.autocast('cuda',dtype=torch.bfloat16):scores=model(x,z)
        loss=F.cross_entropy(scores.float(),y,weight=w,ignore_index=-1,reduction='none')
        p=scores.float().softmax(1)[:,2]*(y>=0)
        tmask=y==2
        dice=1.-(2*(p*tmask).sum()+1.)/((p+tmask).sum()+1.)
        contact=(F.max_pool3d(tmask.float()[:,None],(1,1,15),1,(0,0,7))[:,0]>0)&(y==1)
        side=(loss*contact).sum()/(contact.sum()+1000)
        # The central ray criterion is P(target) high and P(neighbor) low.
        # Compete over depth only where an independent target exists.
        core=tmask[...,8:-8]
        logits=scores.float()[:,2,...,8:-8]-torch.logsumexp(scores.float()[:,:2,...,8:-8],dim=1)
        logp=F.log_softmax(logits,dim=-1)
        occupied=core.any(-1)
        mass=torch.logsumexp(torch.where(core,logp,-1.e4),dim=-1)
        order=-(mass*occupied).sum()/occupied.sum().clamp(min=1.)
        objective=loss.mean()+.40*loss[...,48:97].mean()+.30*dice+.045*side+.08*order
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append(torch.stack([objective.detach(),dice.detach(),order.detach()]))
        if step%100==0 or step==n:
            a0=torch.stack(history).mean(0).cpu().numpy();history=[]
            print('step',step,a0.round(4),round(time.perf_counter()-t,2),'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
        if step%400==0 or step==n:
            tmp=dest/'next.pt'
            torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),generator=rng.bit_generator.state,cuda=torch.cuda.get_rng_state(),done=step),tmp)
            tmp.replace(checkpoint)
            if step in (2400,n):
                path=dest/f'wide-{step}.npz'
                if not path.exists():np.savez(path,**{k:v.cpu().numpy()for k,v in model.state_dict().items()})
            if (a.work/'pause').exists():return
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('scroll-trace','cubes','work'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--fetch',action='store_true')
    train(p.parse_args())
