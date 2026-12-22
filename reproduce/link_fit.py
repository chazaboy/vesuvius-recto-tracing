"""Fit one or both two-click models. Only the first PHerc0332 block enters learning."""
from pathlib import Path
import sys,os,time,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs import require,sha,BASE
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import fiber_fit
from fiber_fit import trees,ray,image
from scipy.spatial import cKDTree
from link_model import *
from tighten import LocalLink,window,block

def make_bank(device):
    tags=[];lines=[];offset=0
    for i,line in trees(0):
        r=ray(line).astype('f4')
        if len(r)<56:continue
        start=np.arange(0,len(r)-48,2)
        start=start[np.all((r[start]>12)&(r[start]<500),axis=1)]
        tags.append(np.column_stack([offset+start,np.minimum(164,len(r)-1-start),np.full(len(start),i)]))
        lines.append(r);offset+=len(r)
    cloud=np.concatenate(lines)
    keys=np.concatenate(tags)
    cand=cloud[keys[::2,0]]
    tree=cKDTree(cand)
    neighbor=np.empty((len(cloud),48),np.int32)
    for i in range(0,len(cloud),4096):
        part=cloud[i:i+4096]
        idx=tree.query(part,k=48,workers=1)[1]
        neighbor[i:i+len(part)]=idx
    keys=keys.astype('i8')
    return [torch.from_numpy(x).to(device)for x in (cloud,keys,neighbor)]
def draw(bank,n):
    cloud,keys,adj=bank;dev=cloud.device
    flip=torch.rand(n,device=dev)<.5
    start,hi,kind=keys[torch.randint(len(keys),(n,),device=dev)].T
    span=torch.round(48+(hi-48)*torch.rand(n,device=dev)).long()
    a=torch.where(flip,start+span,start)
    b=torch.where(flip,start,start+span)
    u=cloud[a];v=cloud[b]
    alts=keys[::2][adj[b].long()]
    other=cloud[alts[:,:,0]]
    dist=torch.linalg.norm(other-v[:,None],dim=2)
    chord=torch.linalg.norm(v-u,dim=1,keepdim=True)
    diff=abs(torch.linalg.norm(other-u[:,None],dim=2)-chord)
    good=(alts[:,:,2]!=kind[:,None])&(dist>=6.)&(dist<48.)&(diff<=5.)
    use=(torch.rand(n,device=dev)<.42)&good.any(1)
    index=(torch.rand(dist.shape,device=dev)*good).argmax(1)
    far=other[torch.arange(n,device=dev),index]
    pair=torch.stack([u,torch.where(use[:,None],far,v)],1)
    # Resample the hand annotation at the most likely transverse planes, keeping hairpins local.
    frac=torch.linspace(0,1,33,device=dev)
    j=torch.arange(-16,17,device=dev)
    ref_ix=(span[:,None]*frac).round().long()
    ii=(ref_ix[:,:,None]+j).clamp(min=0).minimum(span[:,None,None])
    ix=a[:,None,None]+torch.where(flip[:,None,None],-ii,ii)
    truth=cloud[ix]
    return pair,truth,~use,j
def loss(net,a,g,bank,batch):
    pair,truth,ok,j=draw(bank,batch)
    ang=torch.rand(len(pair),device=a.device)*(2*np.pi)
    fr=view_frame(pair,ang)
    inp=features(a,fr,g)
    # Subvoxel interpolation and scan contrast jitter; per-window geometry stays fixed.
    inp[:,:5]=inp[:,:5]*torch.empty_like(ang).uniform_(.75,1.25)[:,None,None,None,None]
    with torch.autocast('cuda',enabled=True,dtype=torch.bfloat16):
        raw,score=net(inp)
    ref,basis,length=fr
    delta=(truth-ref[:,:,None])
    z=(delta*basis[:,None,None,2]).sum(-1)
    near=(-.25*z.square()-.01*j.square()).softmax(-1)
    center=(delta*near[...,None]).sum(-2)
    target=center@basis[:,:2].transpose(1,2)
    label=(-.095*(target[:,:,None]-g[2][None,None]).square().sum(-1)).softmax(-1)
    ce=-(label*raw.log_softmax(-1)).sum(-1)
    xy=raw.softmax(-1)@g[2]
    err=torch.linalg.vector_norm(xy-target,dim=-1)
    keep=ok[:,None]*(target.abs().amax(-1)<35.)
    keep[:,[0,-1]]=False
    v=(keep*(ce+.17*torch.log1p(err.square()))).sum()/keep.sum().clamp_min(1)
    b=F.binary_cross_entropy_with_logits(score,ok.float())
    return v+.4*b,torch.stack([v.detach(),b.detach(),keep.float().mean(),((err.detach()<4.)*keep).sum()/keep.sum().clamp_min(1)])
def train(opt):
    dst=B/opt.folder;dst.mkdir()
    device=torch.device('cuda')
    torch.set_num_threads(1);torch.manual_seed(812049)
    torch.backends.cudnn.allow_tf32=False
    a=image_tensor(image(0),device)
    m=Link().to(device=device,memory_format=torch.channels_last_3d)
    g=make_grid(device)
    print('params',sum(x.numel()for x in m.parameters()),flush=True)
    data=make_bank(device)
    print('pool',len(data[0]),len(data[1]),flush=True)
    optimizer=torch.optim.AdamW(m.parameters(),lr=opt.lr,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=opt.lr,total_steps=opt.steps,pct_start=.08)
    st=time.perf_counter();log=[];last=st
    meta=dict(config=vars(opt),model=sha(BASE/'core14/link_model.py'),setup=sha(Path(__file__)),basis=sha(BASE/'core14/tracefiber.py'))
    with (dst/'inputs.json').open('x')as f:json.dump(meta,f,indent=2)
    for i in range(1,opt.steps+1):
        optimizer.zero_grad(set_to_none=True)
        val,obs=loss(m,a,g,data,opt.batch)
        val.backward();nn.utils.clip_grad_norm_(m.parameters(),2.);optimizer.step();sched.step()
        log.append(obs)
        if i==opt.steps or i%opt.log==0:
            stats=torch.stack(log).mean(0).tolist();t=time.perf_counter()
            if not np.isfinite(stats).all():raise ArithmeticError('nonfinite')
            print(i,*np.round(stats,4),round(t-st,2),round((t-last)*1000/len(log),1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
            with (dst/'log.txt').open('a')as f:print(i,*stats,t-st,file=f)
            log=[];last=t
        if i==opt.steps or i%opt.save==0 or (B/'pause').is_file():
            with (dst/f'link-{i}.npz').open('xb')as f:np.savez(f,**{k:x.cpu().numpy()for k,x in m.state_dict().items()})
            if (B/'pause').is_file():return

def local_loss(head,net,a,g0,g,bank,batch):
    pair,truth,ok,j=draw(bank,batch)
    ang=torch.rand(len(pair),device=a.device)*(2*np.pi)
    fr=view_frame(pair,ang)
    ref,basis,length=fr
    with torch.no_grad():
        xx=features(a,fr,g0)
        with torch.autocast('cuda',dtype=torch.bfloat16):r=head(xx)
        pred,match,mse=decode(r,g0,fr)
        # Smooth perturbations cover minority cases with inaccurate initial paths.
        knots=torch.randn(batch,2,7,device=a.device)
        drift=F.interpolate(knots,size=33,mode='linear',align_corners=True).transpose(1,2)
        ramp=torch.linspace(-1,1,33,device=a.device)
        scale=torch.rand(batch,1,1,device=a.device).square()*3.
        drift=drift*(1.-ramp**6)[None,:,None]*scale
        pred=pred+drift@basis[:,:2]
        pred[:,[0,-1]]=pair
    inp=block(a,(pred,basis,length),g)
    inp[:,:5]=inp[:,:5]*torch.empty_like(ang).uniform_(.75,1.25)[:,None,None,None,None]
    with torch.autocast('cuda',dtype=torch.bfloat16):raw,score=net(inp)
    delta=truth-pred[:,:,None]
    z=(delta*basis[:,None,None,2]).sum(-1)
    near=(-.5*z.square()-.008*j.square()).softmax(-1)
    center=(delta*near[...,None]).sum(-2)
    target=center@basis[:,:2].transpose(1,2)
    label=(-.42*(target[:,:,None]-g[2][None,None]).square().sum(-1)).softmax(-1)
    ce=-(label*raw.log_softmax(-1)).sum(-1)
    xy=raw.softmax(-1)@g[2]
    err=torch.linalg.vector_norm(xy-target,dim=-1)
    keep=ok[:,None]*(target.abs().amax(-1)<8.)
    keep[:,[0,-1]]=False
    u=(keep*(ce+.2*torch.log1p(err.square()))).sum()/keep.sum().clamp_min(1)
    b=F.binary_cross_entropy_with_logits(score,ok.float())
    return u+.45*b,torch.stack([u.detach(),b.detach(),keep.float().mean(),((err.detach()<2.)*keep).sum()/keep.sum().clamp_min(1)])
def train_local(opt):
    dst=B/opt.folder;dst.mkdir()
    device=torch.device('cuda')
    torch.set_num_threads(1);torch.manual_seed(311881)
    torch.backends.cudnn.allow_tf32=False
    a=image_tensor(image(0),device)
    first=(B/'first/link-2.npz')if args.probe else B/'first/link-10000.npz'
    base=read(first,device)
    m=LocalLink().to(device=device,memory_format=torch.channels_last_3d)
    g0=make_grid(device);g=window(device)
    data=make_bank(device)
    optimizer=torch.optim.AdamW(m.parameters(),lr=opt.lr,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=opt.lr,total_steps=opt.steps,pct_start=.08)
    st=time.perf_counter();log=[];last=st
    meta=dict(config=vars(opt),frozen=sha(first),model=sha(BASE/'core14/tighten.py'),setup=sha(Path(__file__)),priors=sha(Path(__file__)))
    with (dst/'inputs.json').open('x')as f:json.dump(meta,f,indent=2)
    for i in range(1,opt.steps+1):
        optimizer.zero_grad(set_to_none=True)
        val,obs=local_loss(base,m,a,g0,g,data,opt.batch)
        val.backward();nn.utils.clip_grad_norm_(m.parameters(),2.);optimizer.step();sched.step()
        log.append(obs)
        if i==opt.steps or i%opt.log==0:
            stats=torch.stack(log).mean(0).tolist();t=time.perf_counter()
            if not np.isfinite(stats).all():raise ArithmeticError('nonfinite')
            print(i,*np.round(stats,4),round(t-st,2),round((t-last)*1000/len(log),1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
            with (dst/'log.txt').open('a')as f:print(i,*stats,t-st,file=f)
            log=[];last=t
        if i==opt.steps or i%opt.save==0 or (B/'pause').is_file():
            with (dst/f'focus-{i}.npz').open('xb')as f:np.savez(f,**{k:x.cpu().numpy()for k,x in m.state_dict().items()})
            if (B/'pause').is_file():return

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True,help='Dataset004 directory with nml and imagesTr')
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--stage',choices=['both','coarse','local'],default='both')
    parser.add_argument('--probe',action='store_true',help='Two test steps per stage, without replacing the published weights')
    args=parser.parse_args()
    B=args.work
    B.mkdir(exist_ok=True,parents=True)
    fiber_fit.folder=args.source
    for name,h in fiber_fit.inputs.items():require(sha(args.source/name)==h,name)
    if args.stage!='local':train(argparse.Namespace(folder='first',steps=2 if args.probe else 10000,log=200,batch=24,lr=.002,save=2000))
    if args.stage!='coarse':train_local(argparse.Namespace(folder='second',steps=2 if args.probe else 8000,log=250,batch=24,lr=.002,save=2000))
