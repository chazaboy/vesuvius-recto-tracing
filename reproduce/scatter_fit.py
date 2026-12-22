"""Learn profile corrections on 57 chart crops and leave all 20 development crops out."""
from pathlib import Path
import sys,argparse,time,hashlib
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import scatter_data as data,scatter14 as net,recto14
from scatter_data import np,read,save,sha,check
from scatter14 import torch,F
STEPS=(800,2400,5200,8000)
SEED=272672
def setup(device):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if device=='cuda':check(torch.cuda.is_available(),'CUDA needed')
def training(folder,probe):
    frames=[]
    for r,count,item,t in data.loaded(folder,'fit'):
        if t is None:continue
        check('reference'not in t and 'where'not in t,'Development case in training')
        q=net.prepared(t,'cpu')
        depth=t['depth']
        q['target']=torch.from_numpy(depth)
        q['choice']=np.argwhere(np.isfinite(depth))
        frames.append(q)
        if probe and len(frames)==5:break
    check(len(frames)==(5 if probe else 114),'Incomplete fitting set')
    h,w=np.max([q['raw'].shape[:2]for q in frames],0)
    table={}
    for k in ('raw','ok','dist','gradient','profile','profile_ok','target'):
        first=frames[0][k]
        if k in ('profile','profile_ok'):
            table[k]=torch.stack([t[k]for t in frames]).cuda()
            continue
        field=torch.full((len(frames),h,w,*first.shape[2:]),dict(target=float('nan'),dist=180.).get(k,0),
                         device='cuda',dtype=first.dtype)
        for i,t in enumerate(frames):
            a=t[k]
            field[i,:len(a),:a.shape[1]].copy_(a)
        table[k]=field
    return table,[v['choice']for v in frames]
def batch(pool,rng,bsize,width):
    t,points=pool
    ids=rng.integers(len(points),size=bsize)
    pivots=np.array([points[k][rng.integers(len(points[k]))]for k in ids])
    pivots+=rng.integers(-width//4,width//4+1,size=(len(ids),2))
    take=torch.as_tensor(ids,device='cuda')
    delta=torch.arange(width,device='cuda')-width//2
    coords=torch.as_tensor(pivots,device='cuda')
    y=coords[:,0,None]+delta
    x=coords[:,1,None]+delta
    if rng.random()<.5:y=y.flip(1)
    if rng.random()<.5:x=x.flip(1)
    _,H,W=t['target'].shape
    at=(take[:,None,None],y.clamp(0,H-1)[:,:,None],x.clamp(0,W-1)[:,None,:])
    raw,ok,grad,d,truth=[t[k][at]for k in ('raw','ok','gradient','dist','target')]
    clip=(y>=0)&(y<H)
    clip=clip[:,:,None]&((x>=0)&(x<W))[:,None,:]
    ok=ok&clip[...,None]
    truth=truth.masked_fill(~clip,float('nan'))
    v=t['profile_ok'][take]
    tpl=t['profile'][take]
    if rng.random()<.5:
        raw,ok,grad,d,truth=(a.transpose(1,2)for a in (raw,ok,grad,d,truth))
    reverse=rng.random()<.5
    shift=None
    if rng.random()<.78:
        m=int(rng.integers(2,5))
        g=torch.randn(bsize,1,m,m,device='cuda')*rng.uniform(1.,4.6)
        shift=F.interpolate(g,(width,width),mode='bicubic',align_corners=True)[:,0]
        shift+=torch.randn(bsize,1,1,device='cuda')*rng.uniform(0.,3.5)
        shift=shift.clamp(-10,10)*(1.-torch.exp(-d.square()/42))
        truth=truth-shift
    features,support=net.inputs(raw,ok,grad,d,tpl,v,shift,reverse,ablate=rng.random()<.15,augment=True)
    return features,support,-truth if reverse else truth

def objective(logits,ok,y):
    d=net.axis(y.device)
    valid=y.isfinite()&ok.any(-1)
    diff=d-y.nan_to_num()[...,None].clamp(-24.,24.)
    target=(-.5*(diff/1.15).square()).masked_fill(~ok,-1.e4).softmax(-1)
    logp=logits.masked_fill(~ok,-1.e4).log_softmax(-1)
    n=valid.sum().clamp_min(1)
    nll=(-(logp*target).sum(-1)*valid).sum()/n
    prob=logp.exp()
    e=(prob*diff).sum(-1)
    err=((torch.sqrt(1.+e.square())-1)*valid).sum()/n
    spread=((prob*diff.abs()).sum(-1)*valid).sum()/n
    piece=0
    for dim in (1,2):
        left,right=valid.narrow(dim,0,valid.shape[dim]-1),valid.narrow(dim,1,valid.shape[dim]-1)
        use=left&right
        piece=piece+((torch.sqrt(1.+torch.diff(e,dim=dim).square())-1)*use).sum()/use.sum().clamp_min(1)
    loss=nll+.1*err+.08*piece+.055*spread
    return loss,torch.stack([nll.detach(),err.detach(),piece.detach(),spread.detach()])
def fit(a):
    setup('cuda')
    folder=a.out
    rng=np.random.default_rng(SEED)
    model=net.Recto().to('cuda',memory_format=torch.channels_last_3d)
    start=time.perf_counter()
    cfg=dict(programs={p.name:sha(p)for p in [Path(__file__),Path(net.__file__),Path(data.__file__),
        Path(recto14.__file__),Path(net.profile.__file__)]},data=sha(a.frames/'sealed.json'),seed=SEED,
        updates=list(STEPS),parameters=sum(p.numel()for p in model.parameters()),torch=str(torch.__version__),
        batch=a.batch,width=a.width,probe=a.probe)
    save(folder/'config.json',cfg)
    pool=training(a.frames,a.probe)
    print('Loaded',len(pool[1]),round(time.perf_counter()-start,3),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.015)
    initial=0;resume=folder/'resume.pt'
    if resume.exists():
        r=torch.load(resume,map_location='cpu',weights_only=True)
        model.load_state_dict(r['model']);opt.load_state_dict(r['opt']);initial=r['step']
        rng.bit_generator.state=r['rng'];torch.cuda.set_rng_state(r['cuda'])
        del r
    stats=[]
    epochs=16 if a.probe else STEPS[-1]
    for i in range(initial+1,epochs+1):
        lr=(.00003+.00052*(.5+.5*np.cos(np.pi*i/STEPS[-1])))*min(1.,i/90)
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True)
        x,ok,y=batch(pool,rng,a.batch,a.width)
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
        loss,metrics=objective(logits.float(),ok,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        stats.append(metrics)
        if i==1 or i%200==0 or i==epochs:
            print(i,torch.stack(stats).mean(0).cpu().numpy().round(4),round(time.perf_counter()-start,2),
                 'GB',round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)
            stats=[]
        if i%400==0 or i==epochs:
            if i in STEPS or a.probe:
                f=folder/f'profile-{i}.npz'
                if not f.exists():
                    with f.open('xb')as out:np.savez(out,**{k:q.cpu().numpy()for k,q in model.state_dict().items()})
                with np.load(f,allow_pickle=False)as z:check(all(np.array_equal(z[k],v.cpu().numpy())for k,v in model.state_dict().items()),'Changed weights')
            tmp=folder/'next.pt'
            torch.save(dict(step=i,model=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,
                            cuda=torch.cuda.get_rng_state()),tmp)
            tmp.replace(resume)
            if (folder/'pause').exists():return
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('frames','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--width',type=int,default=40)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--probe',action='store_true')
    fit(p.parse_args())
