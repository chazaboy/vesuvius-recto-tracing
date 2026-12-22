"""Test axial alignment on a new copy of the 31-source wide checkpoint.
Evaluation never supplies a reference surface or membership mask to either model.
"""
from pathlib import Path
import sys,os,time,json,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import wide_fit as base
from wide_fit import check,locate,require,sha,cube,BASE,META,np,torch,F,guidenet
import axiswide14 as ax,lasagna14
from wide_replay import lock,read

def device_setup():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
def single(root,k,ct,provider=None):
    path=root/(k+'.npy')
    receipt=path.with_suffix('.json')
    info=dict(volume=META['hashes'][k]['volume'],extractor=sha(Path(ax.__file__)),model=lasagna14.WEIGHT)
    if not receipt.exists():
        require(provider is not None,'Generate field cache first')
        root.mkdir(parents=True,exist_ok=True)
        t=time.perf_counter()
        data=ax.field(ct,provider).cpu().numpy()
        p=path.with_suffix('.tmp')
        with p.open('xb')as f:np.save(f,data)
        p.rename(path)
        lock(receipt,dict(info=info,digest=sha(path),seconds=time.perf_counter()-t))
    record=read(receipt)
    require(record['info']==info and sha(path)==record['digest'],'Different orientation field')
    a=np.load(path,allow_pickle=False)
    require(a.shape==(6,128,128,128)and a.dtype==np.uint8,'Field geometry')
    return a,record['seconds']
def cache(a):
    provider=lasagna14.initialize(a.villa,a.sd2,'cuda')
    names=check()['original31']
    if a.probe:names=names[:1]
    for k in names:
        if (a.out/'pause').exists():return
        ct=cube(a.cubes,k,'volume',a.fetch)
        raw,elapsed=single(a.out/'features',k,ct,provider)
        p=raw[:3].sum(0)/255.
        print(k,round(elapsed,2),np.round([p.mean(),p.max(),(p>.1).mean()],4),flush=True)
    if not a.probe:lock(a.out/'train-fields.json',{k:sha(a.out/'features'/(k+'.json'))for k in names})
def arrange(a,N):
    bank=torch.empty(6,N*128,128,128,device='cuda',dtype=torch.float32)
    for i,k in enumerate(check()['original31'][:N]):
        x,_=single(a.out/'features',k,None)
        bank[:,i*128:i*128+128]=ax.unpack(torch.from_numpy(x).to('cuda'))
    return bank[None]
def batch(pack,fields,rng,ids,mode=None,L=19):
    im,labels,src,lines,poses,widths=pack
    offset=np.floor(rng.random(len(ids))*(widths[ids]-L+1)).astype(int)
    ind=torch.as_tensor(ids,device=lines.device)
    j=torch.as_tensor(offset,device=lines.device)[:,None]+torch.arange(L,device=lines.device)
    piece=lines[ind[:,None],j]
    pose=poses[ind]
    local=im,labels,src[ids],piece,pose,np.full(len(ids),L)
    v,z,y=base.batch(local,rng,np.arange(len(ids)),length=L,origin=True)
    d=torch.arange(-72.,73.,device=lines.device)
    g=piece[:,None,:,None,:3]+d[:,None]*pose[:,None,None,None,:3]
    q=g+torch.arange(-64.,65.,2.,device=lines.device)[None,:,None,None,None]*pose[:,None,None,None,3:6]
    which=torch.as_tensor(src[ids],device=lines.device)
    t=ax.features(fields,q,z,which)
    x=torch.zeros((len(ids),3,*v.shape[1:]),device=lines.device)
    x[:,0]=(v.round()-128.)/48.
    if mode is not None:return ax.assemble(x,ax.expand(t),mode),z,y,t
    x[:,0]*=.80+.40*torch.rand(len(ids),1,1,1,device=lines.device)
    x[:,0]+=torch.randn(len(ids),1,1,1,device=lines.device)*.20
    kind=rng.choice(ax.VARIANTS,p=[.20,.25,.55])
    x=ax.assemble(x,ax.expand(t),kind)
    flips=[k+1 for k in range(3)if rng.random()<.5]
    if flips:
        x=x.flip([j+1 for j in flips])
        y=y.flip(flips)
        if 2 in flips:z=z.flip(-1)
        if 3 in flips:
            z[:,1]*=-1
            x=x[:,[0,2,1]]
    if rng.random()<.22:z[:,1]=0.
    return x.contiguous(memory_format=torch.channels_last_3d),z,y

def fit(a):
    # base.bank uses its own unmodified frame signature for the same 31 blocks.
    seed=231422
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    pack=base.bank(a)
    base.test_bank(pack,a)
    N=1 if a.probe else 31
    fields=arrange(a,N)
    with torch.no_grad():
        x,z,y,t=batch(pack,fields,rng,np.array([0,len(pack[2])-1]),mode='axis')
        require(torch.isfinite(x).all()and t[:,0].max().item()>.03 and t[:,1].abs().max().item()>.001,'No fiber signal')
        f=ax.project(torch.ones((1,6,65,19,145),device='cuda'),torch.zeros((1,2,19),device='cuda'))
        require(f[:,1].abs().max().item()<1.e-4,'Depth bias on constant features')
        print('signal',t.mean((0,2,3,4)).tolist(),t.abs().amax((0,2,3,4)).tolist(),flush=True)
    weights=BASE/'core14/wide-5200.npz'
    model=guidenet.load(weights,'cuda').train().requires_grad_(True)
    opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.015)
    w=torch.tensor([1.,1.,1.4],device='cuda')
    epochs=8 if a.probe else 6400
    dest=a.out/('probe'if a.probe else'train')
    info=dict(seed=seed,steps=epochs,blocks=check()['original31'][:N],source=sha(Path(__file__)),wide=sha(Path(base.__file__)),
          initial=sha(weights),code=sha(Path(ax.__file__)),sd2=lasagna14.WEIGHT,
          features={k:sha(a.out/'features'/(k+'.json'))for k in check()['original31'][:N]})
    lock(dest/'config.json',info)
    state=dest/'resume.pt';start=0
    if state.exists():
        data=torch.load(state,map_location='cpu',weights_only=True)
        model.load_state_dict(data['model'])
        opt.load_state_dict(data['optimizer'])
        rng.bit_generator.state=data['generator']
        torch.cuda.set_rng_state(data['cuda'])
        start=data['step']
        del data
    tic=time.perf_counter()
    stats=[]
    for j in range(start+1,epochs+1):
        for g in opt.param_groups:g['lr']=(.000016+.000235*(.5+.5*np.cos(np.pi*j/epochs)))*min(1,j/80.)
        opt.zero_grad(set_to_none=True)
        x,z,y=batch(pack,fields,rng,rng.integers(len(pack[-1]),size=2))
        with torch.autocast('cuda',dtype=torch.bfloat16):scores=model(x,z)
        logits=scores.float()
        loss=F.cross_entropy(logits,y,weight=w,ignore_index=-1,reduction='none')
        probs=logits.softmax(1);p=probs[:,2]*(y>=0)
        target=y==2
        dice=1.-(2*(p*target).sum()+1.)/((p+target).sum()+1.)
        use=target[...,8:-8]
        rival=(y[...,8:-8]==1)
        has=use.any(-1)
        # Approximate the actual soft depth decision. Penalize the probability
        # of a competing sheet only on rays with available target supervision.
        energy=2*probs[:,2,...,8:-8].clamp_min(1.e-6).sqrt()-2*probs[:,1,...,8:-8]
        e=torch.where(y[...,8:-8]>=0,energy*6.,-1.e4)
        distribution=e.log_softmax(-1)
        logmass=torch.logsumexp(torch.where(use,distribution,-1.e4),-1)
        wrong=(distribution.exp()*rival).sum(-1)
        cost=-(logmass*has).sum()/has.sum().clamp_min(1)
        false=(wrong*has).sum()/has.sum().clamp_min(1)
        objective=loss.mean()+.3*loss[...,48:97].mean()+.3*dice+.11*cost+.42*false
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        stats.append(torch.stack([objective.detach(),cost.detach(),false.detach()]))
        if j%200==0 or j==epochs:
            print(j,torch.stack(stats).mean(0).cpu().numpy().round(5),round(time.perf_counter()-tic,1),
                  'GB',round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)
            stats=[]
        if j%400==0 or j==epochs:
            tmp=dest/'next.pt'
            torch.save(dict(step=j,cuda=torch.cuda.get_rng_state(),generator=rng.bit_generator.state,model=model.state_dict(),optimizer=opt.state_dict()),tmp)
            tmp.replace(state)
            if j==epochs:
                path=dest/f'axis-{epochs}.npz'
                if not path.exists():np.savez(path,**{k:v.cpu().numpy()for k,v in model.state_dict().items()})
            if (a.out/'pause').exists():return
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('cache','fit','dev','test'))
    for name in ['scroll-trace','cubes','work','out','villa','sd2']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    require(__debug__,'Enable Python checks')
    device_setup()
    if a.phase=='cache':
        locate(a.scroll_trace)
        cache(a)
    elif a.phase=='fit':fit(a)
    else:
        import axiswide_dev
        axiswide_dev.study(a)
if __name__=='__main__':main()
