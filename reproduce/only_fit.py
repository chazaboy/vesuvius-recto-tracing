"""Matched 31-cube CT-only control. Does not use any external model or training hints."""
from pathlib import Path
import sys,os,time,json,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import wide_fit as base
from wide_fit import check,locate,require,sha,cube,BASE,META,np,torch,F,guidenet
from wide_replay import lock,read

def device_setup():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True

def batch(pack,rng,ids,first=False,L=19):
    im,labels,src,lines,poses,widths=pack
    offset=np.floor(rng.random(len(ids))*(widths[ids]-L+1)).astype(int)
    ind=torch.as_tensor(ids,device=lines.device)
    j=torch.as_tensor(offset,device=lines.device)[:,None]+torch.arange(L,device=lines.device)
    piece=lines[ind[:,None],j]
    pose=poses[ind]
    local=im,labels,src[ids],piece,pose,np.full(len(ids),L)
    v,z,y=base.batch(local,rng,np.arange(len(ids)),length=L,origin=True)
    x=torch.zeros((len(ids),3,*v.shape[1:]),device=lines.device)
    x[:,0]=(v.round()-128.)/48.
    if first:return x,z,y
    x[:,0]*=.80+.40*torch.rand(len(ids),1,1,1,device=lines.device)
    x[:,0]+=torch.randn(len(ids),1,1,1,device=lines.device)*.20
    rng.choice(['ct','presence','axis'],p=[.20,.25,.55])  # matched random stream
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
    with torch.no_grad():
        x,z,y=batch(pack,rng,np.array([0,len(pack[2])-1]),True)
        require(torch.isfinite(x).all() and not x[:,1:].any(),'Unexpected supplemental inputs')
    weights=BASE/'core14/wide-5200.npz'
    model=guidenet.load(weights,'cuda').train().requires_grad_(True)
    opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.015)
    w=torch.tensor([1.,1.,1.4],device='cuda')
    epochs=8 if a.probe else 6400
    dest=a.out/('probe'if a.probe else'train')
    info=dict(seed=seed,steps=epochs,blocks=check()['original31'][:N],source=sha(Path(__file__)),wide=sha(Path(base.__file__)),
          initial=sha(weights),fields=False)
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
        ids=rng.integers(len(pack[-1]),size=2)
        x,z,y=batch(pack,rng,ids)
        if j==1:
            import hashlib
            item=dict(ids=ids.tolist(),first=[hashlib.sha256(a.contiguous().cpu().numpy().tobytes()).hexdigest()for a in (x[:,0],z,y)])
            print('first',item,flush=True)
            lock(dest/'first.json',item)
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
                path=dest/f'direct-{epochs}.npz'
                if not path.exists():np.savez(path,**{k:v.cpu().numpy()for k,v in model.state_dict().items()})
            if (a.out/'pause').exists():return
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('scroll-trace','cubes','work','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--fetch',action='store_true')
    a=p.parse_args()
    device_setup()
    fit(a)
