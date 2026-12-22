import torch,time
from torch.nn import functional as F
from inputs import *
import volume as vol
def run(D,folder,groups,steps):
    dst=D/'native-model'
    dst.mkdir()
    torch.manual_seed(140613)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    rng=np.random.default_rng(140613)
    bank=[]
    note(dst/'params.json',dict(steps=steps,groups=groups))
    for r in groups:
        ct=cube(folder,r,'volume');m=cube(folder,r,'mask')
        f=np.load(D/'fcache'/f'{r}.npy')
        # Relabel large ids without changing connectivity.
        _,id0=np.unique(m,return_inverse=True)
        assert id0.max()<255
        sample=np.concatenate((vol.make(ct,f),id0.reshape(m.shape).astype('u1')[None]))
        bank.append(torch.as_tensor(sample,device='cuda'))
        del ct,m,f,id0,sample
    net=vol.Sheet().to('cuda',memory_format=torch.channels_last_3d)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    print('ready',len(bank),flush=True)
    losses=[];t=time.perf_counter()
    for it in range(1,steps+1):
        for g in opt.param_groups:g['lr']=.00008+.0018*(.5+.5*np.cos(np.pi*it/steps))*min(1.,it/60)
        chunks=[]
        for j in range(4):
            a=bank[rng.integers(len(bank))]
            d,h,w=rng.integers(193,size=3)
            patch=a[:,d:d+64,h:h+64,w:w+64]
            if rng.random()>.5:patch=patch.transpose(2,3)
            axes=[1+i for i in range(3)if rng.random()<.5]
            if axes:patch=patch.flip(axes)
            chunks.append(patch)
        batch=torch.stack(chunks).float()
        a=vol.clean(batch[:,:3])
        a[:,0]*=torch.rand(4,1,1,1,device='cuda')*.4+.8
        a[:,0]+=torch.randn(4,1,1,1,device='cuda')*.18
        if rng.random()<.18:a[:,1:]=0
        m=batch[:,3:4]
        occ=(m>0).float()
        # Box erosion for core, separable maximum/minimum for contact labels.
        core=-F.max_pool3d(-occ,3,stride=1,padding=1)
        def dilation(v):
            for k,radius in enumerate((4,4,4)):
                strides=[1,1,1];p=[0,0,0]
                strides[k]=radius*2+1;p[k]=radius
                v=F.max_pool3d(v,strides,stride=1,padding=p)
            return v
        lo=-dilation(torch.where(m>0,-m,-300))
        hi=dilation(m)
        y=torch.cat([occ,core,(hi>lo).float()],1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):o=net(a)
        loss=F.binary_cross_entropy_with_logits(o.float(),y,reduction='none').mean((0,2,3,4))
        (loss[0]+.5*loss[1]+.35*loss[2]).backward()
        opt.step()
        losses.append(loss.detach())
        if it%100==0:
            b=torch.stack(losses).mean(0).cpu().numpy()
            assert np.isfinite(b).all()
            losses=[];elapsed=time.perf_counter()-t
            print(it,b.round(4),round(elapsed,1),flush=True)
            with (dst/'log.jsonl').open('a')as stream:print(json.dumps(dict(step=it,loss=b.tolist(),elapsed=elapsed)),file=stream)
        if it%500==0 or it==steps:
            np.savez(dst/f'sheet-{it}.npz',**{k:v.cpu().numpy()for k,v in net.state_dict().items()})
