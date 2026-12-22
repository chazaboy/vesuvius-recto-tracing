from pathlib import Path
import os,sys,time,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
import guidenet as net
from torch.nn import functional as F

def bank():
    paths=[]
    for r in sets:
        source=D/'charts'/r
        sub=sorted(source.glob('*.npz'))
        assert json.loads((source/'finish.json').read_bytes())['charts']==len(sub),r
        paths+=sub
    N=len(paths)
    print('charts',N,flush=True)
    # No additional copies after transfer. Padded cells never enter training.
    u=torch.empty(N,79,3,49,65,dtype=torch.uint8,device='cuda')
    z=torch.empty(N,40,2,device='cuda')
    v=torch.empty(N,40,25,65,device='cuda',dtype=torch.int8)
    widths=[]
    for j,path in enumerate(paths):
        with np.load(path,allow_pickle=False)as w:x,g,y=w['x'],w['z'],w['y']
        c=y.shape[1]
        assert 25<=c<=40 and g.shape[1]==c
        widths.append(c)
        u[j,:2*c-1]=torch.from_numpy(x.transpose(2,0,1,3).copy())
        v[j,:c]=torch.from_numpy(y.transpose(1,0,2).copy())
        z[j,:c]=torch.from_numpy(g.T.copy())
    return u,z,v,np.array(widths)

def batch(bank,idx,rng,length=23):
    u,z,y,w=bank
    left=np.floor(rng.random(len(idx))*(w[idx]-length+1)).astype(int)
    index=torch.tensor(idx,device='cuda')[:,None]
    start=torch.tensor(left,device='cuda')[:,None]
    i=start+torch.arange(length,device='cuda')
    j=2*start+torch.arange(2*length-1,device='cuda')
    a=u[index,j].permute(0,2,3,1,4).float()
    g=z[index,i].transpose(1,2).contiguous()
    b=y[index,i].transpose(1,2).long()
    axes=[k+2 for k in range(3)if rng.random()<.5]
    if axes:
        a=a.flip(axes);b=b.flip([t-1 for t in axes])
        if 3 in axes:g=g.flip(-1)
        if 4 in axes:g[:,1]*=-1
    a=net.prepare(a)
    a[:,0]*=torch.rand(len(idx),1,1,1,device='cuda')*.32+.84
    a[:,0]+=torch.randn(len(idx),1,1,1,device='cuda')*.17
    if rng.random()<.47:a[:,1:]=0
    if rng.random()<.38:g[:,1,:]=0
    return a,g,b
def train(count):
    dst=D/'native-guide'
    dst.mkdir()
    torch.manual_seed(147015)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    rng=np.random.default_rng(147015)
    ba=bank()
    model=net.Guide().to('cuda',memory_format=torch.channels_last_3d)
    optim=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.02)
    (dst/'spec.json').write_text(json.dumps(dict(steps=count,groups=sets,n=len(ba[-1]))),encoding='utf8')
    print('dataset ready',round(torch.cuda.memory_allocated()/1e9,2),flush=True)
    lossweight=torch.tensor([1.,1.,1.35],device='cuda')
    t=time.perf_counter();hist=[]
    for k in range(1,count+1):
        for group in optim.param_groups:group['lr']=(.00008+.0018*(.5+.5*np.cos(np.pi*k/count)))*min(1.,k/150)
        a,g,b=batch(ba,rng.integers(len(ba[-1]),size=6),rng)
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):o=model(a,g)
        loss=F.cross_entropy(o.float(),b,ignore_index=-1,weight=lossweight,reduction='none')
        # Include all depths. Class balance and a soft Dice term on the requested sheet.
        prob=o.float().softmax(1)[:,2]*(b>=0)
        gold=b==2
        dice=(1-(2*(prob*gold).sum((1,2,3))+1)/((prob+gold).sum((1,2,3))+1)).mean()
        near=loss[:,:,:,15:50].mean()
        # Extra cost on ambiguous near-ridge voxels, independent of any v5 score.
        with torch.no_grad():
            crowd=(F.max_pool3d(gold.float().unsqueeze(1),(1,1,15),1,(0,0,7))[:,0]>0)&(b==1)
        neigh=(loss*crowd).sum()/(crowd.sum()+1000.)
        err=loss.mean()+.4*near+.30*dice+.045*neigh
        err.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        hist.append(torch.stack([loss.detach().mean(),dice.detach()]))
        if k%100==0:
            a=torch.stack(hist).mean(0).cpu().numpy()
            assert np.isfinite(a).all()
            elapsed=time.perf_counter()-t
            print(k,a.round(4),round(elapsed,2),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
            with (dst/'steps.jsonl').open('a')as f:print(json.dumps(dict(step=k,loss=a.tolist(),elapsed=elapsed)),file=f)
            hist=[]
        if k%4000==0 or k==count:
            np.savez(dst/f'guide-{k}.npz',**{name:u.cpu().numpy()for name,u in model.state_dict().items()})
