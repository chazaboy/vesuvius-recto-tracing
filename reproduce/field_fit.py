"""Rebuild and fit the normal displacement model from 20-voxel gaps."""
import time,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs import *
from normalfield import *
import field_sample as fs
from scipy import ndimage as nd
import tifxyz_infill
def read(f):return json.loads(f.read_bytes())
def infill(g,v,h):
    z=tifxyz_infill.repair(g,blocked=~(v|h))
    return z.xyz,z.inferred,None
def examples(r,ct,origin,covered,g,valid):
    j,i=np.array(valid.shape)//2
    rng=np.random.default_rng(94845+r['id'])
    samples=[]
    for case in range(100):
        u,w=rng.integers(-33,34,size=2)
        dy,dx=[(1,1),(1,2),(2,2),(1,3),(2,1),(3,1),(3,2),(2,3),(3,3),(4,2)][case%10]
        y,x=np.mgrid[-6:7,-6:7]
        selector=(j+u+10*y,i+w+10*x)
        if min(selector[0].min(),selector[1].min())<0 or selector[0].max()>=len(g)or selector[1].max()>=g.shape[1]:continue
        target=(abs(y)<=dy)&(abs(x)<=dx)
        mask=valid[selector]
        if not mask[nd.binary_dilation(target,np.ones((3,3)),iterations=1)].all():continue
        actual=g[selector]
        visible=mask&~target
        a0=np.where(visible[...,None],actual,-1.)
        b,k,notes=infill(a0,visible,target)
        if not k[target].all():continue
        tile=fs.grid(b,visible,target,20.)
        image,good=fs.extract(ct,origin,covered,tile)
        gy,gx=np.mgrid[-25:26,-25:26]*2
        ref=(j+u+gy,i+w+gx)
        val=valid[ref]&good
        d=g[ref]-tile['xyz']
        offset=np.sum(d*tile['n'],axis=-1)
        width=np.linalg.norm(d-tile['n']*offset[...,None],axis=-1)
        gt=np.where(val&(width<3.),offset,np.nan)
        mark=np.zeros_like(good);mark[tuple(tile['ij'].astype(int).T)]=True
        gt[mark]=offset[mark]
        assert np.max(abs(np.linalg.norm(d[mark],axis=-1)-np.linalg.norm(actual[target]-b[target],axis=-1)))<.001
        samples.append(dict(ct=image,target=gt.astype('f4'),tangent=width.astype('f4'),sparse=mark,valid=good,dist=tile['dist'].astype('f4'),case=case))
    return {k:np.stack([v[k]for v in samples])for k in samples[0]}
def arrays(use):
    info=read(src/'index.json')
    inp=[]
    for r in info['groups']:
        if r['fit']!=use:continue
        f=src/f"{r['id']:02}.npz"
        assert sha(f)==r['file']
        with np.load(f) as v:
            item={k:v[k]for k in v}
            item['group']=np.full(len(item['case']),r['id'],dtype=int)
            inp.append(item)
    return {k:np.concatenate([v[k]for v in inp])for k in inp[0]}
def train(steps=6000,seed=503):
    target=D/f'spatial-{seed}'
    target.mkdir()
    torch.set_num_threads(1);torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.deterministic=True
    rng=np.random.default_rng(seed)
    data=arrays(True)
    source={k:torch.as_tensor(data[k],device='cuda')for k in ('ct','target','valid','sparse','dist')}
    note(target/'spec.json',dict(steps=steps,seed=seed,groups=np.unique(data['group']).tolist(),cases=len(data['case'])))
    net=FieldNet().to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.03)
    metrics=[];tic=time.perf_counter()
    for i in range(1,steps+1):
        opt.param_groups[0]['lr']=(.00004+.0014*(.5+.5*math.cos(math.pi*i/steps)))*min(1.,i/170)
        idx=torch.randint(len(data['case']),(24,),device='cuda')
        y=source['ct'][idx].float()
        x=(y.permute(0,3,1,2)-128.)/48.
        m=source['valid'][idx]
        d=source['dist'][idx]
        t=source['target'][idx]
        sp=source['sparse'][idx]
        perm=(int(rng.integers(4)),rng.random()<.5)
        def turn(q):return (q.flip(-1)if perm[1]else q).rot90(perm[0],(-1,-2))
        x,m,d,t,sp=map(turn,(x,m,d,t,sp))
        if rng.random()<.4:x=x.flip(1);t=-t
        x*=.80+.40*torch.rand(len(idx),1,1,1,device='cuda')
        x+=torch.randn(len(idx),1,1,1,device='cuda')*.20
        x+=torch.randn_like(x)*.035
        observed=m&torch.isfinite(t)
        value=torch.nan_to_num(t).clamp(-10,10)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):z,s=net(x,m,d)
        # Balance dense supervision and the true per-hole verification sites.
        loss=F.smooth_l1_loss(z,value,beta=.75,reduction='none')
        magnitude=abs(z-value)
        reliability=(magnitude.detach()/s+s.log())
        weight=observed.float()*(.10+.9*(d/12).clamp_max(1)+7*sp.float())
        point=((loss+.15*reliability)*weight).sum()/weight.sum()
        worst=(magnitude*sp).flatten(1).amax(1).mean()
        objective=point+.035*worst
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        metrics.append(torch.stack([objective.detach(),worst.detach()]))
        if i%100==0:
            v=torch.stack(metrics).mean(0).cpu().numpy()
            assert np.isfinite(v).all()
            wall=time.perf_counter()-tic
            print(i,v.round(3),round(wall,2),flush=True)
            with (target/'history.txt').open('a')as f:print(i,*v,wall,file=f)
            metrics=[]
        if i in (500,1500,3000,steps):
            np.savez(target/f'field-{i}.npz',**{k:z.cpu().numpy()for k,z in net.state_dict().items()})

if __name__=='__main__':
    import argparse
    from field_inputs import prepare
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--probe',action='store_true',help='One region and one update, not a published fit')
    p.add_argument('--fetch',action='store_true',help='Download missing public inputs, only after agreeing to their data terms')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();D=a.work;src=D/'fields'
    prepare(a,src,examples)
    if not a.prepare_only:train(1 if a.probe else 6000,503)
