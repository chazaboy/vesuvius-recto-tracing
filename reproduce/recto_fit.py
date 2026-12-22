"""Train two small recto-depth estimators on the disjoint 57-site set."""
from pathlib import Path
import os,sys,time,argparse,hashlib
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import recto_data as room
import recto14 as net,axiswide14,lasagna14
from recto_data import np,read,save,sha,check
from recto14 import torch,F
SEED=260161
STEPS=(800,2400,5200,9600)

def initialize(device='cuda'):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.manual_seed(SEED)
    if device=='cuda':check(torch.cuda.is_available(),'CUDA required for training')
def field_record(a,r,ct=None,provider=None):
    p=a.out/'fields'/(r['key']+'.npy');f=p.with_suffix('.json')
    info=dict(ct=r['blocks'],code=sha(Path(axiswide14.__file__)),sd2=lasagna14.WEIGHT)
    if not f.exists():
        check(provider is not None and ct is not None,'Build --fields first')
        p.parent.mkdir(exist_ok=True,parents=True)
        value=axiswide14.field(ct,provider).cpu().numpy()
        tmp=p.with_suffix('.partial')
        with tmp.open('xb')as w:np.save(w,value)
        tmp.rename(p)
        save(f,dict(metadata=info,sha=sha(p)))
    check(read(f)==dict(metadata=info,sha=sha(p)),'Independent SD2 field changed')
    return np.load(p,allow_pickle=False)
def cache(a,local=None):
    initialize()
    provider=lasagna14.initialize(a.villa,a.sd2,'cuda')
    items=room.manifest()
    for i,r in enumerate(items):
        if (a.out/'pause').exists():return
        started=time.perf_counter()
        ct,_,_=room.load(a.root,r,False,local)
        value=field_record(a,r,ct,provider)
        check(value.shape==(6,128,128,128)and value.dtype==np.uint8,'Field dimensions')
        if i%4==0 or i+1==len(items):print(i+1,r['key'],round(time.perf_counter()-started,2),flush=True)
        if a.probe:return
def prepare(a,local=None,probe=False):
    items=[r for r in room.manifest()if r['group']=='fit']
    if probe:items=items[:2]
    vol=torch.empty((len(items),256,256,256),dtype=torch.uint8,device='cuda')
    fields=torch.empty((len(items),6,128,128,128),dtype=torch.uint8,device='cuda')if a.kind=='joint'else None
    indices=[];columns={};base=0
    for i,r in enumerate(items):
        ct,_,_=room.load(a.root,r,False,local)
        vol[i].copy_(torch.from_numpy(ct))
        if fields is not None:fields[i].copy_(torch.from_numpy(field_record(a,r)))
        data=room.consume(a.out,r)
        n=len(data['width'])
        indices.append((base,n));base+=n
        for key in ['width','height','step','mark','normal','guide']:
            columns.setdefault(key,[]).append(data[key])
        if i%12==0:print('prepared',i+1,base,flush=True)
    tables={k:torch.as_tensor(np.concatenate(v),device='cuda',dtype=torch.float32)for k,v in columns.items()}
    return vol,fields,np.asarray(indices),tables

def batch(pool,rng,size,kind,width=17):
    volumes,fibers,cases,t=pool
    charts=rng.integers(len(cases),size=size)
    ids=cases[charts,0]+np.floor(rng.random(size)*cases[charts,1]).astype(int)
    take=torch.as_tensor(ids,device='cuda')
    start=torch.as_tensor(rng.random(size),device='cuda')*(t['width'][take]-width+1)
    k=start.long()[:,None]+torch.arange(width,device='cuda')
    i=take[:,None]
    marks=t['mark'][i,k]
    guide=t['guide'][i,k]
    n=t['normal'][take]
    step=t['step'][take]
    b=guide[:,None]+torch.arange(-32.,33.,device='cuda')[None,:,None,None]*2*step[:,None,None,:]
    y=t['height'].transpose(1,2)[i,k].transpose(1,2)
    if rng.random()<.5:b=b.flip(1);y=y.flip(1)
    if rng.random()<.5:b=b.flip(2);y=y.flip(2);marks=marks.flip(1)
    if rng.random()<.5:n=-n;y=-y
    rows=torch.as_tensor(charts,device='cuda')
    trial=rng.choice(net.MODES,p=[.20,.25,.55])
    if kind=='ct':trial='ct'
    field=fibers.index_select(0,rows)if trial!='ct'else None
    x,ok=net.features(volumes.index_select(0,rows),b,n,marks,mode=trial,field=field,augment=True)
    return x,ok,y
def objective(logits,ok,y):
    d=net.depth_grid(y.device)
    measured=y.isfinite()&ok.any(-1)
    target=y.nan_to_num()
    distance=d-target[...,None]
    soft=(-.5*(distance/1.45).square()).masked_fill(~ok,-1.e4).softmax(-1)
    logp=logits.masked_fill(~ok,-1.e4).log_softmax(-1)
    use=measured.float()
    count=use.sum().clamp_min(1.)
    nll=(-(logp*soft).sum(-1)*use).sum()/count
    p=logp.exp()
    residual=(p*distance).sum(-1)
    err=((torch.sqrt(1.+residual.square())-1.)*use).sum()/count
    shape=0.
    for axis in (1,2):
        mask=torch.diff(use,dim=axis)==0
        mask&=use.narrow(axis,0,use.shape[axis]-1).bool()
        change=torch.diff(residual,dim=axis)
        shape=shape+((torch.sqrt(1.+change.square())-1.)*mask).sum()/mask.sum().clamp_min(1)
    distant=(torch.minimum(distance.abs(),torch.full_like(distance,20.))*p).sum(-1)
    far=(distant*use).sum()/count
    loss=nll+.0625*err+.08*shape+.045*far
    return loss,torch.stack([nll.detach(),err.detach(),shape.detach(),far.detach()])

def fingerprint(data):
    return [hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()for x in data]
def fit(a,local=None):
    initialize()
    rng=np.random.default_rng(SEED)
    root=a.out/(a.kind+('-probe'if a.probe else''))
    model=net.Recto().to('cuda',memory_format=torch.channels_last_3d)
    cfg=dict(kind=a.kind,tensors=sha(Path(net.__file__)),label=sha(a.out/'frames/sealed.json'),fit=sha(Path(__file__)),
            parameters=sum(p.numel()for p in model.parameters()),seed=SEED,steps=list(STEPS),batch=a.batch,
            aux=lasagna14.WEIGHT if a.kind=='joint'else None,torch=str(torch.__version__))
    save(root/'config.json',cfg)
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.015)
    data=prepare(a,local,a.probe)
    start=0;state=root/'resume.pt'
    if state.exists():
        s=torch.load(state,map_location='cpu',weights_only=True)
        model.load_state_dict(s['state']);opt.load_state_dict(s['opt']);start=s['step']
        rng.bit_generator.state=s['numpy'];torch.cuda.set_rng_state(s['cuda'])
        del s
    history=[];pairs=[]
    tic=time.perf_counter()
    epochs=16 if a.probe else STEPS[-1]
    for j in range(start+1,epochs+1):
        lr=(.000025+.00058*(.5+.5*np.cos(np.pi*j/STEPS[-1])))*min(1.,j/120)
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True)
        x,ok,y=batch(data,rng,a.batch,a.kind)
        if j<=12:
            pairs.append(fingerprint([x[:,:10],ok,y]))
            if j==12:
                save(root/'samples.json',pairs)
                if a.kind=='joint':
                    other=a.out/('ct-probe'if a.probe else'ct')/'samples.json'
                    check(read(other)==pairs,'Changed CT or labels across training arms')
        with torch.autocast('cuda',dtype=torch.bfloat16):out=model(x)
        loss,diag=objective(out.float(),ok,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append(diag)
        if j==1 or j%200==0 or j==epochs:
            print(j,torch.stack(history).mean(0).cpu().numpy().round(4),round(time.perf_counter()-tic,2),
                  'GB',round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)
            history=[]
        if j%400==0 or j==epochs:
            if j in STEPS or a.probe:
                path=root/f'recto-{j}.npz'
                if not path.exists():
                    with path.open('xb')as f:np.savez(f,**{k:v.detach().cpu().numpy()for k,v in model.state_dict().items()})
                with np.load(path,allow_pickle=False)as z:check(all(np.array_equal(z[k],v.detach().cpu().numpy())for k,v in model.state_dict().items()),'Checkpoint changed')
            tmp=root/'next.pt'
            torch.save(dict(step=j,numpy=rng.bit_generator.state,cuda=torch.cuda.get_rng_state(),state=model.state_dict(),opt=opt.state_dict()),tmp)
            tmp.replace(state)
            if (a.out/'pause').exists():return
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['fields','fit','dev'])
    p.add_argument('--kind',choices=['ct','joint'],default='ct')
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--probe',action='store_true')
    for k in ('root','out','villa','sd2'):p.add_argument('--'+k,type=Path,required=k in ('root','out'))
    a=p.parse_args()
    if a.phase=='fields':cache(a)
    elif a.phase=='fit':fit(a)
    else:
        import recto_dev
        recto_dev.study(a)
if __name__=='__main__':main()
