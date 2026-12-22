"""Fit a single 7.91-micron fiber cube. Provide original unmodified TIFF and NML files."""
from pathlib import Path
import sys,os,time,xml.etree.ElementTree as ET,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs import *
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import tifffile
from tracefiber import *
areas=['00994_00494_01994']
inputs={'nml/fibers_s3_00994z_00494y_01994x_512_v00.nml': '4838da7958801258ed502319566aff3b2656c6efef62615146b55bcbb90c0eec', 'imagesTr/s3_00994_00494_01994_512_0000.tif': '3a262281a2e58a4acd226100ed8ef20bbd9c353cf5708b2a0d61f8b4099532c7'}
def image(i):
    z=areas[i]
    a=tifffile.memmap(folder/'imagesTr'/('s3_'+z+'_512_0000.tif'),mode='r')
    assert a.shape==(512,512,512)and a.dtype==np.uint8
    return a
def trees(i):
    z,y,x=map(int,areas[i].split('_'))
    p=folder/'nml'/f'fibers_s3_{z:05}z_{y:05}y_{x:05}x_512_v00.nml'
    buf=p.read_bytes()
    assert b'<!ENTITY' not in buf and b'<!DOCTYPE' not in buf
    root=ET.fromstring(buf)
    scale=root.find('parameters/scale')
    assert all(float(scale.attrib[k])==7.91 for k in 'xyz')
    assert [float(root.find('parameters/offset').attrib[k]) for k in 'xyz']==[0]*3
    for item in root.findall('thing'):
        nodes={int(n.attrib['id']):[float(n.attrib[k]) for k in 'xyz'] for n in item.findall('nodes/node')}
        links={j:[] for j in nodes}
        for edge in item.findall('edges/edge'):
            u,v=map(int,[edge.attrib['source'],edge.attrib['target']])
            links[u].append(v);links[v].append(u)
        if any(len(q)>2 for q in links.values()):continue
        if len([j for j in links if len(links[j])==1])!=2:continue
        t=min(j for j in links if len(links[j])==1)
        parts=[t]
        while True:
            cand=[q for q in links[parts[-1]] if q not in parts[-2:]]
            if not cand:break
            parts.append(cand[0])
        if len(parts)!=len(nodes):continue
        a=np.array([nodes[j] for j in parts])-[x,y,z]
        yield int(item.attrib['id']),a
def ray(q):
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    points=np.arange(0,dist[-1],1.)
    return np.stack([np.interp(points,dist,a)for a in q.T],axis=-1)
def bank(i):
    chunks=[]
    for j,x in trees(i):
        path=ray(x).astype('f4')
        if len(path)<48:continue
        for q in (path,path[::-1]):
            ix=np.arange(15,len(q)-24,3)
            ix=ix[np.all((q[ix]>20)&(q[ix]<492),1)]
            if len(ix):
                r=q[ix[:,None]+np.arange(-11,23)]
                r=r[np.linalg.norm(r[:,21]-r[:,1],axis=1)>16]
                if len(r):chunks.append(r)
    return torch.as_tensor(np.concatenate(chunks),device='cuda')
def train(count):
    dst=D/'more'
    dst.mkdir(parents=True)
    torch.manual_seed(135001)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    a=image_tensor(image(0),'cuda')
    y=bank(0)
    grid=lattice(a.device)
    uv=grid[0,:,:,:2]
    target=torch.arange(0,20,5,device=a.device)
    model=Follower(c=48).to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    proof=dict(training_cube=0,n=len(y),steps=count,seed=135001)
    require(len(y)==116270,'Unexpected training examples')
    (dst/'lock.json').write_text(json.dumps(proof,indent=1))
    print('training examples',len(y),flush=True)
    B=128;losses=[]
    t=time.perf_counter()
    for step in range(1,count+1):
        opt.param_groups[0]['lr']=.00008+.0017*(.5+.5*np.cos(np.pi*step/count))*min(1.,step/80)
        r=y[torch.randint(len(y),(B,),device='cuda')]
        deviation=.08+torch.rand(B,1,1,device='cuda')**2*1.45
        drift=torch.randn(B,1,3,device='cuda')*.55
        hist=r[:,[1,6,11]]+drift+torch.randn(B,3,3,device='cuda')*deviation
        center=hist[:,-1]
        t0=unit(hist[:,-1]-hist[:,0])
        basis=axes(t0,torch.rand(B,device='cuda')*(2*np.pi))
        local=(r-center[:,None,:])@basis.transpose(1,2)
        dz=target[None,None]-local[:,:,2:3]
        coeff=(-.65*dz.square()).softmax(1)
        truth=coeff.transpose(1,2)@local[:,:,:2]
        valid=(truth.abs().amax(-1)<7.5)&(local[:,-1,2,None]>target+.5)
        valid=valid.float()*torch.tensor([.4,1.,.7,.4],device='cuda')
        heat=(-.65*(uv-truth[:,:,None,None,:]).square().sum(-1)).flatten(2).softmax(-1)
        inputs=sample(a,center,basis,grid,hist)
        inputs[:,:13]*=.7+.6*torch.rand(B,1,1,1,device='cuda')
        inputs[:,:13]+=torch.randn_like(inputs[:,:13])*.05
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(inputs.contiguous(memory_format=torch.channels_last)).float().flatten(2)
        loss=-(valid*(heat*pred.log_softmax(-1)).sum(-1)).sum()/valid.sum().clamp_min(1.)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
        if step%200==0 or step==count:
            cost=float(torch.stack(losses).mean());losses=[]
            assert np.isfinite(cost)
            print(step,round(cost,4),round(time.perf_counter()-t,1),flush=True)
            with (dst/'log.jsonl').open('a')as f:print(json.dumps(dict(step=step,loss=cost,time=time.perf_counter()-t)),file=f)
            if step%3600==0 or step==count:
                np.savez(dst/f'fiber-{step}.npz',**{k:v.cpu().numpy()for k,v in model.state_dict().items()})

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--probe',action='store_true')
    args=cli.parse_args()
    D=args.work;folder=args.source
    for k,h in inputs.items():require(sha(folder/k)==h,k)
    train(1 if args.probe else 14400)
