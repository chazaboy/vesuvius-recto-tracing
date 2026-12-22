"""Generate the development-only ink ablations on the older, already scored 90 tiles.
Do not use these arrays as evidence of blind performance.
"""
from pathlib import Path
import sys,time,argparse,hashlib
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
from panel_order import ensure,ref,read,sha,save,panels,np
import rc14,torch,ink14,flat14,orient14,transfer14,calibrate14

TOOLS=('v3','argus','bhand','v4','v3L','v3R','argusL','argusR','final','transfer','measured','global')
def init(a):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    members=ink14.engines(ink14.checkpoints(a.weights,ink14.NAMES),a.device,False)
    return members,transfer14.ensemble(a.transfer,a.device),transfer14.ensemble(a.finals,a.device,True)

def ingest(folder,r):
    with np.load(folder/(r['uid']+'.npz'),allow_pickle=False)as z:
        x,v=z['ct'],z['valid']
    ensure(hashlib.sha256(x.tobytes()).hexdigest()==r['digest']and np.array_equal(x[2:19].any(0),v)
            and int(v.sum())==r['measured'],'Reader stack, support or depth changed')
    return x,v

@torch.inference_mode()
def view(x,v,nets,more=True):
    reader,third,final=nets
    out=[];counts=[];timing=[]
    if v.any():
        for key in TOOLS:
            tick=time.perf_counter()
            if key in ('final','transfer','measured','global'):
                if not more and key in ('measured','global'):continue
                data=final if key=='final'else third
                kind=key if key in ('measured','global')else'flat'
                score,ex=flat14.predict(data,x,v,order=(0,1),mirror=True,policy=kind)
            else:
                u={'L':-2,'R':2}.get(key[-1],0)
                score=calibrate14.variable(x,v,reader[key[:-1]if u else key],u)
                ex=2
            out.append(score[:,v])
            counts.append(ex)
            timing.append(time.perf_counter()-tick)
    return (np.stack(out)if out else np.empty((len(TOOLS)-(0 if more else 2),2,0),'f4')),counts,timing
def run(a):
    charts,_=panels()
    nets=init(a)
    cfg=dict(recipes=list(TOOLS),device=a.device,manifest=sha(D/'panel_inputs.json'),code=sha(Path(__file__)),
       implementation={m.__name__:sha(Path(m.__file__))for m in [ink14,transfer14,flat14,calibrate14,orient14]})
    a.out.mkdir(exist_ok=True,parents=True)
    p=a.out/'config.json'
    if not p.exists():save(p,cfg)
    ensure(cfg==read(p),'Configuration changed')
    allrows={}
    for k,entry in charts['groups'].items():
        if (a.out/'pause').exists():return
        stats=[]
        for r in entry['rows']:
            x,v=ingest(a.inputs/k,r)
            uid=r['uid'];result=a.out/(uid+'.npy');receipt=a.out/(uid+'.json')
            if not receipt.exists():
                y,counts,timing=view(x,v,nets)
                with result.open('xb')as f:np.save(f,y)
                ensure(np.array_equal(y,np.load(result,allow_pickle=False)),'Output readback failure')
                save(receipt,dict(id=uid,sha=sha(result),examples=counts,s=timing))
            rec=read(receipt)
            ensure(rec['id']==uid and rec['sha']==sha(result),'Changed source file')
            allrows[uid]=sha(receipt)
            if rec['s']:stats.append(rec['s'])
        print(k,len(stats),round(float(np.sum(stats)),2),flush=True)
    data=dict(config=sha(p),rows=allrows)
    if not(a.out/'done.json').exists():save(a.out/'done.json',data)
    ensure(read(a.out/'done.json')==data,'Updated development panel')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','out','transfer','weights','finals'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    run(parser.parse_args())
