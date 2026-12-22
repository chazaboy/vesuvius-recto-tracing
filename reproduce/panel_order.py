"""Measure an order selector and scan-transfer ensemble on fixed heterogeneous charts."""
from pathlib import Path
import sys,time,json,argparse,collections,os,uuid,hashlib
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import order_replay as ref
from order_replay import read,sha,ensure,np
now=time.perf_counter
ARMS=('four','pilot','transfer','transferpilot','final')
def save(f,r):
    with f.open('x',encoding='utf8')as out:json.dump(r,out,allow_nan=False,indent=1)
def panels():
    m=read(D/'panel_inputs.json');g=collections.defaultdict(list)
    for name,entry in m['groups'].items():g[entry['group']].append(name)
    ensure(len(g)==7 and len(m['groups'])==17 and sum(len(v['rows'])for v in m['groups'].values())==90,'Unexpected chart count')
    return m,dict(g)
def pack(a):
    m,_=panels()
    root=a.out/'inputs'
    root.mkdir(parents=True,exist_ok=True)
    for k,v in m['groups'].items():
        f=root/k
        if f.exists():ref.materialize(m,k,a,None)
        else:
            tmp=root/('.partial-'+uuid.uuid4().hex)
            tmp.mkdir()
            ref.materialize(m,k,a,tmp)
            tmp.rename(f)
        for r in v['rows']:
            with np.load(f/(r['uid']+'.npz'),allow_pickle=False)as z:
                x,b=z['ct'],z['valid']
                ensure(hashlib.sha256(x.tobytes()).hexdigest()==r['digest'] and np.array_equal(x[2:19].any(0),b),'Prepared CT changed')
def evaluate_one(method,nets,items,path,folder,clock):
    import orient14 as ori,transfer14 as tr,ink14 as ix
    reader,third,final=nets
    def load(key):
        with np.load(path/(key+'.npz'),allow_pickle=False)as z:ct,v=z['ct'],z['valid']
        ensure(ct.shape==(21,384,384)and hashlib.sha256(ct.tobytes()).hexdigest()==items[key]['digest']
               and np.array_equal(v,ct[2:19].any(0)),'Measurement mismatch')
        return ct,v
    def mask(key):
        with np.load(path/(key+'.npz'),allow_pickle=False)as z:return z['valid']
    def store(key,s,v,m,av):
        ensure(s.shape==(2,384,384)and s.dtype==np.float32 and np.isfinite(s).all(),'Invalid score')
        # On pilot tiles V3 and Argus see both orders. A retained score
        # requires all members. Two pilot votes must never create a score.
        ensure(not s[~av].any()and not s[:,~v].any()and np.array_equal(m.all(0),av),'Unobserved score')
        extra=m.any(0)&~av
        if extra.any():
            ensure(method=='pilot' and extra.sum()==1 and av.sum()==1 and
                   np.array_equal(m[:,extra].ravel(),[k in ori.PILOT for k in ix.NAMES]),'Unexpected partial order')
        p=folder/(key+'.npy')
        with p.open('xb')as f:np.save(f,s)
        ensure(np.array_equal(s,np.load(p,allow_pickle=False)),'Readback failure')
        return {'sha':sha(p),'used':int(m.sum())}
    keys=list(items)
    if method=='pilot':return ori.chart(keys,load,mask,reader,store,start=clock)
    if method in ('transfer','transferpilot','final'):
        return tr.chart(keys,load,mask,third if method!='final'else final,store,
                        reader if method=='transferpilot'else None,mirror=method!='final',start=clock)
    ensure(method=='four','Unknown arm')
    views=[]
    for key in keys:
        ct,v=load(key)
        s,m=ix.inference(ct,v,reader,ix.NAMES,'both')
        receipt=store(key,s,v,m,m.any(0))
        views.append(dict(id=key,completed=now()-clock,available=m.any(0).tolist(),receipt=receipt))
    return dict(plan=list(ix.NAMES),orders=[0,1],inputs=len(items),measured=sum(bool(t['measured'])for t in items.values()),
                forward_examples=sum(v['receipt']['used']for v in views),views=views,seconds=now()-clock)
def verify(folder,items):
    log=read(folder/'receipt.json')
    views=[v for a in log['charts'].values()for v in a['views']]
    ensure(len(views)==len(items) and {v['id']for v in views}==items,'Unexpected coverage')
    for v in views:
        ensure(0<=v['completed']<=log['seconds'],'Invalid elapsed time')
        ensure(sha(folder/(v['id']+'.npy'))==v['receipt']['sha'],'Prediction changed')
    return log
def identity(device):
    return dict(sources={p.name:sha(p)for p in [D/'panel_inputs.json',D/'panel_order.py',D/'order_replay.py',
              D/'panel_grade.py',D.parent/'core14/transfer14.py',D.parent/'core14/orient14.py',
              D.parent/'core14/ink14.py',D.parent/'core14/faster.py']},arms=list(ARMS),device=device)
def bench(a):
    import rc14
    import torch,orient14 as ori,transfer14 as tr,ink14 as ix
    from io14 import commit,outdir
    ensure(all((a.weights,a.transfer,a.finals)),'Supply --weights --transfer --finals for inference')
    m,groups=panels()
    root=a.out/'scores'
    root.mkdir(parents=True,exist_ok=True)
    lock=root/'lock.json'
    cfg=identity(a.device)
    if not lock.exists():save(lock,cfg)
    ensure(read(lock)==cfg,'Configuration changed')
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    t=now()
    reader=ix.engines(ix.checkpoints(a.weights,ix.NAMES),a.device,False)
    third=tr.ensemble(a.transfer,a.device)
    final=tr.ensemble(a.finals,a.device,True)
    nets=reader,third,final
    x=np.random.default_rng(161).integers(0,240,(21,384,384),dtype='u1')
    v=x[12]>13
    b=ix.measured(x,v)
    ix.inference(x,v,reader,ix.NAMES,'both')
    for g in (third,final):
        tr.predict([b,b[::-1]],g)
        tr.predict([b],g)
    warm=now()-t
    print('warm',warm,flush=True)
    signatures={}
    for j,(k,charts)in enumerate(groups.items()):
        for method in np.roll(ARMS,j*2).tolist():
            if (a.out/'pause').exists():return
            folder=root/k/method
            if not folder.exists():
                tmp=outdir(folder)
                start=now()
                logs={}
                for chart in charts:
                    items={r['uid']:r for r in m['groups'][chart]['rows']}
                    logs[chart]=evaluate_one(method,nets,items,a.out/'inputs'/chart,tmp,start)
                seconds=now()-start
                save(tmp/'receipt.json',dict(charts=logs,seconds=seconds,setup_seconds=warm))
                commit(tmp,folder)
            ids={r['uid']for i in charts for r in m['groups'][i]['rows']}
            result=verify(folder,ids)
            signatures[k+'/'+method]=sha(folder/'receipt.json')
            print(k,method,round(result['seconds'],3),len(ids),flush=True)
    ensure(read(lock)==identity(a.device) and len(signatures)==len(groups)*len(ARMS),'Changed or incomplete run')
    seal=dict(manifest=sha(lock),logs=signatures)
    if not(root/'seal.json').exists():save(root/'seal.json',seal)
    ensure(read(root/'seal.json')==seal,'Sealed table differs')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','run','grade'])
    parser.add_argument('--root',type=Path,required=True,help='Cache of authorized raw blocks')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--fetch',action='store_true',help='Retrieve missing authenticated public inputs')
    for name in ['weights','transfer','finals']:parser.add_argument('--'+name,type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=parser.parse_args()
    if a.phase=='prepare':pack(a)
    elif a.phase=='run':bench(a)
    else:
        import panel_grade
        panel_grade.grade(a)
if __name__=='__main__':main()
