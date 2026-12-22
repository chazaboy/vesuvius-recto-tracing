"""Prospective comparison on new locations in three scans. Input preparation is separate."""
from pathlib import Path
import time,argparse,sys
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import rc14,reader_check,family_select,family14
import selector_access as access
from selector_access import read,sha,ensure,np,prepared
from panel_order import save,verify
from io14 import outdir,commit
import torch,ink14,flat14,orient14,calibrate14,transfer14,aj_compare,dev_reader
clock=time.perf_counter
GATES=['equal','constant','adaptive']
ARMS=['four','v3','villa','scan','aj','order','automatic']+GATES
def identity(a):
    import automatic14
    paths=[Path(m.__file__)for m in (access,ink14,flat14,orient14,calibrate14,transfer14,aj_compare,dev_reader,automatic14)]
    paths+=[Path(__file__),D/'selector_grade.py',D/'selector_sites.json',D/'selector_excluded.json',D/'reader_check.py',Path(family_select.__file__),Path(family14.__file__),family_select.POLICY,D/'panel_grade.py',D/'panel_order.py',
            D/'order_replay.py',D.parent/'core14/faster.py',D.parent/'legacy13/mask_normalize.py',
            D.parent/'legacy13/reader/trial_reader.py']
    return dict(programs={p.name:sha(p)for p in paths},arms=ARMS,device=a.device,torch=str(torch.__version__),
         budget=60,checkpoint=aj_compare.DIGEST)
def sync(device):
    if device=='cuda':torch.cuda.synchronize()
def bench_one(method,nets,items,read_one,folder,start):
    if method not in GATES:return reader_check.bench_one(method,nets,items,read_one,folder,start)
    readers,third,final,aj=nets
    views=[]
    def write(k,s,v,m,av):
        ensure(s.shape==(2,384,384)and s.dtype==np.float32 and np.isfinite(s).all()and s.min()>=0. and s.max()<=1.,'Score map')
        ensure(m.shape[1]==2 and av.shape==(2,)and av.dtype==bool and not s[~av].any() and not s[:,~v].any(),'Missing score assigned')
        ensure(av.any()==v.any()and np.all(av<=m.any(0)),'Inconsistent coverage')
        p=folder/(k+'.npy')
        with p.open('xb')as f:np.save(f,s)
        ensure(np.array_equal(s,np.load(p,allow_pickle=False)),'Score changed on write')
        return dict(sha=sha(p),used=int(m.sum()))
    keys=list(items)
    def load(key):
        _,x,v=read_one(key)
        return x,v
    return family_select.chart(keys,load,readers,write,third,final,start=start,method=method)
def validate(a,k,charts,m,method):
    ids={r['uid']for c in charts for r in m['groups'][c]['rows']}
    folder=a.out/k/method
    log=verify(folder,ids)
    ensure(set(log['charts'])==set(charts),'Different source charts')
    for c,q in log['charts'].items():
        ensure({t['id']for t in q['views']}=={t['uid']for t in m['groups'][c]['rows']},'Missing trial')
    return log
@torch.inference_mode()
def run(a):
    ensure(all((a.weights,a.transfer,a.finals,a.aj)),'Provide the four sets of weights')
    if a.phase=='run':
        m,groups=access.catalog()
        config=identity(a)
        p=a.out/'config.json'
        if not p.exists():save(p,config)
        ensure(read(p)==config,'Reader sources changed')
    warm=clock()
    nets=(*dev_reader.init(a),aj_compare.load(a.aj,a.device))
    tmp=outdir(a.out/'warmup')
    rng=np.random.default_rng(141252)
    sample=rng.integers(0,229,(21,512,512),dtype='u1')
    central=sample[:,64:448,64:448];valid=central[2:-2].any(0)
    def dummy(k):return sample,central,valid
    for arm in ARMS:
        p=tmp/arm;p.mkdir()
        rec=bench_one(arm,nets,{'exercise':{'measured':int(valid.sum())}},dummy,p,clock())
        if a.phase=='test':print(arm,rec['orders'],rec['forward_examples'],flush=True)
    for name in ARMS:
        q=tmp/name
        (q/'exercise.npy').unlink()
        q.rmdir()
    tmp.rmdir()
    sync(a.device)
    setup=clock()-warm
    print('Warmup',round(setup,3),flush=True)
    if a.phase=='test':return
    table={}
    for i,(k,charts)in enumerate(groups.items()):
        for method in np.roll(ARMS,2*i+1).tolist():
            if (a.out/'pause').exists():return
            target=a.out/k/method
            if not target.exists():
                tmp=outdir(target)
                sync(a.device);start=clock()
                logs={}
                for c in charts:
                    rows={r['uid']:r for r in m['groups'][c]['rows']}
                    def read_one(key):return prepared(a,c,rows[key])
                    logs[c]=bench_one(method,nets,rows,read_one,tmp,start)
                sync(a.device)
                elapsed=clock()-start
                save(tmp/'receipt.json',dict(charts=logs,seconds=elapsed,warm_seconds=setup))
                commit(tmp,target)
            rec=validate(a,k,charts,m,method)
            print(k,method,round(rec['seconds'],2),sum(len(t['views'])for t in rec['charts'].values()),flush=True)
            table[k+'/'+method]=sha(target/'receipt.json')
    ensure(identity(a)==read(a.out/'config.json'),'Changed policy')
    seal=dict(config=sha(a.out/'config.json'),timing=table)
    dst=a.out/'sealed.json'
    if not dst.exists():save(dst,seal)
    ensure(read(dst)==seal,'Changed seal')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','test','run','grade'))
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    for k in ('root','out','weights','transfer','finals','aj'):p.add_argument('--'+k,type=Path,required=k in ('out','root'))
    a=p.parse_args()
    ensure(__debug__,'Use Python without -O')
    if a.phase=='prepare':return access.prepare(a)
    if a.phase=='grade':
        import selector_grade
        return selector_grade.grade(a)
    run(a)
if __name__=='__main__':main()
