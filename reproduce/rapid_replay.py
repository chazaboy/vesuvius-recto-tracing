"""Re-time exactly the same three methods. Compare with a complete original archive after sealing."""
from pathlib import Path
import sys,time,argparse,shutil
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import wide_replay as w
from wide_replay import torch,np,require,sha,lock,read,ARMS
from scipy import ndimage as nd
import numba,rapid14
from rectify import densify
import fixed14
def check_samples():
    rng=np.random.default_rng(141224)
    ct=rng.integers(0,256,(151,127,116),dtype='u1')
    count=0
    valid=0
    for i in range(5):
        a=rng.uniform(-4,144,(65,27,3))
        n=rng.normal(size=3)
        n/=np.linalg.norm(n)
        if i==0:
            a=np.round(a*2.)*.5
            n=np.array([0.,.5,1.])
        if i==1:
            a[:10]=0
            a[10:20]=[115,126,150]
            n=np.array([0.,0.,1.])
        if i==2:ct=ct[::-1]
        if i==3:ct=ct.copy()
        r=32 if i%2 else 72
        y,ok=rapid14.sample(ct,a,n,r)
        xyz=densify(a)[:,:,None]+np.arange(-r,r+1)[:,None]*n
        e=nd.map_coordinates(ct,np.moveaxis(xyz[...,::-1],-1,0),order=1,prefilter=False)
        good=((xyz>=0)&(xyz<=np.asarray(ct.shape[::-1])-1)).all(-1)
        require(np.array_equal(y,e),'Trilinear mismatch '+str(np.count_nonzero(y!=e)))
        require(np.array_equal(ok,good[::2,::2,8:-8]),'Extent mismatch')
        count+=y.size
        valid+=int(ok.sum())
    return dict(samples=count,valid=valid)
def prep(a,names):
    original=a.original/'sealed.json'
    source=read(original)
    require(sha(a.original/'config.json')==source['config'],'Unsealed previous run')
    settings=read(a.original/'config.json')
    for k in names:
        path=a.original/'marks'/(k+'.npy')
        require(sha(path)==settings['inputs'][k],'Input changed')
        new=a.out/'marks'/path.name
        new.parent.mkdir(parents=True,exist_ok=True)
        if not new.exists():
            with new.open('xb')as f:f.write(path.read_bytes())
        require(sha(new)==sha(path),'Changed guide data')
    require(w.config(a,names)==settings,'Different original models, cases, device or environment')
    lock(a.out/'config.json',settings)
    return dict(config=source['config'],control=sha(original),source=sha(Path(__file__)),engine=sha(Path(rapid14.__file__)),
                numba=numba.__version__,rotation='one minus index')
@torch.inference_mode()
def controls(a,models,num):
    k=w.META['groups']['original31'][0]
    ct=w.reader(a,k,'volume')
    times=[[],[]]
    for j,(_,line)in enumerate(w.inputs(a,k)[:num]):
        b,n=fixed14.plane(ct,line)
        pair=[]
        for idx in [j%2,1-(j%2)]:
            f=[fixed14,rapid14][idx]
            t=time.perf_counter()
            pair.append(f.propose(ct,b,n,line,*models[1:]))
            times[idx].append(time.perf_counter()-t)
        for i,(v,u)in enumerate(zip(*pair)):
            require(np.array_equal(v,u,equal_nan=True),'Trace '+str(j)+' output '+str(i)+' differs')
    print('Setup curves exact',num,'average reference / accelerated',np.round(np.mean(times,1),4),flush=True)
    return times
@torch.inference_mode()
def run(a,names,test=False):
    if not test:
        evidence=prep(a,names)
        lock(a.out/'version.json',evidence)
    t=time.perf_counter()
    result=check_samples()
    print('Sampler',result,'setup',round(time.perf_counter()-t,2),flush=True)
    models,_=w.install(a)
    checks=controls(a,models,12 if test else 2)
    if test:return
    first=time.perf_counter()-t
    print('Cold setup seconds',round(first,2),flush=True)
    original=fixed14.propose
    receipts={}
    config=read(a.out/'config.json')
    try:
        fixed14.propose=rapid14.propose
        for i,k in enumerate(names):
            for method in np.roll(ARMS,1-i).tolist():
                if (a.out/'pause').exists():return
                receipts[k+'/'+method]=w.run_group(a,method,models,k,config)
    finally:
        fixed14.propose=original
    require(evidence==prep(a,names),'Changed sources')
    if not (a.out/'sealed.json').exists():
        lock(a.out/'sealed.json',dict(config=evidence['config'],files=receipts,check=sha(a.out/'version.json'),
             cold=first,samples=result,controls=checks))
def compare(a,names):
    evidence=prep(a,names)
    copy=read(a.out/'sealed.json')
    require(sha(a.out/'version.json')==copy['check']and read(a.out/'version.json')==evidence,'Changed timing configuration')
    diff={m:dict(traces=0,identical=0,changed=0,maximum=0.,different_support=0)for m in ARMS}
    for k in names:
        for m in ARMS:
            clocks=[]
            for root in [a.original,a.out]:
                p=root/'curves'/k/m/'times.json'
                require(sha(p)==read(root/'sealed.json')['files'][k+'/'+m],'Altered times')
                clocks.append(read(p))
            rec=diff[m]
            require(len(clocks[0])==len(clocks[1]),'Different number of traces')
            for j,(left,right)in enumerate(zip(*clocks)):
                rec['traces']+=1
                files=[root/'curves'/k/m/(str(j)+'.npy')for root in [a.original,a.out]]
                require([sha(f)for f in files]==[left['hash'],right['hash']],'Changed array')
                if left['hash']==right['hash']:
                    rec['identical']+=1
                else:
                    l,r=[np.load(f,allow_pickle=False)for f in files]
                    rec['different_support']+=int((np.isfinite(l)!=np.isfinite(r)).sum())
                    delta=abs(l-r)
                    rec['changed']+=int((delta>0).sum())
                    rec['maximum']=max(rec['maximum'],float(np.nanmax(delta)))
    lock(a.out/'parity.json',diff)
    print('Comparison with original timing',diff,flush=True)
    w.grade(a,names)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('check','test','run','grade'))
    for k in ['original','out','secondary','cubes','relay','scroll-trace']:p.add_argument('--'+k,type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args();a.fetch=False
    require(__debug__,'Run Python without -O')
    if a.phase=='check':
        print(check_samples());return
    w.setup(a)
    names=sum(w.panels().values(),[])
    if a.phase=='grade':compare(a,names)
    else:run(a,names,a.phase=='test')
if __name__=='__main__':main()
