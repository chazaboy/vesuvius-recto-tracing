"""Longitudinal sheet tracing with measured neighboring turns. Coordinates in scan level 2."""
from pathlib import Path
from time import perf_counter
import json,sys,itertools,hashlib,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from wide_replay import require,sha,lock,read,torch,np,BASE
import turn_replay as ref,crossings,along14 as new,lasagna14,io14
ARMS=['Mounted','Original','Prior','Bare','Density','Presence','Axis']
BASELINES={'Original':'original','Mounted':'mounted','Prior':'joint'}
def attach():
    doc=read(D/'turn4_inputs.json')
    for section in ('lines','blocks','cohorts'):
        items=doc[section]
        for key,value in items.items():
            require(ref.MAN[section].setdefault(key,value)==value,'Conflicting station registry')
def tag(j,i):return f'{j:02}-{i}'
def identifier(k,g):return hashlib.sha256(f'guide-only/{k}/{g}'.encode()).hexdigest()[:18]
def registration(a):
    files=[Path(__file__),Path(ref.__file__),Path(crossings.__file__),Path(lasagna14.__file__),Path(new.__file__),
      D/'turn_check_score.py',D/'turn_inputs.json',D/'turn3_inputs.json',D/'cubes.json',new.recto.MODEL,
      BASE/'core14/native-guide/guide-16000.npz']+[BASE/'core14'/(u+'.py')for u in
      ['normalpath14','axial14','curved14','march14','bent14','recto_action','recto14','relax','front14','constraints14']]
    if a.cohort=='spatial':files.append(D/'turn4_inputs.json')
    state=dict(cohort=a.cohort,arms=ARMS,seconds=60,sd2=lasagna14.WEIGHT,villa=lasagna14.SOURCES,
          versions={f.name:sha(f)for f in files},sd2_device=a.device,v5_device='cpu',torch=str(torch.__version__))
    if a.historical:
        require(a.cohort!='spatial','Historical predictions are for the older stations only')
        state['previous']=sha(a.historical/'seal.json')
    return state
def missing(center):
    z=hashlib.sha256(bytes(128**3)).hexdigest()
    first=np.floor(center[::-1]/128).astype(int)-1
    return sum(ref.MAN['blocks']['-'.join(map(str,first+np.array(t)))]==z for t in np.ndindex(3,3,3))
def prepare(a,folder):
    cases=[]
    for j,(i,*guides)in enumerate(ref.MAN['cohorts'][a.cohort]):
        v,c=ref.load_line(a,i)
        ct,origin=ref.volume(a,c[guides[1]])
        lost=missing(c[guides[1]])
        for t,g in enumerate(guides):
            row=dict(id=tag(j,t),case=identifier(i,g),center=c[guides[1]].tolist(),
                    origin=origin.tolist(),marks=c[g+ref.G].tolist(),missing=lost)
            cases.append(row)
        print(a.cohort,j,lost,flush=True)
    # Remove the middle turn position from the prepared data. A common fixed crop is all that is needed.
    for r in cases:del r['center']
    lock(folder/'guides.json',cases)
def local(a,row):
    org=np.array(row['origin'])
    ct,org2=ref.volume(a,org+192)
    require(np.array_equal(org,org2),'CT origin mismatch')
    return ct,org
def reuse(a,row,m):
    if a.historical is None or m not in BASELINES or (m=='Prior'and a.cohort!='third'):return None
    base=a.historical
    name=row['case']+'-'+BASELINES[m]
    meta=base/(name+'.json')
    p=meta.with_suffix('.npz')
    seal=read(base/'seal.json')
    require(sha(meta)==seal['files'][meta.name],'Prior receipt changed')
    r=read(meta)
    require(sha(p)==r['sha']and r['method']==BASELINES[m]and r['uid']==row['case'],'Different historical run')
    with np.load(p,allow_pickle=False)as z:
        require(np.array_equal(z['marks'],row['marks']),'Different starting marks')
        g=z['chart']if r['ok']else np.empty((0,0,3))
    return g,float(r['seconds']),sha(meta)
def solve(ct,x,m,w):
    if m in BASELINES:
        out=ref.solve(ct,x,BASELINES[m],w)
        return out['chart'],dict(mode=BASELINES[m])
    g,_,info=new.solve(ct,x,w['recto'],m,w['axis'])
    return g,info
def saved(path):
    r=read(path/'record.json')
    require(sha(path/'g.npy')==r['hash'],'Changed estimate')
    return r
def one(a,row,m,w,out):
    tmp=io14.outdir(out)
    used=reuse(a,row,m)
    if used:
        g,seconds,receipt=used
        details=dict(source=receipt)
    else:
        if a.device=='cuda':torch.cuda.synchronize()
        t=perf_counter()
        ct,origin=local(a,row)
        x=np.asarray(row['marks'])-origin
        try:
            if a.cohort=='spatial'and row['missing']:raise ValueError('Unavailable CT')
            grid,details=solve(ct,x,m,w)
            g=grid+origin
        except ValueError as e:g=np.empty((0,0,3));details=dict(failure=str(e))
    file=tmp/'g.npy'
    with file.open('xb')as f:np.save(f,g,allow_pickle=False)
    require(np.array_equal(g,np.load(file,allow_pickle=False),equal_nan=True),'Readback')
    if not used:
        if a.device=='cuda':torch.cuda.synchronize()
        seconds=perf_counter()-t
    lock(tmp/'record.json',dict(id=row['id'],arm=m,seconds=seconds,hash=sha(file),details=details,old=bool(used)))
    io14.commit(tmp,out)
def install(a,row):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    w=ref.models(a)
    w['axis']=lasagna14.initialize(a.villa,a.sd2,a.device)
    w['recto']=new.load(a.device)
    ct,org=local(a,row)
    for m in ARMS:
        if a.historical and m in ('Original','Mounted'):continue
        try:
            g,v=solve(ct,np.array(row['marks'])-org,m,w)
            print('warm',m,int(np.isfinite(g).all(-1).sum()),v,flush=True)
        except ValueError as exc:print('warm',m,str(exc),flush=True)
    return w
@torch.inference_mode()
def run(a,folder,probe):
    cfg=registration(a);rows=read(folder/'guides.json')
    if not probe:lock(folder/'config.json',cfg)
    w=install(a,next(row for row in rows if not row['missing']))
    if probe:
        for m in BASELINES:reuse(a,rows[0],m)
        return
    hashes={}
    for i,row in enumerate(rows):
        if (folder/'pause').exists():return
        for m in np.roll(ARMS,(i*3+1)%len(ARMS)).tolist():
            p=folder/'records'/row['id']/m
            if not p.exists():one(a,row,m,w,p)
            result=saved(p)
            require(result['id']==row['id']and result['arm']==m,'Run order')
            hashes[row['id']+'/'+m]=sha(p/'record.json')
        print(a.cohort,i+1,row['id'],flush=True)
    require(registration(a)==cfg,'Source changed')
    lock(folder/'sealed.json',dict(protocol=sha(folder/'config.json'),guides=sha(folder/'guides.json'),rows=hashes))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prepare','probe','run','score'])
    p.add_argument('--cohort',choices=['initial','replication','third','spatial'],required=True)
    for k in ('lines','volume','out','with-v5','historical','villa','sd2','development'):
        p.add_argument('--'+k,type=Path,required=k in ('lines','volume','out'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--fetch',action='store_true')
    a=p.parse_args()
    if a.cohort=='spatial':attach()
    if a.phase=='prepare':return prepare(a,a.out)
    require(not a.fetch,'Network available only during preparation')
    if a.phase=='score':
        from turn_check_score import score
        score(a,a.out)
    else:
        require(a.with_v5 and a.villa and a.sd2,'Supply all published models')
        run(a,a.out,a.phase=='probe')
if __name__=='__main__':main()
