"""Fix local CT footprints for two parallel and two short re-traces. Common pilot only."""
from pathlib import Path
from time import perf_counter
from itertools import product
import argparse,sys,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from paired_surfaces import w,np,torch,require,sha,lock,read,KEYS
import replica_access as atlas,atlas_access as src
import survey_support as support,survey_local as local
V3=('a77f0f8b30d8d2e1216ac70d77470ac495459b9f61c34fccf9bfe3d2d5099263',
    'a11f5abb6b4029584710a0f0895f5a089bb3eb094eca81a33c7c32e4860c5915')
def center(rail):return np.floor(np.mean(rail,0)).astype(int)-128
def keys(org):
    return sorted('/'.join(map(str,v))for v in product(*(range(q//128,(q+255)//128+1)for q in org[::-1])))
def rails(a,pt,near=False):
    j,i=pt['y'],pt['x'];l=np.arange(-21,22,14)
    def mark(ij):
        y,x=ij
        if np.min(y)<0 or np.max(y)>=384 or np.min(x)<0 or np.max(x)>=384 or not a['v'][ij].all():return None
        guide=a['p'][ij]+a['offset']
        if not near and np.linalg.norm(guide-a['offset']-a['p'][j,i],axis=-1).min()<24:return None
        lengths=np.linalg.norm(np.diff(guide,axis=0),axis=1)
        if lengths.min()<1 or lengths.max()>32 or np.linalg.norm(guide[0]-guide[-1])<12:return None
        return guide
    if near:return [mark((j-10,i+l)),mark((j+l,i+10))]
    # Longest balanced run on the measured A chart. Never score the ink again to decide an axis.
    alts=[]
    for axis,vector in enumerate((a['v'][j,:],a['v'][:,i])):
        origin=(i if axis==0 else j)
        lo=np.nonzero(~vector[:origin])[0];hi=np.nonzero(~vector[origin:])[0]
        extent=min(origin-(lo[-1]if len(lo)else -1),hi[0]if len(hi)else len(vector)-origin)
        lines=[mark((j+l,i+d)if axis==0 else(j+d,i+l))for d in (-44,44)]
        alts.append((int(all(x is not None for x in lines)),int(extent),-axis,lines))
    best=max(alts,key=lambda s:s[:3])
    return best[-1]if best[0]else [None,None]
def reader(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    file=a.reader
    require(file is not None and sha(file)in V3,'Supply --reader with a pinned V3 numeric NPZ')
    return support.Engine(support.ReaderV3(file,device=a.device),'fp16'if a.device=='cuda'else'fp32',4)
def pilot(a,net):
    first,n=local.predict('rc14',net,a['pixels'],a['v'],2/3)
    pts,strict,_=local.targets(first,a['inside'],2/3)
    paths=[[rails(a,p,kind)for p in pts]for kind in (False,True)]
    stamps=dict(ct=hashlib.sha256(a['pixels'].tobytes()).hexdigest(),
               fields=hashlib.sha256(first.tobytes()).hexdigest(),
               coords=[[p['y'],p['x']]for p in pts])
    return first,strict,pts,paths,n,stamps
def request(row,root,net):
    a,_=support.render_now(row,root)
    _,_,_,paths,_,stamps=pilot(a,net)
    blocks=set(row['blocks']);guides=[]
    for group in paths:
        measured=0
        for pair in group:
            for rail in pair:
                if rail is None:continue
                blocks.update(keys(center(rail)))
                measured+=1
        guides.append(measured)
    return dict(id=row['id'],roll=row['roll'],extra=sorted(blocks-set(row['blocks'])),potential=guides,**stamps)
@torch.inference_mode()
def schedule(a):
    start=perf_counter()
    docs=atlas.index()
    net=reader(a)
    folder=a.root/'pilot'
    meta=dict(device=a.device,reader=sha(a.reader),sites=docs['inputs'],
        sources={p.name:sha(p)for p in [Path(__file__),Path(support.__file__),Path(local.__file__)]})
    lock(folder/'setup.json',meta)
    logs={}
    for k in KEYS:
        if (folder/'pause').exists():return
        claims=folder/(k+'.json')
        if not claims.exists():
            rows=[request(row,a.root,net)for row in docs['sites'][k]]
            lock(claims,rows)
        rows=read(claims);logs[k]=sha(claims)
        require(len(rows)==6 and all(item['roll']==k for item in rows),'Changed allocation')
        print(k,len(set(q for item in rows for q in item['extra'])),np.sum([r['potential']for r in rows],0).tolist(),
             round(perf_counter()-start,1),flush=True)
    lock(folder/'sealed.json',dict(config=sha(folder/'setup.json'),records=logs))
def supplement(root,fetch=False):
    doc=atlas.index()['sites']
    path=D/'revisit_blocks.json'
    data=read(path)
    require(data['sites']==sha(D/'replication_sites.json')and set(data['extra'])==set(doc),'Wrong CT support')
    with src.ThreadPoolExecutor(4)as pool:
        for k in KEYS:
            rows=doc[k]
            for row in rows:
                members=data['extra'][k][str(row['id'])]
                def get(b):src.block(root,dict(row,blocks=members),b,fetch)
                list(pool.map(get,members))
            print(k,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['plan','additional'])
    for name in ('root','reader'):p.add_argument('--'+name,type=Path,required=name=='root')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--fetch',action='store_true')
    a=p.parse_args()
    if a.phase=='plan':schedule(a)
    else:supplement(a.root,a.fetch)
