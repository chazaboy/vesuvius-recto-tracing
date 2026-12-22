"""Repeat the public two-click study. Use a local, trusted checkout and authorized data."""
from pathlib import Path
import sys,argparse,io,json,hashlib,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs import BASE,HERE,require,sha,np
from concurrent.futures import ThreadPoolExecutor
import torch,tifffile
from fiber_pair14 import models,infer
REF=json.loads((HERE/'link_inputs.json').read_bytes())
def upstream(peer):
    for name,h in REF['package'].items():require(sha(peer/'ctfiber'/name)==h,'Unexpected peer file '+name)
    require(sha(peer/'tools/alternatives.py')==REF['alternate'],'Wrong distractor source')
    sys.path[:0]=[str(peer),str(peer/'tools')]
def payload(source,cube,k):
    r,=[r for r in REF['files']if r['group']==cube and r['kind']==k]
    if source.is_dir():
        data=(source/Path(*Path(r['name']).parts[-2:])).read_bytes()
    elif source.suffix.lower()=='.zip':
        with zipfile.ZipFile(source)as z:
            require(z.getinfo(r['name']).file_size<=160*2**20,'Unexpected input size')
            data=z.read(r['name'])
    else:
        table=json.loads(source.read_bytes())
        data=(source.parent/table[r['name']]).read_bytes()
    require(hashlib.sha256(data).hexdigest()==r['sha'],'Unexpected source file '+r['name'])
    return data

def group(source,j,n):
    from ctfiber import dataset
    from alternatives import NearbyPaths,read_paths
    cube=dataset.TEST[j]
    raw=payload(source,cube,'nml')
    require(b'<!DOCTYPE'not in raw and b'<!ENTITY'not in raw,'Unsafe XML')
    near=NearbyPaths(read_paths(raw,cube))
    cases,_=dataset.make_cases(raw,cube,span=n)
    vec=[c.endpoints for c in cases]
    neg=[]
    for i,c in enumerate(cases):
        p,q=c.endpoints
        v=near.find(c.tree,p,q)
        if not v:continue
        neg.append((i,len(vec)))
        vec.append(np.stack([p,v[0].end]))
    order=np.random.default_rng(83222+n+j*311).permutation(len(vec))
    return np.asarray(vec)[order,:,::-1].copy(),np.argsort(order),cases,neg

def compare(scan,tasks,workers):
    from ctfiber.api import trace
    def one(pair):
        d=trace(scan,*pair[:,::-1].copy(),learned=True)
        return d.points[:,::-1],d.score
    with ThreadPoolExecutor(workers)as pool:
        y,s=zip(*pool.map(one,tasks))
    return y,np.asarray(s)
def summarize(x):
    t=np.array(x);dist,peak,count,right=t.T
    return dict(n=len(t),mean=float(dist.mean()),good=int((peak<=4).sum()),over4=int((dist>4).sum()),
      worst8=int((peak>8).sum()),alternatives=int(count.sum()),correct=float(right.sum()),both=float(right[peak<=4].sum()))
def evaluate(curves,scores,inv,refs,alt):
    from ctfiber.metrics import errors
    seen=dict(alt)
    out=[]
    for i,c in enumerate(refs):
        a=inv[i];p=curves[a][:,::-1]
        require(np.allclose(p[[0,-1]],c.endpoints,rtol=0,atol=.0001),'Incorrect clicks')
        win=0.
        if i in seen:
            b=inv[seen[i]]
            win=float(scores[a]>scores[b])+.5*float(scores[a]==scores[b])
        z=errors(p,c.reference)
        out.append([z['error'],z['max_error'],int(i in seen),win])
    return out
def verify(report):
    p=BASE/'study.json'
    if not p.is_file():return
    ledger=json.loads(p.read_bytes())['links']['official']
    for n,groups in report.items():
        for name,r in groups.items():
            for k,v in r.items():
                want=ledger[n]['all'][name][k]
                if abs(want-v)>1.e-5:print('Difference',n,name,k,v,'expected',want,flush=True)
@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--peer',required=True,type=Path,help='Trusted CT Fiber Trace checkout at '+REF['revision'])
    ap.add_argument('--source',required=True,type=Path,help='Original fiber-skeletons.zip, Dataset001 directory, or path map keyed by ZIP member')
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--both',action='store_true',help='Also run the unmodified CT Fiber Trace combined mode')
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--one-block',action='store_true',help='Run a cheap partial check on block zero')
    args=ap.parse_args()
    require(1<=args.jobs<=8,'Choose 1 to 8 jobs')
    require(not args.out.exists(),'Specify a new output path')
    upstream(args.peer)
    from ctfiber import dataset
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    net=models(args.device)
    rows={str(n):{}for n in [64,128]};blocks={}
    for j,cube in enumerate(dataset.TEST):
        if args.one_block and j>0:break
        scan=tifffile.imread(io.BytesIO(payload(args.source,cube,'ct')))
        require(scan.dtype==np.uint8 and scan.shape==(int(cube.split('_')[-1]),)*3,cube)
        for n in [64,128]:
            pair,inv,cases,neg=group(args.source,j,n)
            y=infer(scan,pair,net)
            out={'selected':(y['selected'],y['selected_score'])}
            if args.both:out['combined']=compare(scan,pair,args.jobs)
            part=blocks[f'{j}-{n}']={}
            for name,(curves,scores)in out.items():
                stats=evaluate(curves,scores,inv,cases,neg)
                rows[str(n)].setdefault(name,[]).extend(stats)
                part[name]=summarize(stats)
            print(j,n,part,flush=True)
    result={n:{k:summarize(y)for k,y in G.items()}for n,G in rows.items()}
    if not args.one_block:verify(result)
    with args.out.open('x')as f:json.dump(dict(blocks=blocks,pooled=result,partial=args.one_block),f,indent=2,allow_nan=False)
    print('Pooled',result)
if __name__=='__main__':main()
