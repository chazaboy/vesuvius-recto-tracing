"""Prepare masked CT training examples for the optional normal-offset correction."""
from pathlib import Path
from inputs import *
from io14 import read_mesh
from concurrent.futures import ThreadPoolExecutor
def materialize(path,signature,url,fetch):
    if not path.exists()and fetch:
        import urllib.request
        require(url.startswith(('https://dl.ash2txt.org/datasets/surfaces/ATLAS-15k_surfaces_cleaned/',
                            'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc')),'Unexpected source')
        with urllib.request.urlopen(url,timeout=90)as request:data=request.read(8<<20)
        require(hashlib.sha256(data).hexdigest()==signature,'Downloaded file differs from manifest')
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb')as f:f.write(data)
    require(sha(path)==signature,'Unexpected file '+str(path))
def load(args,r):
    source=args.source
    mesh=source/'refs'/r['key']
    for name,h in r['surface'].items():materialize(mesh/name,h,r['surface_url']+name,args.fetch)
    xyz,mask,pitch,meta=read_mesh(mesh)
    require(abs(pitch-2.)<.001 and meta['uuid']==r['key'],'Wrong mesh coordinates')
    coords=np.array([list(map(int,k.split('/')))for k in r['blocks']],dtype='i4')
    start=coords.min(0);size=coords.max(0)+1-start
    require(0<np.prod(size)<400,'Too many blocks')
    a=np.zeros(tuple(size*128),'u1');seen=np.zeros(tuple(size),bool)
    def one(row):
        k,idx=row;file=source/'images'/r['roll']/k
        if not file.exists()and getattr(args,'local',None):file=args.local(r['roll'],k)
        materialize(file,r['blocks'][k],r['ct_url']+k,args.fetch)
        a[tuple(slice(128*i,128*(i+1))for i in idx)]=np.fromfile(file,'u1').reshape((128,)*3)
        seen[tuple(idx)]=True
    with ThreadPoolExecutor(3)as pool:list(pool.map(one,zip(r['blocks'],coords-start)))
    return a,start[::-1]*128,seen,xyz,mask
def prepare(args,src,examples):
    src.mkdir(parents=True,exist_ok=True)
    plan=json.loads((HERE/'field_plan.json').read_bytes())
    require(len(plan)==24 and sum(r['fit']for r in plan)==16,'Bad plan')
    rows=[]
    for r in plan[:1]if args.probe else plan:
        file=src/f"{r['index']:02}.npz"
        if not file.is_file():
            data=examples(r,*load(args,r))
            require(len(data['case'])==r['cases']and data['sparse'].sum()==r['marks'],'Reconstruction mismatch')
            with file.open('xb')as f:np.savez(f,**data)
        with np.load(file,allow_pickle=False)as z:
            require(len(z['case'])==r['cases'] and z['sparse'].sum()==r['marks'],'Wrong chart count')
        rows.append(dict(id=r['index'],fit=r['fit'],file=sha(file)))
        print(r['key'],r['cases'],flush=True)
    value=dict(groups=rows,plan=sha(HERE/'field_plan.json'))
    if not (src/'index.json').exists():note(src/'index.json',value)
    require(json.loads((src/'index.json').read_bytes())==value,'Cache changed')
