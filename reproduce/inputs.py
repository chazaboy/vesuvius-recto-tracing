"""Locate trusted upstream functions and hash-check caller-supplied local CT and label cubes."""
import json,sys,hashlib,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path[:0]=[str(BASE),str(BASE/'core14'),str(BASE/'legacy13'),str(BASE/'legacy13/upstream')]
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
import numpy as np
META=json.loads((HERE/'cubes.json').read_bytes())
def require(value,msg):
    if not value:raise ValueError(msg)
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def locate(folder):
    root=Path(folder).resolve()
    for k,h in META['upstream_sha'].items():
        p=root/k
        if sha(p)!=h:
            require(k.endswith('.py')and hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,'Unexpected revision of '+k)
    sys.path.insert(0,str(root))
    import scan_data,surface_benchmark,surface_grow
    for mod in (scan_data,surface_benchmark,surface_grow):
        require(Path(mod.__file__).resolve().parent==root,'Import path collision')
    return surface_benchmark,surface_grow
def cube(folder,region,kind,fetch=False):
    from scan_data import unpack_nrrd
    require(kind in ('volume','mask')and region in META['hashes'],'Unknown input')
    name=region+'_'+kind+'.nrrd'
    p=Path(folder)/name
    if not p.exists()and (p.parent/region/name).exists():p=p.parent/region/name
    h=META['hashes'][region][kind]
    if not p.exists()and fetch:
        import urllib.request
        link=META['catalog']+region+'/'+name
        require(link.startswith('https://dl.ash2txt.org/full-scrolls/Scroll1/'),'Unexpected scan source')
        with urllib.request.urlopen(link,timeout=90)as response:raw=response.read(64<<20)
        require(hashlib.sha256(raw).hexdigest()==h,'Fetched input does not match the source digest')
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb')as f:f.write(raw)
    raw=p.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==h,'Wrong input for '+name)
    a=unpack_nrrd(raw,kind)
    return np.frombuffer(a,'u1'if kind=='volume'else'<u2').reshape((256,)*3)
def note(p,record):
    with Path(p).open('x',encoding='utf8')as f:json.dump(record,f,indent=2,allow_nan=False)
def check():
    groups=META['groups']
    require(len(set(sum(groups.values(),[])))==sum(map(len,groups.values()))==80,'Bad group split')
    get=lambda ids:np.array([list(map(int,k.split('_')))for k in ids])
    dev=get(groups['added20']+groups['original31']+groups['validation'])
    test=get(groups['test'])
    require((np.max(abs(test[:,None]-dev),axis=-1)>=256).all(),'Shared test voxel')
    require(np.sum((np.max(abs(test[:,None]-test),axis=-1)<256))==len(test),'Overlapping evaluation cubes')
    return groups
