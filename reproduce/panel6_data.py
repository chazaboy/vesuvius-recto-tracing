"""Register the same HTC682 panels, supported crop tiles and marks as Ink Tie.

Geometry trials see a list of cube origins, their CT and marks only. Make all
measurements with the upstream evaluation routines after the prediction seal.
"""
from pathlib import Path
from types import ModuleType,SimpleNamespace
from itertools import product
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ndi
import sys,ast,types,importlib.util,argparse,re,hashlib
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import atlas_access as src
from atlas_access import save,sha,np,read,check
PANEL='https://raw.githubusercontent.com/HTC682/ink-in-3d/e6c80d47f83d19d056ad8aad7da31a146c3afa03/'
PITCH={'PHerc0009B':8.640,'PHerc0500P2':9.362,'PHerc0841':9.366}
NAMES=list(PITCH)
def module(root):
    """Instantiate the exact solver in an isolated package. Only use checked local files."""
    p=D/'panel6_commit.json'
    check(sha(p)=='1ee71c0b1f18b4721b5e8849303bf044f49372c4c11c8560c41a79fe56ac1a7e','Pinned module list changed')
    doc=read(p)
    codes={}
    for name,sig in doc['files'].items():
        path=root/name
        data=path.read_bytes()
        check(hashlib.sha256(data).hexdigest()==sig,'Wrong upstream version for '+str(name))
        codes[path.stem]=data
    prefix='_scroll_layers_3b4d5b3'
    if prefix in sys.modules:return sys.modules[prefix]
    parent=ModuleType(prefix)
    parent.__path__=[]
    sys.modules[prefix]=parent
    def install(name):
        full=prefix+'.'+name
        m=ModuleType(full)
        m.__package__=prefix
        m.__file__=str(root/'recto/winding'/(name+'.py'))
        sys.modules[full]=m
        setattr(parent,name,m)
        exec(compile(codes[name],m.__file__,'exec'),m.__dict__)
    for name in ['ink_field','ink_cube','ink_trace','ink_hunt','ink_reread','ink_span','ink_tie','ink_slope']:
        install(name)
    # Use the published evaluation routines without their network and CLI dependencies.
    funcs=dict(np=np,ndi=ndi,product=product,base=SimpleNamespace(TOLERANCES=(2,4,8)))
    for file,keys in [('ink_tiles',['blocks','coords']),('ink_first',['panel_cases','measure','ap_reached']),
                      ('ink_tie_testbed',['pick']),('ink_span_testbed',['geometry','evaluate'])]:
        tree=ast.parse(codes[file])
        tree.body=[t for t in tree.body if isinstance(t,ast.FunctionDef)and t.name in keys]
        check(len(tree.body)==len(keys),'Evaluation functions absent')
        exec(compile(tree,file+'.py','exec'),funcs)
        for key in keys:
            setattr(parent,key,funcs[key])
            setattr(funcs['base'],key,funcs[key])
    parent.version=doc['commit']
    return parent
def index():
    p=D/'panel6_sites.json'
    check(sha(p)=='085624f0ec90c8760df7543d493c94daa2185761cd2b481081c73b3e15788333','Unexpected panel index')
    meta=read(p)
    check(list(meta['sites'])==NAMES,'Different panels')
    return meta
def geometry(root,k,r,fetch,labels=False):
    check(k in PITCH,'Unknown panel')
    file=root/'panels'/(k+'.npz')
    if not file.exists()and fetch:
        import requests
        url=PANEL+file.name
        with requests.get(url,stream=True,timeout=(15,75))as response:
            check(response.url==url and response.status_code==200,'Unexpected archive source')
            data=response.raw.read(16_000_001,decode_content=True)
        check(len(data)<=16_000_000 and hashlib.sha256(data).hexdigest()==r['panel'],'Archive mismatch')
        file.parent.mkdir(parents=True,exist_ok=True)
        with file.open('xb')as f:f.write(data)
    check(sha(file)==r['panel'],'Wrong data for '+k)
    with np.load(file,allow_pickle=False)as z:
        names=['xyz','known']+(['label','normal']if labels else[])
        row={n:z[n]for n in names}
    check(row['known'].dtype==bool and int(row['known'].sum())==r['known'],'Wrong support')
    return row
def assemble(root,k,r,fetch,modules,labels=False):
    row=geometry(root,k,r,fetch,labels)
    sel=list(modules.panel_cases(row))
    index=np.concatenate([ix for _,_,ix,_ in sel])
    owner=np.concatenate([np.full(len(ix),i)for i,_,ix,_ in sel])
    origins=np.stack([o for _,o,_,_ in sel])
    zyx=row['xyz'][row['known']][index,::-1].astype(float)
    marks=zyx[modules.pick(zyx-origins.min(0),12)]
    check(len(np.unique(index))==len(index)==r['n'] and origins.tolist()==r['origins'],'Sampling plan mismatch')
    return row,index,owner,zyx,marks
def materialize(a,local=None):
    m=index();modules=module(a.layers)
    check(m['head']==modules.version,'Wrong baseline')
    tables={}
    for k,r in m['sites'].items():
        _,_,_,_,marks=assemble(a.root,k,r,a.fetch,modules)
        fields=sorted({'/'.join(map(str,j))for pt in r['origins']for j in modules.coords(np.asarray(pt))})
        check(fields==sorted(r['blocks']),'Unexpected block inventory')
        def verify(b):load(a.root,k,r,b,a.fetch,local)
        with ThreadPoolExecutor(max_workers=4)as workers:list(workers.map(verify,fields))
        tables[k]=dict(marks=marks.tolist(),origins=r['origins'],scan=r['scan'],blocks=r['blocks'])
        print(k,len(fields),len(r['origins']),r['n'],flush=True)
    save(a.root/'panel6-inputs.json',tables)

def load(root,k,r,b,fetch=False,local=None):
    check(k in PITCH and re.fullmatch(r'\d+/\d+/\d+',b)and b in r['blocks'],'Bad block key')
    if local is not None:
        raw=local(k,b)
        check(len(raw)==128**3 and hashlib.sha256(raw).hexdigest()==r['blocks'][b],'Changed cached CT')
        return raw
    return src.block(root,dict(r,roll=k),b,fetch)
def cubes(root,k,r,local=None):
    """All same-CT methods use one independently verified read per raw block."""
    def read_block(b):return np.frombuffer(load(root,k,r,b,False,local),'u1').reshape((128,)*3)
    keys=sorted(r['blocks'])
    with ThreadPoolExecutor(max_workers=3) as ex:tiles=dict(zip(keys,ex.map(read_block,keys)))
    outputs=[]
    for pt in r['origins']:
        start=np.array(pt)
        data=np.empty((256,)*3,'u1')
        total=0
        for key in product(*(range(i//128,(i+255)//128+1)for i in start)):
            a=np.array(key)*128;lo=np.maximum(a,start);hi=np.minimum(a+128,start+256)
            parts=lambda q:tuple(slice(i,j)for i,j in zip(lo-q,hi-q))
            data[parts(start)]=tiles['/'.join(map(str,key))][parts(a)]
            total+=int(np.prod(hi-lo))
        check(total==256**3,'Incomplete crop')
        outputs.append(data)
    return outputs
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--layers',type=Path,required=True)
    p.add_argument('--fetch',action='store_true')
    materialize(p.parse_args())
