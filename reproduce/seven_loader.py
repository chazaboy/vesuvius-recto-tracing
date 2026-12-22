"""Lightweight local VILLA sheet tracer adapter. Load only the verified source subset."""
from pathlib import Path
import os,sys,hashlib,ast,types,time,json,uuid
import numpy as np,torch
from scipy import ndimage as nd
D=Path(__file__).resolve().parent
MAN=D/'seven_inputs.json'
def sha(f):
    with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def ensure(s,why):
    if not s:raise ValueError(why)
ensure(sha(MAN)=='09c69217912912a96ee746dd1c967b6f748d9e3272817747a076432587763bea','Source manifest changed')
DOC=json.loads(MAN.read_bytes())
def get(path,addr,size,sig,fetch):
    if not path.exists()and fetch:
        import requests
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_name('.partial-'+uuid.uuid4().hex)
        with requests.get(addr,stream=True,headers={'Accept-Encoding':'identity'},timeout=(14,80))as r:
            r.raise_for_status()
            n=0
            with tmp.open('xb')as out:
                for b in r.iter_content(1<<20):
                    n+=len(b)
                    ensure(n<=size,'Unexpected response size')
                    out.write(b)
        ensure(tmp.stat().st_size==size and sha(tmp)==sig,'Unverified source')
        ensure(not path.exists(),'Target changed')
        tmp.rename(path)
    ensure(path.exists()and path.stat().st_size==size and sha(path)==sig,'Missing or changed '+str(path))
def inspect(root,fetch=False):
    url='https://raw.githubusercontent.com/ScrollPrize/villa/'+DOC['source']+'/'
    for name,(suffix,size,sig)in DOC['files'].items():
        get(root/'up'/name,url+suffix,size,sig,fetch)
    for f in (root/'up').rglob('*'):
        if f.is_file():
            name=f.relative_to(root/'up').as_posix()
            ensure(name in DOC['files'],'Use an isolated upstream cache with only the pinned sources. Run with python -B. Extra file '+name)
    get(root/'official.pt','https://huggingface.co/scrollprize/sheet_tracer_7pt_gap60/resolve/'+DOC['hf']+'/last.pt?download=true',DOC['size'],DOC['checkpoint'],fetch)
    return DOC['files']
def sample_array(values,points):
    # Array-index trilinear interpolation, unnormalised coordinates (ZYX).
    assert values.ndim==5 and points.ndim==5 and values.shape[1]==1
    shape=points.new_tensor(values.shape[2:])
    grid=((points+.5)*(2./shape)-1.).flip(-1)
    return torch.nn.functional.grid_sample(values.float(),grid.float(),align_corners=False,padding_mode='zeros')
def zscore_crops(crops):
    sd,mu=torch.std_mean(crops.double(),dim=(-3,-2,-1),correction=0,keepdim=True)
    return ((crops.double()-mu)/sd.clamp_min(1.e-6)).to(torch.float32)
def labels(x,connectivity):
    assert connectivity==4
    return nd.label(x)
def absent(*a,**kw):raise NotImplementedError('Adapter permits local CT only')
class Volume:
    def __init__(self,ct):
        assert ct.dtype==np.uint8 and ct.ndim==3
        self.ct=ct
        self.shape=ct.shape
    def read_region(self,origin,size):
        assert np.prod(size)<1.5e8
        v=np.zeros(size,dtype='u1')
        low=np.maximum(0,origin)
        high=np.minimum(self.shape,origin+size)
        if (high>low).all():
            box=lambda a,b:tuple(slice(i,j)for i,j in zip(a,b))
            v[box(low-origin,high-origin)]=self.ct[box(low,high)]
        return v
def part(name,dest=None,**kw):
    assert name not in sys.modules,name
    m=types.ModuleType(name)
    if dest is not None:m.__path__=[str(dest)]
    m.__dict__.update(kw)
    sys.modules[name]=m
    if '.' in name:
        p,k=name.rsplit('.',1)
        if p in sys.modules:setattr(sys.modules[p],k,m)
    return m
def register(D):
    pins=inspect(D)
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(D/'up/extra'))
    pkg='vesuvius.neural_tracing.tracers'
    part('vesuvius',D/'up/extra/vesuvius')
    part('vesuvius.neural_tracing',D/'up')
    part(pkg,D/'up')
    # Only the original dimension constant is needed from the training loader.
    code=ast.parse((D/'up/sheets/data/episodes.py').read_text(encoding='utf8'))
    dims=[ast.literal_eval(x.value)for x in code.body if isinstance(x,ast.Assign)and getattr(x.targets[0],'id','')=='FIBER_CODE_DIM']
    assert dims==[8]
    part(pkg+'.sheets.data.episodes',FIBER_CODE_DIM=dims[0],collate_fibers=absent)
    part(pkg+'.shared.crop_sampling.normalization',zscore_crops=zscore_crops)
    part(pkg+'.shared.hub',checkpoint_source=absent,hf_repo=absent,hub_folder=absent)
    part('vc_reader',D/'up/extra/vc_reader',tifxyz=None)
    part('vc_reader.reader',ZarrReader=Volume,open_zarr=lambda v,level,memory_cache:Volume(v) if level==0 else absent())
    part('vc_reader.geometry',label_components=labels)
    part('vc_reader.torch',sample_array=sample_array)
    from vesuvius.neural_tracing.tracers.sheets.tracing import inference as it
    from vesuvius.neural_tracing.tracers.sheets import config as c,model as m
    return it,c,m,pins
def load(D,device='cpu'):
    it,c,m,pins=register(D)
    path=D/'official.pt'
    with path.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==DOC['checkpoint']
    bundle=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    cfg=c.from_dict(bundle['config'],strict=False)
    net=m.build_model(cfg)
    state=bundle.get('ema')or bundle['model']
    m.load_model_state(net,state)
    net.eval().to(device)
    assert cfg.data.front_points==7 and cfg.data.volume_level==0 and cfg.data.voxel_size_um==9.6
    # Avoid deep copies of full volumes when the upstream inference routine
    # copies its argument. The array is read-only to the model.
    return it,cfg,net,pins,dict(ema=bool(bundle.get('ema')),updates=bundle.get('ema_updates'),weights=len(state),params=sum(t.numel()for t in net.parameters()),
        spacing=cfg.data.point_spacing,step=cfg.data.step,threshold=cfg.trace.confidence_threshold,segments=cfg.trace.spline_samples)
class CT(np.ndarray):
    def __deepcopy__(self,memo):return self
def predict(tab,volume,seed,direction,steps=8):
    it,cfg,net,_,info=tab
    cfg.data.volume=volume.view(CT)
    assert seed.shape==direction.shape==(7,3)
    rows,conf=it.trace(net,cfg,seed,direction,steps,next(net.parameters()).device,stop_on_disconnect=False)
    keep=it.connected_keep(conf,cfg.trace.confidence_threshold)
    assert np.isfinite(conf).all()and np.isfinite(rows).all()
    return rows,conf,keep
