"""Optional offline VILLA Lasagna SD2 provider. Verifies sources and weights before loading."""
import json,hashlib,types,sys,importlib.util
from pathlib import Path
import numpy as np
import torch
from io14 import ensure,sha
MANIFEST=Path(__file__).resolve().parents[1]/'reproduce/axis_inputs.json'
MANIFEST_HASH='fb6e316a3819e10855699ed05b2dba59c524676077d84c08da5141777b85db74'
WEIGHT='2528a46e38844c06e591084f1dc1af9442ccb45a17aae9b2a68441e6028bbdd6'
SOURCES='066e192acc50915847102196209f1b9a5c7d4d71'
def inventory():
    ensure(sha(MANIFEST)==MANIFEST_HASH,'Lasagna source manifest changed')
    return json.loads(MANIFEST.read_bytes())
def verify(villa,sd2):
    ensure(villa and sd2,'Supply --villa and --sd2 for independent fiber measurements')
    root=Path(villa)
    for name,(n,h)in inventory().items():
        f=root/name
        ensure(f.is_file()and f.stat().st_size==n and sha(f)==h,'Check trusted source '+name)
    ensure(sha(sd2)==WEIGHT,'Unexpected SD2 file')
def modules(root):
    # Explicitly load only the five hashed Python files. No other project
    # initializer or extensions are required. Restore the original import state.
    original={name:v for name,v in sys.modules.items()if name=='vesuvius'or name.startswith('vesuvius.')}
    try:
        for name in original:del sys.modules[name]
        for n in ('vesuvius','vesuvius.models','vesuvius.models.utilities','vesuvius.neural_tracing',
                  'vesuvius.neural_tracing.nets','vesuvius.neural_tracing.fiber_trace','vesuvius.neural_tracing.fiber_trace_3d'):
            m=types.ModuleType(n);m.__path__=[]
            sys.modules[n]=m
            if '.'in n:
                parent,child=n.rsplit('.',1);setattr(sys.modules[parent],child,m)
        table=inventory()
        for filename in ('utils','output_lattice','vesuvius_unet3d','model','direction'):
            rel=next(p for p in table if Path(p).stem==filename)
            n=rel[len('vesuvius/src/'):-3].replace('/','.')
            path=Path(root)/rel
            raw=path.read_bytes()
            ensure(hashlib.sha256(raw).hexdigest()==table[rel][1],'Source changed during loading')
            spec=importlib.util.spec_from_file_location(n,path)
            m=importlib.util.module_from_spec(spec);sys.modules[n]=m
            parent,child=n.rsplit('.',1);setattr(sys.modules[parent],child,m)
            exec(compile(raw,str(path),'exec'),m.__dict__)
        from vesuvius.neural_tracing.nets.vesuvius_unet3d import Vesuvius3dUnetModel
        from vesuvius.neural_tracing.fiber_trace.model import _derive_unet_strides,_derive_features_per_stage
        from vesuvius.neural_tracing.fiber_trace_3d.direction import decode_lasagna_direction_3x2_analytic as decode
        return Vesuvius3dUnetModel,_derive_unet_strides,_derive_features_per_stage,decode
    finally:
        for name in list(sys.modules):
            if name=='vesuvius'or name.startswith('vesuvius.'):del sys.modules[name]
        sys.modules.update(original)
def initialize(villa,sd2,device='cpu'):
    verify(villa,sd2)
    Vesuvius3dUnetModel,_derive_unet_strides,_derive_features_per_stage,decode=modules(villa)
    bundle=torch.load(sd2,map_location='cpu',weights_only=True,mmap=True)
    v=bundle['config'];q=v['model_3d']
    features=_derive_features_per_stage(q)
    ensure(tuple(v['patch_shape_zyx'])==(128,128,128) and v['image_normalization']=='zscore','Unexpected normalization')
    ensure(q['input_channels']==1 and q['output_channels']==7 and not q['conditioned_decoder_enabled'],'Unsupported backbone')
    strides=_derive_unet_strides(features,q,v['patch_shape_zyx'])
    config=dict(features_per_stage=list(features),strides=[list(r) for r in strides],
        time_emb_dim=0,squeeze_excitation=q['squeeze_excitation'],decoder_upsample_mode=q['decoder_upsample_mode'],
        keep_inactive_deep_supervision_layers=False,normalization=q['normalization'],output_stride=1)
    with torch.device('meta'):
        net=Vesuvius3dUnetModel(1,7,{'model_config':config})
    state={k.removeprefix('net.'):v for k,v in bundle['model'].items()}
    net.load_state_dict(state,strict=True,assign=True)
    net.to(device).eval()
    return net,decode

def infer(net,block):
    assert block.dtype==np.uint8 and block.shape==(128,128,128)
    device=next(net.parameters()).device
    v=block.astype('f4');v-=v.mean(dtype='f8');v/=max(1.e-6,v.std(dtype='f8'))
    x=torch.from_numpy(v)[None,None].to(device)
    with torch.inference_mode(),torch.autocast('cuda',enabled=(device.type=='cuda'),dtype=torch.bfloat16):
        y=net(x).float().sigmoid()[0]
    assert y.shape==(7,128,128,128) and torch.isfinite(y).all()
    return y.cpu().numpy()

def correct(ct,grid,provider,variant):
    import axial14,normalpath14
    if variant=='density':
        z=normalpath14.density(ct,grid)
    else:
        net,decode=provider
        z=axial14.profile(ct,grid,lambda v:infer(net,v),decode)
    fitted,scale=normalpath14.optimize(grid,z,variant)
    return fitted,dict(scale=scale,support_fraction=float(z['valid'].mean()),samples=int(z['valid'].sum()))
