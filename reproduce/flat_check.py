"""Compare VILLA's C++ normalization and a real U-Net against the portable 128-pixel adapter.

Pass the root of the verified VILLA checkout or the path to its Python 'vesuvius/src'.
The C++ reference binary is built from verify_norm.cpp against that checkout.
"""
from pathlib import Path
import os,sys,itertools,argparse,ast,hashlib,json,subprocess,typing
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import rc14
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
import transfer14,flat14
from io14 import sha,save,ensure
os.environ['HF_HUB_OFFLINE']='1'
def functions(root):
    refs={'inference_runtime.py':('480e78bfdcfdaa51fb5550004ae34a5244a6631a',
                    ['TargetModel','iter_mirror_axes','flip_spatial']),
          'infer.py':('30d7b8f6a7ed283eb13f8f5eccfc0aec0c964e6a',
                    ['compute_importance_map_2d','load_flat_inference_state','predict_with_mirror_tta',
                     'unflip_spatial_output_for_patch_axes','logits_to_probabilities','iter_probability_tiles'])}
    from vesuvius.ink_detection.models.input_padding import center_pad_input_depth
    env=dict(torch=torch,np=np,nn=nn,F=F,Path=Path,Mapping=typing.Mapping,itertools=itertools,
             center_pad_input_depth=center_pad_input_depth)
    for name,(expected,names)in refs.items():
        p=root/'vesuvius/ink_detection/inference'/name
        src=p.read_bytes().replace(b'\r\n',b'\n')
        ensure(hashlib.sha1(b'blob '+str(len(src)).encode()+b'\0'+src).hexdigest()==expected,'Expected VILLA adbc99a')
        selected=[n for n in ast.parse(src).body if getattr(n,'name',None)in names]
        ensure(len(selected)==len(names),'VILLA routine missing')
        # Retain the reference routines verbatim, avoiding imports of remote
        # storage and compiler services for this local in-memory comparison.
        module=ast.Module(body=[*ast.parse('from __future__ import annotations').body,*selected],type_ignores=[])
        exec(compile(module,str(p),'exec'),env)
    return env
def normalize(reference,samples):
    p=subprocess.run([str(reference.resolve())],input=np.stack(samples).tobytes(),
                     stdout=subprocess.PIPE,timeout=120,check=True)
    observed=np.frombuffer(p.stdout,'f4').reshape(-1,17,128,128)
    scores=np.stack([flat14.robust(x)for x in samples])
    ensure(observed.shape==scores.shape,'Wrong reference response')
    mx=float(np.max(abs(scores-observed)))
    ensure(mx<=1.e-6,'Difference in normalization')
    return dict(patches=len(samples),values=int(scores.size),different=int(np.sum(observed!=scores)),maximum=mx),observed
def samples(inputs):
    rng=np.random.default_rng(242223)
    size=(17,128,128)
    a=rng.integers(0,256,size,dtype='u1')
    b=np.zeros_like(a);b[:,:32,8:65]=a[:,:32,8:65]
    p=np.full(size,54,'u1');p[0,0,0]=255
    t=[a,b,p,np.zeros_like(a),np.full(size,111,'u1')]
    r=np.arange(np.prod(size),dtype='i4').reshape(size)
    for k in [.0099999,.01,.49999,.50,.98]:
        t.append(np.where(r<r.size*k,1,243).astype('u1'))
    for file in inputs:
        with np.load(file,allow_pickle=False)as v:
            u=v['ct']
            ensure(u.dtype=='u1'and u.shape==(21,384,384),'Expected a native 384-square depth-21 stack')
            q=np.where(v['valid'][None],u[2:-2],np.uint8(0))
        for y,x in [(0,0),(128,128),(256,256)]:t.append(q[:,y:y+128,x:x+128])
    return t
def prepared(root):
    root=root.resolve()
    if (root/'vesuvius/src').is_dir():root=root/'vesuvius/src'
    sys.path.insert(0,str(root))
    return functions(root)
def build(nets,root,device,env,key,expected):
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.checkpoint import select_inference_weights
    from vesuvius.ink_detection.models.model import make_model
    file=transfer14.model_path(root,key)
    ensure(sha(file)==expected,'Checkpoint hash')
    payload=torch.load(file,map_location='cpu',weights_only=True,mmap=True)
    cfg=InkConfig.from_mapping(payload['config'])
    ensure(cfg.data.mode=='flat'and cfg.data.normalization.mode=='robust_mad','Unexpected preprocessing')
    state,p=select_inference_weights(payload,source=file)
    model=make_model(cfg)
    status=env['load_flat_inference_state'](model,p)
    ensure(not status.missing_keys and not status.unexpected_keys and state=='model','Reference network differs')
    net=env['TargetModel'](model,input_pad_depth_to=cfg.model.input_pad_depth_to)
    return net.eval().to(device),state
@torch.inference_mode()
def compare(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    data=samples(a.tiles)
    report,t=normalize(a.reference,data)
    print('Normalization',report,flush=True)
    if a.only_normalization:return
    env=prepared(a.villa)
    weights=env['compute_importance_map_2d'](patch_size=(128,128),mode='hann').numpy()
    ensure(np.array_equal(flat14.hann(),weights),'Different blend weights')
    heads=transfer14.ensemble(a.models,a.device,legacy=a.finals)
    summary=dict(control=report,hann_identical=True,networks={},device=a.device,
       tiles=[sha(p)for p in a.tiles],compiled_reference=sha(a.reference))
    chosen=[0,1]+list(range(10,len(data)))
    p0=np.asarray(t[chosen])
    for k,engine in heads.items():
        seed,mode=build(heads,a.models,a.device,env,k,(transfer14.FINAL if a.finals else transfer14.SIGNED)[k])
        p=torch.from_numpy(p0).to(a.device)
        runs=[]
        for j in range(0,len(p),2):
            runs.append(env['predict_with_mirror_tta'](seed,p[j:j+2,None],tta_axes=(1,2),tta_batch_size=1)[:,0].cpu().numpy())
        ref=np.concatenate(runs)
        engine.mode='fp32'
        observed=flat14.batch({k:engine},[data for data in p0],True,2)
        diff=np.abs(ref-observed)
        got=dict(state=mode,n=int(diff.size),mean=float(diff.mean()),maximum=float(diff.max()),
          byte_different=int(((ref*255).astype('u1')!=(observed*255).astype('u1')).sum()),
          half_different=int(np.count_nonzero((ref>=.5)!=(observed>=.5))))
        if a.device=='cuda':
            engine.mode='fp16'
            fp=flat14.batch({k:engine},[data for data in p0],True,2)
            got.update(accelerated_max=float(abs(ref-fp).max()),accelerated_mean=float(abs(ref-fp).mean()),
                       accelerated_half_changes=int(np.count_nonzero((ref>=.5)!=(fp>=.5))))
        print(k,got,flush=True)
        summary['networks'][k]=got
        del seed
    ensure(not a.out.exists(),'Use a new check file')
    save(a.out,summary)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['villa','reference','models','out']:p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--tiles',type=Path,nargs='+',required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--finals',action='store_true')
    p.add_argument('--only-normalization',action='store_true')
    a=p.parse_args()
    compare(a)
if __name__=='__main__':main()
