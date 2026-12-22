"""Pinned AJ-INK1 512 native-pixel comparison, without extra mirror augmentation.
The two supplied layer orders are reported separately. Only the center 384² is scored.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,sys
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent),str(D)]
import rc14,flat14,torch,numpy as np
from io14 import sha,save,ensure
from faster import Engine
AJ='aj-ink1-B-15000'
DIGEST='d124a4c9a51d6227a42c727c0fb2a50df64af77add870ffbb60c1fe539cba40e'
def load(root,device):
    f=root/(AJ+'.pth')
    ensure(sha(f)==DIGEST,'Unexpected 512-pixel reference checkpoint')
    d=torch.load(f,map_location='cpu',mmap=True,weights_only=True)
    cfg=d['config']
    ensure(cfg['patch_size']==[17,512,512]and cfg['model_type']=='vesuvius_unet_3d_stem_2d'
        and cfg['image_normalization']=={'mode':'robust_mad','percentile_lower':1.,'percentile_upper':99.}
        and d['step']==14999,'Unrecognized model')
    w={k:v.to(device)for k,v in d['model'].items()if'all_modules'not in k}
    ensure(len(w)==264 and sum(a.numel()for a in w.values())==34546498,'Checkpoint structure')
    return Engine(SimpleNamespace(w=w,device=torch.device(device)),'fp16'if device=='cuda'else'fp32',2)
def inputs(raw):
    ensure(raw.shape==(21,512,512)and raw.dtype==np.uint8,'Need 512² native context at 21 layers')
    t=flat14.robust(raw[2:-2])
    return np.stack([t,t[::-1]])
@torch.inference_mode()
def detect(raw,v,engine):
    ensure(v.shape==(384,384)and v.dtype==bool,'Use the central evaluation mask')
    if not v.any():return np.zeros((2,384,384),'f4'),0
    t=inputs(raw)
    result=_predict(t,engine)[:,64:448,64:448].copy()
    ensure(np.isfinite(result).all()and result.min()>=0 and result.max()<=1,'Nonfinite ink score')
    result[:,~v]=0.
    return result,2
def _predict(t,engine):
    x=torch.from_numpy(t).to(engine.device)
    with torch.autocast('cuda',dtype=torch.float16,enabled=engine.mode=='fp16'):
        y=engine.net._logits(x)
    return y.float().cpu().numpy()
@torch.inference_mode()
def verify(a):
    import flat_check
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    env=flat_check.prepared(a.villa)
    engine=load(a.models,a.device)
    ref,source=flat_check.build({},a.models,a.device,env,AJ,DIGEST)
    log=[]
    for f in a.tiles:
        raw=np.zeros((21,512,512),'u1')
        with np.load(f,allow_pickle=False)as q:raw[:,64:448,64:448]=q['ct']
        t=inputs(raw)
        x=torch.from_numpy(t).to(a.device)
        p=env['predict_with_mirror_tta'](ref,x[:,None],tta_axes=(),tta_batch_size=1)[:,0].float().cpu().numpy()
        record=dict(input=sha(f),n=p.size)
        for mode in (['fp32','fp16']if a.device=='cuda'else['fp32']):
            engine.mode=mode
            y=_predict(t,engine)
            e=abs(y-p)
            record[mode]=dict(maximum=float(e.max()),mean=float(e.mean()),threshold=int(((p>=.5)!=(y>=.5)).sum()))
            ensure(e.max()<(1.e-4 if mode=='fp32'else .05),'Large difference')
        log.append(record)
        print(record,flush=True)
    ensure(not a.out.exists(),'Use a new output path')
    save(a.out,dict(checkpoint=DIGEST,source=source,checks=log))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['models','villa','out']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--tiles',type=Path,nargs='+',required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    verify(p.parse_args())
