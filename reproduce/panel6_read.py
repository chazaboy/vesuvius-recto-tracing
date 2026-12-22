"""FP32 device adapter for the V4 variable-shape readout used by Ink Span."""
from pathlib import Path
import sys,argparse,ast
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent),str(D)]
import rc14,ink14,torch
from panel6_data import check,np,sha,save,module
def initialize():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
def engine(weights,device):
    file=ink14.checkpoints(weights,('v4',))['v4']
    net=ink14.Engine(ink14.Reader('v4',file,device),'fp32',1).net
    @torch.inference_mode()
    def apply(block,valid):
        """Use exactly one full-precision forward pass on the padded valid sample."""
        check(block.shape==valid.shape+(17,)and valid.dtype==bool,'Bad CT sampling support')
        out=np.zeros(valid.shape,np.float32)
        if not valid.any():return out
        x=block[valid].astype(float)
        x=np.clip(x,*np.percentile(x,[1,99]))
        med=np.median(x)
        mad=np.median(np.abs(x-med))
        if mad<=0:return out
        y=np.zeros(block.shape,np.float32)
        y[valid]=(x-med)/(1.4826*mad)
        h,w=valid.shape
        y=np.pad(y,((0,-h%32),(0,-w%32),(0,0)))
        t=torch.from_numpy(np.ascontiguousarray(y.transpose(2,0,1)))[None].to(device)
        p=net._logits(t)[0].cpu().numpy()
        check(p.shape==y.shape[:2] and np.isfinite(p).all(),'Nonfinite V4 map')
        out[valid]=p[:h,:w][valid]
        return out
    return apply
def upstream(layers,villa,weights):
    """Compare to unedited nested apply() and the pinned VILLA CPU TargetModel."""
    import flat_check
    env=flat_check.prepared(villa)
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model
    code=layers.ink_reread
    f=ink14.checkpoints(weights,('v4',))['v4']
    check(sha(f)==code.DIGEST,'Incorrect V4 checkpoint')
    obj=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
    cfg=InkConfig.from_mapping({k:v for k,v in obj['config'].items()if k!='loss'})
    m=make_model(cfg)
    m.load_state_dict(obj['model'],strict=True)
    env['model']=env['TargetModel'](m.eval(),input_pad_depth_to=getattr(cfg.model,'input_pad_depth_to',None)).eval()
    path=Path(code.__file__)
    tree=ast.parse(path.read_bytes())
    body=next(q.body for q in tree.body if isinstance(q,ast.FunctionDef)and q.name=='v4')
    tree.body=[u for u in body if isinstance(u,ast.FunctionDef)and u.name=='apply']
    check(len(tree.body)==1,'Expected a single inference routine')
    exec(compile(tree,str(path),'exec'),env)
    return env['apply']
def verify(a):
    initialize()
    mods=module(a.layers)
    ref=upstream(mods,a.villa,a.weights)
    trial=engine(a.weights,a.device)
    checks=[]
    for i,f in enumerate(a.tiles):
        with np.load(f,allow_pickle=False)as raw:t=raw['ct'].copy()
        check(t.shape==(21,384,384)and t.dtype==np.uint8,'Expected native 21-plane CT')
        h,w=[(384,384),(197,321),(317,302)][i%3]
        x=t[2:20,:h,:w].transpose(1,2,0)
        yy,xx=np.indices((h,w))
        valid=(x!=0).any(-1)&((xx-w*.47)**2+(yy-h*.59)**2>29**2)&(xx+yy>24)
        check(valid.any(),'No data')
        for label,u,v in [('f',x[...,1:],valid),('r',x[:,::-1,16::-1],valid[:,::-1])]:
            p=ref(u,v)
            q=trial(u,v)
            e=np.abs(p-q)[v]
            result=dict(tile=sha(f),order=label,shape=[h,w],n=int(v.sum()),maximum=float(e.max()),
                        mean=float(e.mean()),flips=int(((p>=.5)!=(q>=.5)).sum()))
            check(e.max()<1.e-4 and not q[~v].any(),'Unexpected V4 deviation')
            print(result,flush=True)
            checks.append(result)
    for v in [np.zeros((39,42),bool),np.ones((39,42),bool)]:
        x=np.full((*v.shape,17),128,np.uint8)
        check(not ref(x,v).any()and not trial(x,v).any(),'Empty and uniform tiles must be blank')
    check(not a.out.exists(),'Choose new output')
    save(a.out,dict(device=a.device,weights=mods.ink_reread.DIGEST,code=sha(Path(__file__)),upstream=mods.version,checks=checks))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('weights','villa','layers','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tiles',type=Path,nargs='+',required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    verify(p.parse_args())
