"""Solvers with identical four input positions on native CT. None can open the references."""
import sys,time,hashlib
from types import SimpleNamespace
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from inputs import require,sha,np,BASE,locate
import torch
import turn_replay as mounting
import panel6_clock as slope
import recto_action as rc,curved14,march14,bent14,crossed14,geometry14
import io14

ARMS=['Arc','Mounted','Slope','Bent']
def sync(device):
    if device=='cuda':torch.cuda.synchronize()
def load_v5(a):
    _,grower=locate(a.scroll_trace)
    import surface_context_data as features
    import surface_spatial as upstream
    import surface_spatial_net as decoder
    import cv2
    cv2.setNumThreads(1)
    ref=upstream.fitted()
    cfg=upstream.configuration()
    fixed=SimpleNamespace(v5=upstream,grow=grower.grow,cfg=cfg,features=features)
    mounting.s=fixed
    ctl=[]
    # Use the three upstream views in a single GPU batch. Test against its published CPU path.
    if a.device=='cuda':
        import copy
        model=copy.deepcopy(ref).to('cuda')
        def fast(net,slab,tracks,ensemble):
            require(ensemble==3,'V5 ensemble')
            x=torch.from_numpy(features.planes(slab,tracks))[None].to('cuda')
            p,q,r=net(torch.cat([x,x.flip(-1),decoder.reflect_columns(x)]))[:,:,:3].softmax(2)
            out=(p+q.flip(-1)+r.flip(0))/3
            return out[:,:,:,10:-10].permute(2,0,3,1).contiguous().cpu().numpy()
        source=SimpleNamespace(decode=upstream.decode,context_arrays=upstream.context_arrays,potential=fast)
        alt=SimpleNamespace(v5=source,grow=grower.grow,cfg=cfg,features=features)
        rng=np.random.default_rng(2758)
        for line in [25,73,185]:
            x=rng.integers(7,188,size=(49,2*line-1,69),dtype='u1')
            z=np.zeros((2,line),'f4');z[0,::8]=1
            mounting.s=fixed
            slow=mounting.Mounted(ref).offset_adapter(x,z)[0]
            mounting.s=alt
            quick=mounting.Mounted(model).offset_adapter(x,z)[0]
            ctl.append(float(abs(quick-slow).max()))
            require(ctl[-1]<.01,'Mounted v5 GPU differs from reference execution')
    else:model=ref
    return mounting.Mounted(model),ctl
def install(a):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    loaded,errors=load_v5(a)
    models=dict(Bent=bent14.LocalModel(rc.load(a.device)),Arc=geometry14.geometry_model(a.device),
                Mounted=loaded,Slope=slope.data.module(a.layers))
    return models,errors
def registration(a):
    files=[Path(__file__),D/'panel6_commit.json',D/'cubes.json',BASE/'core14/native-guide/guide-16000.npz',rc.MODEL]
    files+=[Path(m.__file__)for m in (rc,rc.net,bent14,curved14,march14,march14.core,crossed14,
           geometry14,mounting,slope,slope.data,io14)]
    return dict(arms=ARMS,source={f.name:sha(f)for f in files},device=a.device,half=False,
                torch=str(torch.__version__),numpy=str(np.__version__),jobs=3)
def solution(ct,marks,models,arm,width):
    """Input and output in crop-local XYZ. Only the Slope library expects ZYX."""
    require(marks.shape==(4,3)and ct.shape in [(256,)*3,(384,)*3,(448,)*3]and ct.dtype==np.uint8,'Invalid region')
    model=models[arm]
    if arm=='Slope':
        origins=(np.asarray(list(np.ndindex(2,2,2)),int)*(ct.shape[0]-256) if ct.shape[0]>256 else np.array([[0,0,0]]))
        cubes=[np.ascontiguousarray(ct[tuple(slice(i,i+256)for i in o)])for o in origins]
        obj,g,info=slope.solve(model,None,origins,cubes,np.ascontiguousarray(marks[:,::-1]),'slope',3)
        uv=model.ink_tie.chart(obj,marks[:,::-1])[1]
        center=uv.mean(0)
        g=g[...,::-1].astype(float)
        mask,quality=crossed14.flags(g,np.zeros(g.shape[:2],bool))
        log=dict(mode='published',quality=quality,valid=quality['points'],flagged=quality['warn'],
                 slope=info,tiles=len(cubes),center=center.tolist())
    else:
        solver=curved14.run if arm=='Bent'else march14.run
        g,mask,log,second=crossed14.build(ct,marks,solver,model,width,half=False)
        log['center']=(np.asarray(g.shape[:2])//2).tolist()
    inside=((g>=0.)&(g<np.asarray(ct.shape[::-1])-1.)).all(-1)
    g[~inside]=np.nan
    log['inside']=int(inside.sum())
    return g,mask&inside,log
def answer(ct,marks,models,arm,width):
    # Upstream rejection is a failure to produce a mesh. Other unexpected errors must surface.
    try:
        return solution(ct,marks,models,arm,width)
    except ValueError as e:
        if not isinstance(e,slope.Rejected)and str(e)not in ['No initial strip','No CT support','No local samples',
            'Incomplete CT at a guide','No supported surface','Invalid marks']:raise
        return np.full((3,3,3),np.nan),np.zeros((3,3),bool),dict(mode='failure',valid=0,inside=0,flagged=0,failure=str(e))
def persist(g,f,log,folder,origin,pitch,roll,scan,arm,marks):
    meta=dict(volume=scan[:14],coordinates=dict(volume_uuid=scan[:14],scale_factor=1.))
    report=dict(solver=arm,scroll=roll,scan=scan,clicks=(marks+origin).tolist(),trace=log,
                warning='Manual review is required. A return path does not certify sheet identity.')
    io14.write_mesh(folder,g+origin,2.,report,um=pitch,flags=f,source_meta=meta)
    q,ok,spacing,record=io14.read_mesh(folder)
    require(spacing==2. and np.array_equal(ok,np.isfinite(g).all(-1))and
            np.array_equal(q[ok],(g[ok]+origin).astype('f4')),'TIFXYZ changed at export')
    from PIL import Image
    flags=np.asarray(Image.open(folder/'check.png'))>0
    require(np.array_equal(flags,f),'Warnings changed at export')
    q=q.astype('f8')-origin
    q[~ok]=np.nan
    return q,flags
