"""Development on eight separate volume regions. Compatible with the original 31-label fit."""
from pathlib import Path
import time,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import wide_replay as w
import axiswide_fit as fit
from axiswide_fit import ax,torch,np,lasagna14,require,base,lock,read,sha,guidenet

def checks():
    # Test known alignment and exact invariance to negating an axis. The signed contrast
    # changes sign under reversal of the two depth flanks. Presence must not change.
    frame=torch.zeros((1,6,9,11,145))
    frame[:,0,:,:,:72]=1
    frame[:,1,:,:,72:]=1
    z=torch.zeros((1,2,11))
    t=ax.project(frame,z)
    y=ax.project(frame.flip(4),z).flip(4)
    require(torch.allclose(t[:,0],y[:,0]) and torch.allclose(t[:,1],-y[:,1],atol=2.e-6),'Reverse mismatch')
    require(t[:,1,:,:,:65].max()<-.6 and t[:,1,:,:,75:].min()>.6,'Axial sign error')
    points=torch.tensor([[0.,0.,0.],[1.,2.,3.],[255.,255.,255.],[-1.,0.,0.]])
    q=points.reshape(1,1,1,4,3).expand(2,9,11,4,3)
    q=q.repeat(1,1,1,37,1)[:,:,:,:145]
    # A small side length is sufficient for an independent index test on x,y.
    # The real 128 rows are used along z. Repeating the coordinate planes saves RAM.
    bank=torch.zeros((1,6,256,1,1));bank[:,0,:128]=.25;bank[:,1,128:]=.75
    r=ax.features(bank.expand(1,6,256,128,128),q,z.expand(2,2,11),torch.arange(2))
    require(torch.allclose(r[:,0,4,4,:4],torch.tensor([[.25,.25,.25,0],[.75,.75,.75,0]]),atol=2.e-5),'Block leakage or bad coordinates')
    v=torch.randn(2,3,17,21,145)
    a=ax.assemble(v,ax.expand(t.expand(2,2,9,11,145)),'presence')
    b=ax.assemble(v,ax.expand(t.expand(2,2,9,11,145)),'axis')
    require(torch.allclose(a[:,1]+a[:,2],b[:,1]+b[:,2]),'Total mass changed')
    print('Guide signs, constant fiber mass, missing CT and neighboring block independence passed.',flush=True)
@torch.inference_mode()
def study(a):
    checks()
    if a.phase=='test':return
    a.secondary=None;a.device='cuda';w.setup(a)
    names=sorted(k for k in w.META['groups']['validation']if k.startswith('10192_'))
    require(len(names)==8 and not set(names)&set(sum(w.panels().values(),[])),'Dev overlap')
    path=a.out/'train/axis-6400.npz'
    model=guidenet.load(path,'cuda')
    provider=lasagna14.initialize(a.villa,a.sd2,'cuda')
    chunks=[];merged={k:np.zeros((2,4),int)for k in ax.VARIANTS}
    for k in names:
        ct=w.reader(a,k,'volume')
        data,t=fit.single(a.out/'features',k,ct,provider)
        bank=ax.unpack(torch.as_tensor(data,device='cuda'))[None]
        labels=w.reader(a,k,'mask')
        counts={key:np.zeros((2,4),int)for key in ax.VARIANTS}
        times=dict.fromkeys(ax.VARIANTS,0.)
        marks=w.inputs(a,k)
        if a.probe:marks=marks[:6]
        for j,(sheet,rail)in enumerate(marks):
            b,n=w.fixed14.plane(ct,rail)
            if j==0:
                ref,v=w.sg.seed_grid(ct,rail,64,2)
                require(np.array_equal(ref,b)and np.array_equal(v,n),'Incorrect lattice')
            ok,far=w.eval_mask(labels,sheet,b,n)
            for mode in np.roll(ax.VARIANTS,j).tolist():
                tic=time.perf_counter()
                h,p=ax.predict(ct,b,n,rail,model,bank,mode,True)
                times[mode]+=time.perf_counter()-tic
                if j==0:
                    h0,p0=ax.predict(ct,b,n,rail,model,bank,mode)
                    require(np.array_equal(h0,h,equal_nan=True)and np.array_equal(p,p0),'CPU sampler')
                codes=w.codes(ct,labels,sheet,b,n,h)
                counts[mode]+=np.stack([np.bincount(codes[v],minlength=4)for v in [ok,far]])
        chunks.append(dict(key=k,traces=len(marks),results={n:v.tolist()for n,v in counts.items()},time=times,sd2=t))
        for name,r in counts.items():merged[name]+=r
        print(k,len(marks),round(t,2),[r[1,:2].tolist()for r in merged.values()],flush=True)
        if (a.out/'pause').exists():return
    rec=dict(data=chunks,model=sha(path),code=sha(Path(ax.__file__)),study=sha(Path(__file__)),
       totals={k:v.tolist()for k,v in merged.items()},features=lasagna14.WEIGHT)
    lock(a.out/('probe-dev.json'if a.probe else'development.json'),rec)
if __name__=='__main__':checks()
