"""Paired 2nd-site experiment. Only marks and raw, verified CT during tracing or editing."""
from pathlib import Path
from time import perf_counter as now
import sys,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import paired_surfaces as base
from paired_surfaces import w,np,require,read,sha,lock,torch,KEYS
import io14,axiswide14 as axis,recto_action as recto,lasagna14
ARMS=['RC11','RC12','RC13','Wide','Relay','First','Plain','Mass','Axis','RC14','Native']
RULE={'RC14':'Recto','Axis':'Axis','Mass':'Mass','Plain':'Plain'}
REVISE=ARMS[:6]
def config(a):
    docs=[Path(__file__),D/'replica_edits.py',D/'replica_grade.py',
          *[Path(m.__file__)for m in (io14,axis,recto,recto.net,recto.revise14,recto.review14,lasagna14)],
          recto.MODEL,recto.CTRL,D/'pair_grade.py',D/'revision_grade.py']
    return dict(baselines=base.config(a),methods=ARMS,budget=60,sd2=lasagna14.WEIGHT,
        villa=lasagna14.SOURCES,replication={p.name:sha(p)for p in docs})
def sync(a):
    if a.device=='cuda':torch.cuda.synchronize()
def field(ct,systems,key):
    if key not in ('Axis','Mass'):return None
    return axis.field(ct,systems['provider'])[None]
def solve(s,key,ct,line,extra=None):
    if key in RULE:
        return recto.decode(ct,line,s[key],RULE[key],extra)[2]
    if key=='Native':
        rel=s['common'][0]
        _,_,slab,tracks=rel.inputs(ct,line,24)
        return rel.existing(slab,tracks)[0]
    return base.trace(s,'RC14'if key=='First'else key,ct,line)
def setup(a):
    t=now();s,errs=base.install(a)
    for method in ['RC14','Plain']:s[method]=recto.load(a.device,RULE[method])
    s['Mass']=s['Axis']=s['RC14']
    s['provider']=lasagna14.initialize(a.villa,a.sd2,a.device)
    k=w.META['groups']['original31'][0]
    ct=w.reader(a,k,'volume').copy()
    line=w.inputs(a,k)[0][1]
    extra=field(ct,s,'Mass')
    b,n=w.sg.seed_grid(ct,line,64,2)
    y,r=recto.fixed14.plane(ct,line)
    require(np.array_equal(b,y)and np.array_equal(n,r),'Rays differ')
    for key in list(RULE)+['Native']:
        h=solve(s,key,ct,line,extra if key in ('Mass','Axis')else None)
        if key=='Native':
            require(h.shape==b[20:-20].shape[:2],'Native v5 chart dimensions')
            small,normal=w.sg.seed_grid(ct,line,24,2)
            require(np.array_equal(small,b[20:-20])and np.array_equal(n,normal),'Native v5 rays differ')
        else:
            clicks=np.min(np.linalg.norm(b[32,:,None]-line[None],axis=-1),axis=-1)<1.e-5
            require(h.shape==b.shape[:2]and clicks.sum()==4 and np.isfinite(h[32]).all()
                    and np.max(abs(h[32,clicks]))<1.e-6,'Click positions')
            m,r=recto.RULES[RULE[key]]
            alt=recto.net.predict(ct,b,n,line,s[key],m,extra if key in ('Mass','Axis')else None,r)[0]
            require(np.array_equal(alt,h,equal_nan=True),'Depth estimates differ from packaged implementation')
    sync(a)
    print('Shared startup',round(now()-t,2),errs,flush=True)
    return s,errs
def clock(a,k,rows,key,s,path):
    tmp=io14.outdir(path)
    sync(a)
    t=now()
    items=[]
    for r in rows:
        ct=base.cut(a.root,r)
        t0=now()
        z=field(ct,s,key)
        sync(a)
        extra=now()-t0
        for j,marks in enumerate(r['marks']):
            line=np.array(marks)-r['origin']
            out=solve(s,key,ct,line,z)
            sync(a)
            cols=1+int(np.ceil(np.linalg.norm(np.diff(line,axis=0),axis=1)*.5).sum())
            require(out.shape==((25 if key=='Native'else 65),cols)and np.isfinite(out).any(),'Empty or misaligned output')
            f=tmp/(str(r['id'])+'-'+str(j)+'.npy')
            with f.open('xb')as stream:np.save(stream,out)
            require(np.array_equal(out,np.load(f,allow_pickle=False),equal_nan=True),'Depth readback')
            items.append(dict(id=r['id'],trace=j,hash=sha(f),features=extra if j==0 else 0.,t=now()-t))
    lock(tmp/'timing.json',items)
    io14.commit(tmp,path)
def record(root,key,rows,seal=None):
    k=rows[0]['roll']
    src=root/k/key
    f=src/'timing.json'
    if seal is not None:require(sha(f)==seal['traces'][k+'/'+key],'Unsealed timings')
    data=read(f)
    require([(t['id'],t['trace'])for t in data]==[(r['id'],j)for r in rows for j in range(6)]and
            np.min(np.diff([0.]+[t['t']for t in data]))>0,'Clock schedule')
    for t in data:
        p=src/(str(t['id'])+'-'+str(t['trace'])+'.npy')
        require(sha(p)==t['hash'],'Changed depth map')
    return data
def depth(root,r,j,key,spec):
    p=root/r['roll']/key/(str(r['id'])+'-'+str(j)+'.npy')
    require(sha(p)==spec['hash'] and (spec['id'],spec['trace'])==(r['id'],j),'Wrong output order')
    return np.load(p,allow_pickle=False)
def check_config(a):
    x=a.root/'geometry'
    seal=read(x/'sealed.json')
    require(sha(x/'config.json')==seal['config'] and read(x/'config.json')==config(a),'Prediction configuration changed')
    require(set(seal['traces'])=={k+'/'+m for k in KEYS for m in ARMS},'Missing measurements')
    return seal
@torch.inference_mode()
def run(a,doc):
    root=a.root/'geometry'
    cfg=config(a)
    if a.phase!='probe':lock(root/'config.json',cfg)
    s,ctrl=setup(a)
    if a.phase=='probe':return
    logs={}
    for i,k in enumerate(KEYS):
        for key in np.roll(ARMS,i).tolist():
            if (root/'pause').exists():return
            p=root/k/key
            if not p.exists():clock(a,k,doc[k],key,s,p)
            data=record(root,key,doc[k])
            logs[k+'/'+key]=sha(p/'timing.json')
            print(k,key,round(data[-1]['t'],3),sum(t['t']<=60 for t in data),flush=True)
    require(cfg==config(a),'Geometry source changed')
    lock(root/'sealed.json',dict(config=sha(root/'config.json'),traces=logs,control=ctrl))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['probe','run','edits','grade'])
    for name in ['root','scroll-trace','cubes','relay','villa','sd2']:p.add_argument('--'+name,type=Path,required=name in ('root','scroll-trace'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    a.secondary=None;a.fetch=False;a.inputs=a.root/'crops.json'
    require(__debug__,'Use Python without -O')
    w.setup(a)
    doc=base.release_inputs(a.root,read(a.inputs))
    if a.phase=='edits':
        from replica_edits import edit
        edit(a,doc)
    elif a.phase=='grade':
        from replica_grade import score
        score(a,doc)
    else:run(a,doc)
if __name__=='__main__':main()
