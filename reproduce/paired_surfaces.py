"""Paired corrected ATLAS surfaces. Inference loads only CT, block receipts and four ordered marks.
The independent triangle intersections and coverage checks are performed after the predictions are sealed.
"""
from pathlib import Path
import sys,argparse,os,time,hashlib,zlib,collections,json,itertools
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import wide_replay as w
from wide_replay import np,torch,read,sha,require,lock
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import ct_contrast,seam_choice,fixed14
clock=time.perf_counter
BASE=w.BASE
KEYS=['PHerc'+q for q in '0125 0175A 0800 0826 1203 1218 1545 0846A 0846B'.split()]
ARMS=['RC11','RC12','RC13','Wide','Relay','RC14']
CUBE=np.indices((21,21,21)).transpose(1,2,3,0)[...,::-1]-10
def cut(root,r):
    volume=np.zeros((256,)*3,'u1')
    p=np.array(r['origin'])[::-1]
    used=0
    for item,digest in r['blocks'].items():
        xy=np.array([int(t)for t in item.split('/')])
        require(len(xy)==3 and np.all(xy>=0),'Bad block')
        f=root/'ct'/r['roll']/(item.replace('/','-')+'.z')
        raw=zlib.decompress(f.read_bytes())
        require(len(raw)==128**3 and hashlib.sha256(raw).hexdigest()==digest,'CT receipt mismatch')
        xyz=np.frombuffer(raw,'u1').reshape((128,)*3)
        start=128*xy
        a=np.maximum(start,p);b=np.minimum(start+128,p+256)
        require((a<b).all(),'Unexpected block')
        sl=lambda v:tuple(slice(i,j)for i,j in zip(a-v,b-v))
        volume[sl(p)]=xyz[sl(start)]
        used+=int(np.prod(b-a))
    require(used==256**3,'Missing CT in the common crop')
    return volume
def release_inputs(root,doc):
    require(list(sorted(doc))==sorted(KEYS),'Unexpected scroll list')
    ids=set()
    for k in KEYS:
        require(len(doc[k])==6,'Expected six sites per object')
        old=set()
        for r in doc[k]:
            require(set(r)=={'roll','id','origin','blocks','marks'},'Extra information in the input map')
            require(r['id']not in ids and r['roll']==k and not old.intersection(r['blocks']),'Repeated input')
            ids.add(r['id']);old.update(r['blocks'])
            marks=np.asarray(r['marks'])
            require(marks.shape==(6,4,3)and np.isfinite(marks).all(),'Incomplete marks')
            xyz=marks-np.array(r['origin'])
            require(xyz.min()>5 and xyz.max()<250,'Mark outside common scan')
    require(ids==set(range(54)),'Missing trial IDs')
    return doc
def install(a):
    from surface_context_net import load_weights
    from surface_context_data import planes
    import surface_context as v4
    import surface_spatial as v5
    common,delta=w.install(a)
    k=w.META['groups']['original31'][0]
    ct=w.reader(a,k,'volume')
    line=w.inputs(a,k)[0][1]
    b,n,s,t=common[0].inputs(ct,line,64)
    base=load_weights()
    fixed=v4.config()
    require(fixed.reflect,'Expected reflected Context settings')
    before=v4.predict_sections(base,s,t,reflect=True)
    model=base.to(a.device)
    def gpu_v4(net,slab,tracks,reflect):
        require(reflect,'Expected reflected Context settings')
        q=torch.from_numpy(planes(slab,tracks)).to(a.device)
        f,r=net(torch.cat([q,q.flip(-1)],0).contiguous(memory_format=torch.channels_last)).chunk(2,0)
        p=.5*(f[:,:3].softmax(1)+r[:,:3].softmax(1).flip(-1))
        links=.5*(f[:,3:].sigmoid()+r[:,3:].sigmoid().flip((1,-1)))
        return tuple(t.permute(2,0,3,1).contiguous().cpu().numpy()for t in [p,links])
    fn=gpu_v4 if a.device=='cuda'else v4.predict_sections
    after=fn(model,s,t,reflect=True)
    ctrl=[float(np.max(np.abs(x-y)))for x,y in zip(before,after)]
    require(max(ctrl)<1.e-4,'v4 GPU disagreement')
    system=dict(common=common,v4=v4,v5=v5,model=model,sections=fn)
    for arm in ARMS:trace(system,arm,ct,line)
    return system,dict(v4=ctrl,v5=delta)
def legacy(system,arm,ct,line):
    v4=system['v4'];v5=system['v5']
    b,n,slab,tracks=system['common'][0].inputs(ct,line,64)
    prior,seed,valid=v5.context_arrays(slab,tracks)
    cfg=v5.configuration()
    p=v5.potential(v5.fitted(),slab,tracks,cfg.ensemble)
    cfg4=v4.config()
    c,l=system['sections'](system['model'],slab,tracks,reflect=cfg4.reflect)
    c,l=c[...,10:-10,:],l[...,10:-10,:]
    if arm=='RC13':return v5.decode((p+c)*.5,prior,seed,valid,cfg)
    h=v5.decode(p,prior,seed,valid,cfg)
    g=v4.offsets(c,l,seed,valid,cfg4)
    q=v4.mesh_from_offsets(ct,b,n,h)
    v=v4.mesh_from_offsets(ct,b,n,g)
    both=np.isfinite(q+v).all(-1)
    conflict=both&(abs(h-g)>4)
    conflict[len(h)//2]=False
    def rays(x):
        good=np.all((x>=0)&(x<255),axis=-1)
        return nd.map_coordinates(ct,np.moveaxis(x[...,::-1],-1,0),order=1,output='u1',prefilter=False),good
    if arm=='RC12':
        vote=seam_choice.choose(rays,np.stack([q,v],2),both)
        return np.where(conflict&(vote>.4),g,h)
    require(arm=='RC11','Unexpected method')
    result=h.copy()
    for i,j in np.argwhere(conflict):
        points=np.array([q[i,j],v[i,j]])
        if points.min()<10 or points.max()>=245:continue
        data,ok=rays(points[:,None,None,None,:]+CUBE)
        if ok.all()and ct_contrast.choose(*[ct_contrast.measure(x)for x in data])==1:result[i,j]=g[i,j]
    return result
def trace(system,arm,ct,line):
    if arm in w.ARMS:return w.predict(arm,system['common'],ct,line)
    return legacy(system,arm,ct,line)
def config(a):
    core=['sheet.py','guidenet.py','rectify.py','tracking.py','fixed14.py','pairfield14.py','wide14.py','span14.py','wide-5200.npz','plain31/guide-16000.npz']
    return dict(inputs=sha(a.inputs),arms=ARMS,device=a.device,torch=str(torch.__version__),
       dependency={f.name:sha(f)for f in [Path(__file__),Path(w.__file__),D/'inputs.py',D/'ct_contrast.py',D/'seam_choice.py',*[BASE/'core14'/n for n in core]]},
       upstream=w.META['upstream_sha'],relay=w.SOURCES)
@torch.inference_mode()
def run(a,doc):
    require(a.relay is not None,'Use the pinned Relay checkout')
    manifest=config(a);lock(a.out/'config.json',manifest)
    tick=clock()
    system,ctrl=install(a)
    print('Ready',round(clock()-tick,3),ctrl,flush=True)
    receipts={}
    for ri,k in enumerate(KEYS):
        for arm in np.roll(ARMS,ri).tolist():
            if (a.out/'pause').exists():return
            dest=a.out/k/arm
            if not dest.exists():
                scratch=dest.with_name('.'+arm+'-'+str(time.time_ns()))
                scratch.mkdir(parents=True)
                records=[]
                if a.device=='cuda':torch.cuda.synchronize()
                start=clock()
                for r in doc[k]:
                    ct=cut(a.root,r)
                    for i,marks in enumerate(r['marks']):
                        line=np.array(marks,dtype=float)-r['origin']
                        h=trace(system,arm,ct,line)
                        if a.device=='cuda':torch.cuda.synchronize()
                        path=scratch/(str(r['id'])+'-'+str(i)+'.npy')
                        with path.open('xb')as f:np.save(f,h)
                        require(np.array_equal(h,np.load(path,allow_pickle=False),equal_nan=True),'Depth mismatch')
                        records.append(dict(id=r['id'],trace=i,hash=sha(path),t=clock()-start))
                lock(scratch/'timing.json',records)
                scratch.rename(dest)
                print(k,arm,len(records),round(records[-1]['t'],3),flush=True)
            logs=read(dest/'timing.json')
            require(len(logs)==36 and np.min(np.diff([0.]+[x['t']for x in logs]))>0,'Missing clock')
            for rec in logs:
                key=str(rec['id'])+'-'+str(rec['trace'])
                require(sha(dest/(key+'.npy'))==rec['hash'],'Altered predictions')
            receipts[k+'/'+arm]=sha(dest/'timing.json')
    require(manifest==config(a),'Changed comparison')
    lock(a.out/'sealed.json',dict(config=sha(a.out/'config.json'),traces=receipts,control=ctrl))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['run','grade'])
    for name in ['inputs','root','out','scroll-trace','cubes','relay','references']:
        p.add_argument('--'+name,type=Path,required=name not in ['relay','references','cubes'])
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a=p.parse_args()
    a.secondary=None;a.fetch=False
    require(__debug__ and (a.phase!='run'or a.cubes is not None),'Supply training sample for setup')
    w.setup(a)
    doc=release_inputs(a.root,read(a.inputs))
    if a.phase=='run':run(a,doc)
    else:
        from pair_grade import grade
        require(a.references is not None,'Supply --references for scoring only')
        grade(a,doc,sys.modules[__name__])
if __name__=='__main__':main()
