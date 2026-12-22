"""Wide fixed-ray comparison of a frozen RC14 guide, Scroll Trace v5 and Scroll Layers Relay."""
from pathlib import Path
import sys,os,types,time,json,hashlib,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from inputs import require,locate,cube,check,BASE,META,np,sha
import torch,wide14,guidenet,fixed14
CLOCK=time.perf_counter
SOURCES={'relay.py':'6c67c1c875a17272e2fccdc08c43f5cd34bcee7e4c79e77825cff8070296f3b4',
         'relay_spatial.py':'2361b0cd4dff1f635f6e95c7564f0cda7826d65ecb2d43674ae18e4df5013360'}
ARMS=['Wide','Relay','RC14']
def encoded(d):
    return json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':')).encode('utf8')
def read(p):return json.loads(p.read_bytes())
def lock(p,r):
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb')as f:f.write(encoded(r))
    require(p.read_bytes()==encoded(r),'A source, input or output changed at '+p.name)
def panels():
    data=check()
    validation=data['validation']
    study=dict(original=data['test'],additional=sorted(k for k in (data['added20']+validation)if not k.startswith('10192_')))
    require([len(t)for t in study.values()]==[13,19],'Study split changed')
    require(not set(sum(study.values(),[]))&set(data['original31']),'Fit overlap')
    return study
def prior(k):return k in META['groups']['added20']
def reader(a,k,kind):
    return cube(a.secondary if a.secondary and k in META['groups']['test']else a.cubes,k,kind,a.fetch)
def setup(a):
    global panel,sg
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    panel,sg=locate(a.scroll_trace)
    import cv2
    cv2.setNumThreads(1)
def inputs(a,k):
    return list(panel.guides(reader(a,k,'mask')))
def prepare(a,names):
    for k in names:
        ct=reader(a,k,'volume')
        rails=np.stack([r for _,r in inputs(a,k)])
        for line in rails:
            b,u=fixed14.plane(ct,line)
            g,v=sg.seed_grid(ct,line,64,2)
            require(np.array_equal(b,g)and np.array_equal(u,v),'Nonidentical guide rays')
        p=a.out/'marks'/(k+'.npy')
        p.parent.mkdir(exist_ok=True,parents=True)
        if not p.exists():
            with p.open('xb')as f:np.save(f,rails)
        require(np.array_equal(np.load(p,allow_pickle=False),rails),'Inconsistent marks')
        print(k,len(rails),flush=True)
def eval_mask(labels,sheet,g,n):
    off=np.abs(np.arange(len(g))-len(g)//2)[:,None]
    p=g[...,None,:]+np.arange(-64,65)[:,None]*n
    ok=(panel.labels_at(labels,p)==sheet).any(-1)&(off>0)
    return ok,ok&(off>12)
def codes(ct,labels,sheet,g,n,h):
    from surface_context import mesh_from_offsets
    xyz=mesh_from_offsets(ct,g,n,h)
    got=panel.labels_at(labels,xyz)
    return np.select([got==sheet,got>0,got==0],[0,1,2],default=3).astype('u1')
def load_relay(folder,extra=None):
    src=folder/'recto/winding'
    # Verify and load only the named source files. No arbitrary package initialization.
    import importlib.util
    lib=types.ModuleType('relay_source')
    lib.__path__=[]
    sys.modules['relay_source']=lib
    for f,h in {**SOURCES,**(extra or {})}.items():
        file=src/f
        require(hashlib.sha256(file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,'Expected pinned Scroll Layers files with LF/CRLF')
        name='relay_source.'+file.stem
        spec=importlib.util.spec_from_file_location(name,file)
        mod=importlib.util.module_from_spec(spec)
        sys.modules[name]=mod
        spec.loader.exec_module(mod)
    return mod
def install(a):
    import surface_spatial as src
    from surface_context_data import planes
    from surface_spatial_net import reflect_columns
    rel=load_relay(a.relay)
    ref=src.fitted()
    cfg=src.configuration()
    sample=META['groups']['original31'][0]
    ct=reader(a,sample,'volume')
    rail=inputs(a,sample)[0][1]
    data=[]
    for w in [24,64]:
        b,n,slab,tracks=rel.inputs(ct,rail,w)
        h,p=rel.existing(slab,tracks)
        data.append((slab,tracks,h,p))
    net=ref.to(a.device)
    src.fitted=lambda:net
    if a.device=='cuda':
        def gpu(model,slab,tracks,ensemble):
            require(ensemble==3,'Pinned v5 uses three orientations')
            x=torch.from_numpy(planes(slab,tracks))[None].to('cuda')
            p,q,r=model(torch.cat([x,x.flip(-1),reflect_columns(x)],0))[:,:,:3].softmax(2)
            pr=(p+q.flip(-1)+r.flip(0))/3
            return pr[:,:,:,10:-10].permute(2,0,3,1).contiguous().cpu().numpy()
        src.potential=gpu
    errors=[]
    for slab,tracks,h,p in data:
        y,q=rel.existing(slab,tracks)
        require(np.allclose(p,q,rtol=0,atol=1.e-4)and np.allclose(h,y,rtol=0,atol=.01,equal_nan=True),'CPU control mismatch')
        errors.append([float(np.nanmax(abs(h-y))),float(np.max(abs(p-q)))])
    model=guidenet.load(BASE/'core14/plain31/guide-16000.npz',a.device)
    models=rel,model,guidenet.load(BASE/'core14/wide-5200.npz',a.device)
    for method in ARMS:predict(method,models,ct,rail)
    return models,errors
def predict(method,models,ct,rail):
    rel,model,second=models
    if method=='Wide':
        b,n,s,t=rel.inputs(ct,rail,64)
        return rel.existing(s,t)[0]
    if method=='Relay':
        _,_,s,t=rel.inputs(ct,rail,24)
        h=rel.existing(s,t)[0]
        b,n=sg.seed_grid(ct,rail,64,2)
        return rel.extend(ct,b,n,h)
    if method!='RC14':raise ValueError('Unknown method')
    b,n=fixed14.plane(ct,rail)
    return fixed14.propose(ct,b,n,rail,model,second)[0]
def config(a,names):
    src=['wide14.py','span14.py','fixed14.py','wide-5200.npz','plain31/guide-16000.npz','guidenet.py','tracking.py','sheet.py','rectify.py']
    if (BASE/'core14/pairfield14.py').exists():src.append('pairfield14.py')
    sources=[Path(__file__),D/'cubes.json',D/'inputs.py',*[BASE/'core14'/t for t in src]]
    return dict(inputs={k:sha(a.out/'marks'/(k+'.npy'))for k in names},code={x.name:sha(x)for x in sources},
           relay=SOURCES,v5=META['upstream_sha'],torch=str(torch.__version__),device=a.device,arms=ARMS)
def run_group(a,method,models,k,identity):
    final=a.out/'curves'/k/method
    p=final/'times.json'
    if not p.exists():
        # Only append completed method runs. A crash leaves an unscored
        # scratch directory, never a partial ledger with mixed timings.
        d=final.with_name('.'+method+'-'+str(time.time_ns()))
        d.mkdir(exist_ok=False,parents=True)
        if a.device=='cuda':torch.cuda.synchronize()
        t=CLOCK()
        ct=reader(a,k,'volume')
        m=a.out/'marks'/(k+'.npy')
        require(sha(m)==identity['inputs'][k],'Changed guides')
        marks=np.load(m,allow_pickle=False)
        rows=[]
        for j,line in enumerate(marks):
            h=predict(method,models,ct,line)
            if a.device=='cuda':torch.cuda.synchronize()
            path=d/(str(j)+'.npy')
            with path.open('xb')as f:np.save(f,h)
            require(np.array_equal(h,np.load(path,allow_pickle=False),equal_nan=True),'Depth readback')
            rows.append(dict(hash=sha(path),elapsed=CLOCK()-t))
        lock(d/'times.json',rows)
        d.rename(final)
        print(k,method,len(rows),round(rows[-1]['elapsed'],2),flush=True)
    for j,r in enumerate(read(p)):require(sha(final/(str(j)+'.npy'))==r['hash'],'Changed array')
    return sha(p)
@torch.inference_mode()
def run(a,names):
    identity=config(a,names)
    lock(a.out/'config.json',identity)
    t=CLOCK()
    models,errors=install(a)
    print('Setup',round(CLOCK()-t,2),'max height/potential differences',errors,flush=True)
    checks={}
    for i,k in enumerate(names):
        for method in np.roll(ARMS,i).tolist():
            if (a.out/'pause').exists():return
            checks[k+'/'+method]=run_group(a,method,models,k,identity)
    require(identity==config(a,names),'Changed sources')
    lock(a.out/'sealed.json',dict(config=sha(a.out/'config.json'),files=checks))
def coverage(sliced):
    n=len(sliced)
    counts=np.bincount(sliced,minlength=4)
    require(counts.sum()==n,'Unknown trajectory code')
    return dict(n=n,target=int(counts[0]),wrong=int(counts[1]),unknown=int(counts[2]),missing=int(counts[3]),
                affected=int(counts[1]>0))
def collect(a,k,checks):
    marks=np.load(a.out/'marks'/(k+'.npy'),allow_pickle=False)
    ct=reader(a,k,'volume');labels=reader(a,k,'mask')
    timings={}
    for arm in ARMS:
        p=a.out/'curves'/k/arm/'times.json'
        require(sha(p)==checks[k+'/'+arm],'Unsealed clocks')
        ts=timings[arm]=read(p)
        require(len(ts)==len(marks) and np.min(np.diff([0]+[t['elapsed']for t in ts]))>0,'Missing or unordered predictions')
    summary={}
    def add(name,kind,data):
        r=summary.setdefault(name,{}).setdefault(kind,{})
        for field,c in data.items():r[field]=r.get(field,0)+c
    truth=list(panel.guides(labels))
    require(len(truth)==len(marks),'Wrong rail count')
    for j,(target,line)in enumerate(truth):
        require(np.array_equal(line,marks[j]),'Different guides')
        g,n=sg.seed_grid(ct,line,64,2)
        b,v=fixed14.plane(ct,line)
        require(np.array_equal(b,g)and np.array_equal(n,v),'Nonidentical rays')
        all_,outer=eval_mask(labels,target,g,n)
        curves={}
        for arm in ARMS:
            f=a.out/'curves'/k/arm/(str(j)+'.npy')
            r=timings[arm][j]
            require(sha(f)==r['hash'],'Unsealed depth matrix')
            h=np.load(f,allow_pickle=False)
            require(h.shape==g.shape[:2],'Changed output size')
            curves[arm]=codes(ct,labels,target,g,n,h)
        common=np.logical_and.reduce([u!=3 for u in curves.values()])
        for label,valid in [('full',all_),('outer',outer),('shared',all_&common),('shared_outer',outer&common)]:
            alt=curves['RC14'][valid]
            for arm,x in curves.items():
                old=x[valid]
                on_time=timings[arm][j]['elapsed']<=60
                info=coverage(old)
                info.update(traces=1,ontime=int(on_time),eligible60=len(old)*int(on_time),
                   target60=info['target']*int(on_time),wrong60=info['wrong']*int(on_time))
                add(label,arm,info)
                switches=np.bincount(old*4+alt,minlength=16).reshape(4,4)
                add(label+'_switch',arm,{str(i)+str(q):int(switches[i,q])for i in range(4)for q in range(4)})
    return dict(results=summary,elapsed={k:ts[-1]['elapsed']for k,ts in timings.items()},n=len(marks),train51=prior(k))
def pool(results):
    rng=np.random.default_rng(220314)
    n=len(results)
    idx=rng.integers(0,n,(10000,n))
    merged={}
    for section in ['full','outer','shared','shared_outer']:
        counts=merged[section]={}
        cases={k:[x['results'][section][k]for x in results]for k in ARMS}
        for method,rows in cases.items():
            net={name:sum(r[name]for r in rows)for name in rows[0]}
            net['switches']={s:sum(r['results'][section+'_switch'][method][s]for r in results)for s in results[0]['results'][section+'_switch'][method]}
            net['delta']={}
            for name in ['target','wrong','affected','target60']:
                d=np.array([q[name]-p[name]for p,q in zip(rows,cases['RC14'])])
                net['delta'][name]=dict(net=int(d.sum()),positive=int((d>0).sum()),negative=int((d<0).sum()),ci=np.percentile(d[idx].sum(1),[2.5,97.5]).tolist())
            counts[method]=net
    return dict(groups=merged,regions=results,seconds={m:sum(q['elapsed'][m]for q in results)for m in ARMS})
def grade(a,names):
    stamp=read(a.out/'sealed.json')
    require(stamp['config']==sha(a.out/'config.json') and config(a,names)==read(a.out/'config.json'),'Changed sources')
    require(set(stamp['files'])=={k+'/'+m for k in names for m in ARMS},'Incomplete panel')
    result={}
    for part,all_names in panels().items():
        subset=[k for k in all_names if k in names]
        if not subset:continue
        regions=[collect(a,k,stamp['files'])for k in subset]
        out=result[part]=pool(regions)
        print(part,'times',out['seconds'],flush=True)
        for label in ['outer','full','shared_outer']:
            for k,b in out['groups'][label].items():
                print(label,k,*[b[x]for x in ('n','target','wrong','unknown','missing','affected','ontime')],flush=True)
        if part=='additional'and len(subset)==19:
            result['also_fit_51']=pool([u for u in regions if u['train51']])
            result['validation_51']=pool([u for u in regions if not u['train51']])
    lock(a.out/'counts.json',dict(results=result,seal=sha(a.out/'sealed.json')))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','run','grade'])
    for k in ['scroll-trace','cubes','out']:parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--relay',type=Path,help='Path to the pinned Scroll Layers source tree. Required for the run phase.')
    parser.add_argument('--secondary',type=Path,help='Alternate cache for the original 13 test cubes')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--fetch',action='store_true',help='Only with prepare. Supply the other local source directories separately.')
    parser.add_argument('--panel',choices=['original','additional','all'],default='all')
    parser.add_argument('--one',action='store_true',help='Only the first region. Use a separate output directory for a different subset.')
    a=parser.parse_args()
    require(__debug__ and (not a.fetch or a.phase=='prepare'),'Check command and Python flags')
    require(a.phase!='run'or a.relay is not None,'Supply --relay')
    setup(a)
    groups=panels()
    names=sum(groups.values(),[])if a.panel=='all'else groups[a.panel]
    if a.one:names=names[:1]
    dict(prepare=prepare,run=run,grade=grade)[a.phase](a,names)
if __name__=='__main__':main()
