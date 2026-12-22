"""Supplementary blind paired long traces with a frozen field. The earlier six-arm timing stays primary."""
from pathlib import Path
import sys,time,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import paired_surfaces as trial
from paired_surfaces import w,read,lock,sha,torch,np,require,fixed14
import axiswide14 as ax,lasagna14,guidenet
from pair_grade import score,add,compare,surface
clock=time.perf_counter
def identity(a):
    sources=[Path(__file__),Path(trial.__file__),D/'pair_grade.py',Path(ax.__file__),Path(lasagna14.__file__),
             *[trial.BASE/'core14'/f for f in ('fixed14.py','rapid14.py','tracking.py','guidenet.py','sheet.py','rectify.py','span14.py')]]
    return dict(inputs=sha(a.inputs),arms=list(ax.VARIANTS),device=a.device,torch=str(torch.__version__),model=sha(a.model),
                sd2=lasagna14.WEIGHT,primary=sha(a.primary/'sealed.json'),code={f.name:sha(f)for f in sources})
def sync(a):
    if a.device=='cuda':torch.cuda.synchronize()
@torch.inference_mode()
def site(a,models,r,ri,folder,zero=False):
    net,provider=models
    sync(a);start=clock()
    ct=trial.cut(a.root,r)
    loaded=clock()-start
    tick=clock()
    bank=ax.unpack(ax.field(ct,provider))[None]
    sync(a);sd2=clock()-tick
    times={}
    for method in np.roll(ax.VARIANTS,ri).tolist():
        sync(a);tick=clock();logs=[]
        for j,rail in enumerate(r['marks']):
            line=np.asarray(rail)-r['origin']
            b,n=fixed14.plane(ct,line)
            h,_=ax.predict(ct,b,n,line,net,bank if method!='ct'else None,method,True)
            sync(a)
            p=folder/(method+'-'+str(j)+'.npy')
            with p.open('xb')as f:np.save(f,h)
            require(np.array_equal(h,np.load(p,allow_pickle=False),equal_nan=True),'Readback mismatch')
            logs.append(dict(trace=j,hash=sha(p),t=clock()-tick))
            if zero:break
        times[method]=logs
    lock(folder/'timing.json',dict(id=r['id'],load=loaded,field=sd2,arms=times))
def read_site(root,r):
    t=read(root/'timing.json')
    require(t['id']==r['id']and set(t['arms'])==set(ax.VARIANTS),'Unexpected site')
    for m,v in t['arms'].items():
        require(len(v)==6 and np.min(np.diff([0]+[z['t']for z in v]))>0,'Clock sequence')
        for j,u in enumerate(v):
            require(u['trace']==j and sha(root/(m+'-'+str(j)+'.npy'))==u['hash'],'Changed trace')
    return t
@torch.inference_mode()
def run(a,doc):
    info=identity(a);lock(a.out/'config.json',info)
    tick=clock()
    provider=lasagna14.initialize(a.villa,a.sd2,a.device)
    model=guidenet.load(a.model,a.device)
    k=w.META['groups']['original31'][0]
    ct=w.reader(a,k,'volume')
    field=ax.unpack(ax.field(ct,provider))[None]
    line=w.inputs(a,k)[0][1]
    b,n=fixed14.plane(ct,line)
    for m in ax.VARIANTS:ax.predict(ct,b,n,line,model,field,m,True)
    sync(a)
    print('setup',round(clock()-tick,2),flush=True)
    receipts={}
    for roll in trial.KEYS:
        for r in doc[roll]:
            if (a.out/'pause').exists():return
            folder=a.out/str(r['id'])
            if not folder.exists():
                tmp=a.out/('.'+folder.name+'-'+str(time.time_ns()))
                tmp.mkdir()
                site(a,(model,provider),r,r['id'],tmp)
                tmp.rename(folder)
            v=read_site(folder,r)
            print(roll,r['id'],round(v['load'],2),round(v['field'],2),
             [round(v['arms'][m][-1]['t'],2)for m in ax.VARIANTS],flush=True)
            receipts[folder.name]=sha(folder/'timing.json')
    require(identity(a)==info,'Changed trial')
    lock(a.out/'sealed.json',dict(sites=receipts,config=sha(a.out/'config.json')))
def grade(a,doc):
    primary=read(a.primary/'sealed.json')
    refs=read(a.references)
    seal=read(a.out/'sealed.json')
    require(sha(a.out/'config.json')==seal['config']and identity(a)==read(a.out/'config.json'),'Configuration changed')
    require(refs['predictions']==sha(a.primary/'sealed.json')and read(a.primary/'config.json')['inputs']==sha(a.inputs),'Incompatible reference')
    groups=[]
    for k in trial.KEYS:
        f=a.primary/k/'RC14'/'timing.json'
        require(sha(f)==primary['traces'][k+'/RC14'],'Changed baseline')
        log={(r['id'],r['trace']):r for r in read(f)}
        totals={m:0. for m in ax.VARIANTS}
        costs=dict(load=0.,field=0.)
        charts=[]
        for r in doc[k]:
            ct=trial.cut(a.root,r);i=r['id'];root=a.out/str(i)
            require(sha(root/'timing.json')==seal['sites'][str(i)],'Unsealed supplementary trace')
            rec=read_site(root,r)
            costs['load']+=rec['load']
            costs['field']+=rec['field']
            geom=refs['sites'][str(i)]
            (surf,sk),(side,sj)=[surface(a.root,geom[label],r)for label in ('a','b')]
            require(sk==sj,'Different volumes')
            batch=[]
            for j,rail in enumerate(r['marks']):
                line=np.array(rail)-r['origin']
                b,n=fixed14.plane(ct,line)
                deadline={m:totals[m]+rec['load']+(rec['field']if m!='ct'else 0.)+rec['arms'][m][j]['t']<=60. for m in ax.VARIANTS}
                controls=log[i,j]
                orig=a.primary/k/'RC14'/(str(i)+'-'+str(j)+'.npy')
                require(sha(orig)==controls['hash'],'Changed control mesh')
                paths={m:root/(m+'-'+str(j)+'.npy')for m in ax.VARIANTS}
                paths['reference']=orig;deadline['reference']=controls['t']<=60.
                samples={}
                for m,p in paths.items():
                    h=np.load(p,allow_pickle=False)
                    require(h.shape==b.shape[:2],'Trace shape')
                    q=b+h[...,None]*n
                    samples[m]=np.where(((q>=0)&(q<=255)).all(-1),h,np.nan)
                # Use the axis-aware arm as the destination of the transition table.
                samples['RC14']=samples.pop('axis');deadline['RC14']=deadline.pop('axis')
                batch.append(score(j,b,n,(surf,side),samples,deadline))
            stats=add(batch)
            for band in stats.values():
                for result in band['results'].values():
                    result['all_six']=int(result['strict95']==6)
                    result['all_six60']=int(result['strict95_60']==6)
            charts.append(dict(site=i,stats=stats))
            for m in ax.VARIANTS:
                totals[m]+=rec['load']+(rec['field']if m!='ct'else 0.)+rec['arms'][m][-1]['t']
        totals['reference']=max(t['t']for t in log.values())
        totals['RC14']=totals.pop('axis')
        total=add([q['stats']for q in charts])
        groups.append(dict(roll=k,sites=charts,stats=total,time=totals,shared_costs=costs))
        print(k,[(m,t['target'],t['other'],t['strict95'])for m,t in total['outer']['results'].items()],flush=True)
    groupsums={'open':compare(groups[:7]),'comparison':compare(groups[7:]),'all':compare(groups)}
    lock(a.out/'scores.json',dict(charts=groups,groups=groupsums,source=sha(a.out/'sealed.json'),references=sha(a.references),
         encoding={'RC14':'axis','reference':'previous local and global model'},script=sha(Path(__file__))))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['run','grade'])
    for k in ('inputs','root','primary','out','model','scroll-trace','cubes','villa','sd2','references'):
        p.add_argument('--'+k,type=Path,required=k in ('inputs','root','primary','out','model','scroll-trace'))
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a=p.parse_args();a.secondary=None;a.fetch=False
    require(__debug__,'Please use Python with checks enabled')
    w.setup(a)
    doc=trial.release_inputs(a.root,read(a.inputs))
    (run if a.phase=='run'else grade)(a,doc)
if __name__=='__main__':main()
