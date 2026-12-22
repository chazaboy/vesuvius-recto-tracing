"""Post-seal scoring of the large-window experiment, including alternate triangulation."""
from pathlib import Path
import sys,argparse
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent),str(D.parent/'core14'),str(D.parent/'legacy13')]
import sheet_assets as assets,sheet_measure as measure,sheet_trial as experiment
from sheet_trial import KEYS,ARMS,check,sha,read,save,np,io14
from pair_grade import add
from PIL import Image
def records(root,cases):
    path=root/'trial'
    receipt=read(root/'revealed.json')
    seal=read(path/'sealed.json')
    check(receipt['seal']==sha(path/'sealed.json')and receipt['source']==sha(assets.REF)
         and seal['inputs']==sha(assets.SOURCE)==read(assets.REF)['inputs']
         and seal['config']==sha(path/'config.json'),'Incomplete predictions or missing references')
    cfg=read(path/'config.json')
    check(cfg['budget']==60 and cfg['width']==192 and cfg['output']==384 and cfg['solver']['arms']==ARMS,'Other configuration')
    for source in [cfg['source'],cfg['solver']['source']]:
        for f,val in source.items():
            match=[p for p in [D/f,D.parent/'core14'/f,D.parent/'core14/native-guide'/f]if p.is_file()]
            check(any(sha(p)==val for p in match),'Clock source changed '+f)
    stats={}
    for k in KEYS:
        for m in ARMS:
            sub=path/k/m
            check(seal['arms'][k][m]==sha(sub/'clock.json'),'Clock receipt mismatch')
            for r in experiment.verify(sub,cases[k],m):
                stats.setdefault(r['id'],{})[m]=r
    return stats
def output(root,r,rec):
    if not rec['trace_ok']:return np.full((3,3,3),np.nan),np.zeros((3,3),bool)
    folder=root/'trial'/r['roll']/rec['method']/str(r['id'])/'surface.tifxyz'
    q,ok,spacing,meta=io14.read_mesh(folder)
    check(spacing==2. and meta['volume']==r['scan'][:14]and meta['voxel_size_um']==r['pitch'],'Registration')
    g=q.astype(float)-r['origin']
    g[~ok]=np.nan
    with Image.open(folder/'check.png')as img:warn=np.asarray(img)>0
    check(not (warn&~ok).any(),'Unregistered warning')
    return g,warn
def site(root,row,desc,stats,hits,alt):
    a,b=assets.reference(root,row,desc)
    methods={m:output(root,row,stats[m])for m in ARMS}
    result,ref,masks=measure.compare(hits,a,b,desc['axis'],row['pitch'],(row.get('side',448),)*3,176,96,methods,alt)
    clock={};work={}
    for m,r in stats.items():
        ok=r['trace_ok'];computed=r['render_ok']
        scene=r.get('summary',{})
        work[m]=dict(sites=1,meshes=int(ok),read=int(computed),valid=scene.get('measured',0),inside=scene.get('interior',0),
                    strict=scene.get('strict',0),unflagged=scene.get('unflagged',0),
                    groups=int(scene.get('largest',0)>=16),any=int(scene.get('strict',0)>0),
                    fallback=int(r.get('detail',{}).get('mode')=='first'))
    for stage in ['trace','read','read55','read65']:
        limit={'read55':55,'read65':65}.get(stage,60)
        keep={m:(r['trace_ok']and r['trace']<=limit if stage=='trace'else r['render_ok']and r['finished']<=limit)for m,r in stats.items()}
        table=clock[stage]={}
        for m,allow in keep.items():
            vals=result['all']['methods'][m]
            table[m]={k:v*int(allow)for k,v in vals.items()}
            table[m]['sites']=int(allow)
            table[m]['strict']=work[m]['strict']*int(allow and stage!='trace')
    return dict(metrics=result,clocks=clock,work=work)
def totals(data):
    def aggregate(rows):return add(rows)
    by={}
    for k,v in data.items():
        if not v:continue
        by[k]=aggregate(v)
    entities={k:aggregate([z for s,z in by.items()if s[:9]==k])for k in sorted({s[:9]for s in by})}
    return dict(by=by,units=entities,pooled=aggregate(list(by.values())),contrasts=contrast(entities))
def effects(d):
    d=np.asarray(d,float);n=len(d)
    rng=np.random.default_rng(20261222)
    ci=np.percentile(d[rng.integers(n,size=(10000,n))].sum(1),[2.5,97.5]).tolist()
    return dict(diff=float(d.sum()),median=float(np.median(d)),wins=int((d>1.e-12).sum()),losses=int((d < -1.e-12).sum()),
                groups=n,bootstrap=ci,exclude_one=[float(d.sum()-d.max()),float(d.sum()-d.min())])
def contrast(entries):
    out={}
    for name in ['all','far']:
        part=out[name]={}
        for m in ARMS:
            if m=='Bent':continue
            seq=[q['metrics'][name]for q in entries.values()]
            method=part[m]={}
            for f in ['good','largest','exact2','seen','contact','extreme','safe_good','safe_contact']:
                method[f]=effects([z['methods']['Bent'][f]-z['methods'][m][f] for z in seq])
            pairs=[z['pairs'][m+'|Bent']for z in seq]
            for f in ['good','contact','both','extreme']:
                method['common_'+f]=effects([z['Bent'][f]-z[m][f]for z in pairs])
            for f in ['trace','read','read55','read65']:
                method[f]=effects([v['clocks'][f]['Bent']['good']-v['clocks'][f][m]['good'] for v in entries.values()])
            method['supported']=bool(method['good']['diff']>0. and method['common_good']['diff']>0. and
                method['good']['median']>0. and method['common_contact']['diff']<=1.e-12 and
                sum(v['dual']for v in pairs)>0.)
    return out
def grade(a):
    if a.replay:assets.use_replay()
    cases=assets.registry()
    stats=records(a.root,cases)
    refs=read(assets.REF)['sites']
    hits=measure.Hits(a.library);measure.selftest(hits)
    folder=a.root/('score_other'if a.alternate else'score')
    p=[Path(measure.__file__),Path(__file__),D/'covered_area.py',D/'normal_hits.cpp']
    save(folder/'config.json',dict(confirmed=sha(a.root/'revealed.json'),other=a.alternate,
            sources={f.name:sha(f)for f in p}))
    data={};files={}
    for k in KEYS:
        data[k]=[]
        for r in cases[k]:
            i=r['id']
            f=folder/(str(i)+'.json')
            if not f.exists():
                values=site(a.root,r,refs[str(i)],stats[i],hits,a.alternate)
                save(f,values)
            row=read(f)
            files[str(i)]=sha(f)
            data[k].append(row)
            print(k,i,*[round(row['metrics']['all']['methods'][m]['good'],3)for m in ARMS],flush=True)
    report=totals(data)
    save(folder/'summary.json',dict(report,sites=files,config=sha(folder/'config.json')))
    print(report['pooled']['metrics']['all']['total'])
    for m,d in report['pooled']['metrics']['all']['methods'].items():
        print(m,'good, largest, over-8, contacts, shared',*[round(d[t],4)for t in ['good','largest','extreme','contact','shared_good']])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['root','library']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--alternate',action='store_true')
    p.add_argument('--replay',action='store_true',help='Read retrospective 384-cube data and metadata')
    grade(p.parse_args())
