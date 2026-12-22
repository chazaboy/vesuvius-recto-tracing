"""Timed guide reconstruction followed by an anchored V3 search and independent re-tracing.

One 60 s clock per method per scan. The available target chart supplies the initial
render and any new guide clicks. Geometry scoring sees A and B only after sealing.
"""
from pathlib import Path
from time import perf_counter as clock
import argparse,sys,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import replicate as experiment,replica_access as atlas,revisit_ct as lookup
import active_read as short,survey_local as local,survey_support as support
import recto_action as recto,io14
from replicate import torch,np,w,base,read,lock,require,sha,sync,KEYS
ARMS=['RC11','RC12','RC13','Wide','Relay','First','RC14','Native','Near']
SHORT=('Native','Near')
def geometry(k):return 'RC14'if k=='Near'else k
def signature(a):
    files=[Path(__file__),D/'replication_sites.json',D/'revisit_blocks.json',
           *[Path(m.__file__)for m in (experiment,atlas,lookup,local,support,short,recto,recto.net,recto.fixed14)],
           recto.MODEL]
    return dict(clock=60,arms=ARMS,short=short.cfg(a),models=base.config(a),
                source={p.name:sha(p)for p in files},reader=sha(a.reader))
def install(a,probe):
    start=clock()
    s,ctrl=base.install(a)
    reader=lookup.reader(a)
    s['RC14']=recto.load(a.device)
    k=w.META['groups']['original31'][0]
    line=w.inputs(a,k)[0][1]
    ct=w.reader(a,k,'volume')
    x=np.random.default_rng(884).integers(1,230,(25,384,384),dtype='u1')
    local.predict('rc14',reader,x,np.ones((384,384),bool),2/3)
    sync(a)
    for m in (ARMS if probe else ['Native','RC14']):
        h=experiment.solve(s,geometry(m),ct,line)
        b,n=recto.fixed14.plane(ct,line)
        b,h=extent(m,b,h)
        require(b.shape[:-1]==h.shape and np.isfinite(h).any(),'Short-volume test')
    sync(a)
    print('Setup',round(clock()-start,2),ctrl,flush=True)
    return s,reader,ctrl
def extent(m,b,h):
    if m in SHORT:b=b[20:-20]
    if m=='Near':h=h[20:-20]
    return b,h
def reconstruct(a,temp,row,m,sys,t0):
    ct=base.cut(a.root,row)
    group=[]
    for j,marks in enumerate(row['marks']):
        line=np.array(marks)-row['origin']
        h=experiment.solve(sys,geometry(m),ct,line)
        if m=='Near':h=h[20:-20]
        sync(a)
        p=temp/('trace-%d-%d.npy'%(row['id'],j))
        with p.open('xb')as f:np.save(f,h)
        require(np.array_equal(h,np.load(p,allow_pickle=False),equal_nan=True),'Changed depth on disk')
        group.append(dict(trace=j,file=p.name,sha=sha(p),seconds=clock()-t0))
    return group
def rebuild(args,row,extra,scene,m,sys,rail):
    if rail is None:return None,dict(status='missing mark')
    lo=lookup.center(rail)
    names=lookup.keys(lo)
    seen={**row['blocks'],**extra}
    if not set(names)<=seen.keys():return None,dict(status='missing CT')
    case=dict(roll=row['roll'],origin=lo.tolist(),blocks={n:seen[n]for n in names})
    ct=base.cut(args.root,case)
    x=rail-lo
    b,axis=recto.fixed14.plane(ct,x)
    h=experiment.solve(sys,geometry(m),ct,x)
    b,h=extent(m,b,h)
    require(b.shape[:2]==h.shape,'Physical grid')
    q=b+h[...,None]*axis
    q[~((q>=0.)&(q<=255.)).all(2)]=np.nan
    valid=np.isfinite(q).all(-1)
    return q+lo-scene['offset'],dict(status='computed',marks=rail.tolist(),shape=list(q.shape),
          nodes=int(valid.sum()),origin=lo.tolist(),depth=io14.digest(h))
def recheck(args,scene,row,extra,points,paths,axis,m,sys):
    """The same measured 33x33 replacement, 17x17 core and acceptance as the short search."""
    valid=scene['v'];payload=scene['pixels'].copy()
    change=np.zeros_like(valid);good=np.zeros_like(valid);hit=np.zeros_like(valid)
    far=np.zeros_like(valid);core=np.zeros_like(valid)
    dist=np.full(valid.shape,np.nan,'f4')
    normals=np.zeros((*valid.shape,3),'f4')
    y,x=np.mgrid[-16:17,-16:17];entries=[]
    grids={}
    for index,(pt,rails)in enumerate(zip(points,paths,strict=True)):
        j,i=pt['y'],pt['x']
        site=(y+j,x+i)
        core[site]=(abs(y)<=8)&(abs(x)<=8)
        grid,entry=rebuild(args,row,extra,scene,m,sys,rails[axis])
        entries.append(entry)
        if grid is None:continue
        grids['grid%d_%d'%(axis,index)]=(grid+scene['offset']).astype('f4')
        q=scene['p'][site];n=scene['n'][site].astype(float)
        offset,nt=local.cross(grid,q.reshape(-1,3),n.reshape(-1,3))
        offset=offset.reshape(y.shape);nt=nt.reshape(q.shape)
        usable=valid[site]&np.isfinite(offset)
        ok=usable&(abs(offset)<=4.)&((nt*n).sum(-1)>=.7)
        entry['near']=int(usable.sum())
        source=q[ok]+offset[ok,None]*n[ok]
        norms=nt[ok]
        if not local.has_corners(source[:,None]+np.arange(-12,13)[None,:,None]*norms[:,None],scene['measured']):
            entry['status']='missing render'
            continue
        if not ok.any():
            entry['status']='unregistered'
            dist[site]=offset
            hit[site]=usable;far[site]=usable&(abs(offset)>8.)
            continue
        use=(site[0][ok],site[1][ok])
        new=np.maximum(local.layers(scene['ct'],source,norms),1)
        change[use]=(new[4:21]!=payload[(slice(4,21),*use)]).any(0)
        payload[(slice(None),*use)]=new
        normals[use]=norms
        dist[site]=offset
        good[site]=ok;hit[site]=usable;far[site]=usable&(abs(offset)>8.)
        entry['center']=bool(ok[16,16])
    assess=core&scene['inside']
    return dict(pixels=payload,good=good&assess&change,far=far&assess,covered=hit&assess,
                core=assess,change=change,dist=dist,normals=normals),entries,grids
def visit(a,m,sys,net,folder,row,marks,extra,t0):
    geometry_at=clock()
    projected=reconstruct(a,folder,marks,m,sys,t0)
    started=clock()
    scene,prep=support.render_now(row,a.root)
    main,strict,pts,paths,calls,stamps=lookup.pilot(scene,net)
    paths=paths[int(m in SHORT)]
    initial=clock()
    pack=dict(fields=main,raw=stamps['ct'])
    origins=[];cost=[];checks=[]
    for axis in (0,1):
        tick=clock()
        b,entries,grids=recheck(a,scene,row,extra,pts,paths,axis,m,sys)
        origins.append(entries);pack.update(grids)
        t=clock()
        if b['good'].any():
            second,more=local.predict('rc14',net,b['pixels'],scene['v'],2/3)
            calls+=more
        else:second=np.zeros_like(main)
        checks.append((local.direction(second)&b['good'],b['good'],b['far'],b['covered']))
        if not axis:
            at=np.flatnonzero(b['core'])
            pack['at']=at.astype('i4')
        else:require(np.array_equal(at,np.flatnonzero(b['core'])),'Centers differ')
        pack[f'f{axis}']=second.reshape(5,2,-1)[:,:,at]
        for k in ['dist','good','far','change','covered']:pack[f'{k}{axis}']=b[k].ravel()[at]
        pack[f'n{axis}']=b['normals'].reshape(-1,3)[at]
        cost.append([t-tick,clock()-t])
    (p,va,la,aa),(q,vb,lb,ab)=checks
    same=(strict&p&q).any(0);opposite=(strict&(p[::-1]|q[::-1])).any(0)
    both=va&vb;far=la|lb;recovered=~strict.any(0)&(p&q).any(0)
    require(not (same&opposite).any()and not(same&~both).any(),'Incompatible statuses')
    count=local.n
    def one(pt):
        y,x=pt['y'],pt['x'];sl=np.s_[y-8:y+9,x-8:x+9]
        return dict(pt,strict=count(strict[:,sl[0],sl[1]]),same=count(same[sl]),both=count(both[sl]),
               far=count(far[sl]),opposite=count(opposite[sl]),recovered=count(recovered[sl]),
               largest=local.big(same[sl]),xyz=(scene['p'][y,x]+scene['offset']).tolist())
    out=dict(id=row['id'],key=row['key'],roll=row['roll'],arm=m,budget=60,weight=2/3,
          geometry=projected,trace_s=started-geometry_at,io=prep,initial_s=initial-started-sum(prep),
          seconds=cost,calls=calls,raw=pack['raw'],valid=count(scene['v']),inside=count(scene['inside']),
          high=count((main[0].max(0)>=128)&scene['inside']),strict=count(strict),focus=len(at),
          tried=count(strict&b['core']),both=count(both),far=count(far),both_supported=count(aa&ab),
          same=count(same),opposite=count(opposite),recovered=count(recovered),big=local.big(same),
          points=[one(pt)for pt in pts],origins=origins,stamps=stamps)
    require(out['same']==sum(pt['same']for pt in out['points']),'Center accounting')
    path=folder/(str(row['id'])+'.npz')
    with path.open('xb')as f:np.savez(f,**pack)
    with np.load(path,allow_pickle=False)as z:
        for key,value in pack.items():
            require(np.array_equal(z[key],value,equal_nan=True)if key!='raw'else z[key]==value,'Readback mismatch')
    out['sha']=sha(path)
    info=path.with_suffix('.json')
    lock(info,out)
    require(read(info)==out,'Output changed')
    sync(a)
    return dict(id=row['id'],hash=sha(info),t=clock()-t0)

def validated(folder,rows):
    table=short.validated(folder,rows)
    last=0.
    for r in table:
        require(len(r['geometry'])==6,'Missing initial traces')
        for i,o in enumerate(r['geometry']):
            require(o['trace']==i and o['file']==('trace-%d-%d.npy'%(r['id'],i))and
                 sha(folder/o['file'])==o['sha']and last<o['seconds']<r['t'],'Initial clock')
            last=o['seconds']
        last=r['t']
    return table
@torch.inference_mode()
def run(a,charts):
    w.setup(a)
    s,reader,ctrl=install(a,a.phase=='probe')
    if a.phase=='probe':return
    cfg=signature(a)
    lock(a.out/'config.json',cfg)
    extra=read(D/'revisit_blocks.json')
    require(extra['sites']==sha(D/'replication_sites.json'),'New inputs')
    doc=base.release_inputs(a.root,read(a.inputs))
    require(sha(a.inputs)==atlas.index()['inputs'],'Other marks')
    logs={}
    for index,k in enumerate(KEYS):
        for arm in np.roll(ARMS,2*index+4).tolist():
            if (a.out/'pause').exists():return
            folder=a.out/k/arm
            if not folder.exists():
                tmp=io14.outdir(folder)
                sync(a)
                start=clock()
                rows=[]
                for scene,case in zip(charts[k],doc[k],strict=True):
                    require(scene['id']==case['id'],'Mismatched guide group')
                    rows.append(visit(a,arm,s,reader,tmp,scene,case,extra['extra'][k][str(scene['id'])],start))
                lock(tmp/'timing.json',rows)
                io14.commit(tmp,folder)
            data=validated(folder,charts[k])
            logs[k+'/'+arm]=sha(folder/'timing.json')
            print(k,arm,round(data[-1]['t'],2),sum(t['t']<=60 for t in data),flush=True)
    require(cfg==signature(a),'Changed solver')
    lock(a.out/'sealed.json',dict(config=sha(a.out/'config.json'),timers=logs,control=ctrl))
def grade(a,charts):
    seal=read(a.out/'sealed.json')
    require(seal['config']==sha(a.out/'config.json') and signature(a)==read(a.out/'config.json'),'Different setup')
    src=a.root/'replication'
    doc=read(src/'scores.json')
    require(doc['events']==sha(src/'events.json') and doc['primary']==sha(a.root/'geometry/sealed.json'),'Geometry grading changed')
    events=read(src/'events.json')
    outcome={}
    cases={}
    columns=['traces','target','other','missing','strict95','wrong_traces','intact']
    def total(stats):
        return {col:sum(r[col]for r in stats)for col in columns}
    identical={}
    for k in KEYS:
        rows=events[k]['geometry']
        results=outcome[k]={}
        controls={}
        for m in ARMS:
            folder=a.out/k/m
            require(seal['timers'][k+'/'+m]==sha(folder/'timing.json'),'Changed clock')
            records=validated(folder,charts[k])
            done=[];full=[];total_sites=[]
            max_diff=0.;sigs=[]
            for item in records:
                uid=item['id']
                require(controls.setdefault(uid,item['stamps'])==item['stamps'],'Pilot choices or CT differ')
                require(item['same']<=item['tried']and item['same']<=item['both']<=item['focus'],'Accounting')
                for t in item['geometry']:
                    previous=rows[len(full)]
                    j=t['trace']
                    require(previous['id']==uid and previous['trace']==j,'Unpaired measurement')
                    p=a.root/'geometry'/k/geometry(m)/(str(uid)+'-'+str(j)+'.npy')
                    ref=np.load(p,allow_pickle=False)
                    row=previous['stats']['central'if m in SHORT else 'full']
                    if m=='Near':ref=ref[20:-20]
                    observed=np.load(folder/t['file'],allow_pickle=False)
                    require(np.array_equal(observed,ref,equal_nan=True),'Different geometry at scoring')
                    sigs.append(t['sha'])
                    r=row['results'][geometry(m)]
                    full.append(r)
                    if t['seconds']<=60:done.append(r)
                    if item['t']<=60:total_sites.append(r)
            identical[k+'/'+m]=dict(checks=len(sigs),max_delta=max_diff)
            active=[x for x in records if x['t']<=60]
            result=results[m]=dict(seconds=records[-1]['t'],trace_seconds=sum(x['trace_s']for x in records),
                  completed=short.stats(active),full=short.stats(records),traces60=total(done),
                  synchronized=total(total_sites),complete=total(full))
            cases.setdefault(k,{})[m]=records
            print(k,m,result['traces60']['traces'],result['completed']['sites'],result['completed']['same'],flush=True)
    from pair_grade import add
    groups={}
    for name,part in [('all',KEYS),('targets',KEYS[:7]),('comparison',KEYS[7:])]:
        group=groups[name]={}
        for m in ARMS:
            rows=[r for k in part for r in cases[k][m]]
            group[m]=add([outcome[k][m]for k in part])
            for stage,records in [('full',rows),('completed',[r for r in rows if r['t']<=60])]:
                group[m][stage]=short.stats(records)
                group[m][stage]['both_grids']=sum(all(r['origins'][j][i]['status']=='computed'for j in (0,1))
                    for r in records for i in range(len(r['points'])))
                group[m][stage]['large']=sum(p['largest']>=16 for r in records for p in r['points'])
    lock(a.out/'summary.json',dict(seal=sha(a.out/'sealed.json'),geometry=sha(src/'scores.json'),
                                  rolls=outcome,comparisons=groups,parity=identical))
    for m,d in groups['all'].items():print(m,d['synchronized'],d['completed'],flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['probe','run','grade'])
    for k in ['reader','root','cubes','relay','scroll-trace']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    a.secondary=None;a.fetch=False
    a.inputs=a.root/'crops.json';a.out=a.root/'joint'
    require(__debug__,'Use Python without -O')
    charts=atlas.index()['sites']
    if a.phase=='grade':grade(a,charts)
    else:run(a,charts)
if __name__=='__main__':main()
