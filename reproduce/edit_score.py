"""Re-read every delivered mesh. Paired outcomes retain untouched profiles after the deadline."""
from edit_session import *
from types import SimpleNamespace
import covered_area as area,area_totals as sums,replica_grade as paired,pair_grade as ref
BUDGETS={'55':55.,'60':60.,'65':65.,'all':float('inf')}
def side(b,n,grid,org,v,ab):
    a,z=ab
    g=np.where(v[...,None],grid-org,np.nan)
    h=(g-b)@n
    require(np.nanmax(np.linalg.norm(g-b-h[...,None]*n,axis=2))<.01,'Vertex moved off the original ray')
    mask=np.isfinite(a)
    mask[len(b)//2]=False
    common=mask&np.isfinite(z)
    d=ref.classify(a,z,h)
    m=ref.strip(b,n,h,mask,d,0)
    s=dict(rays=int(mask.sum()),dual=int(common.sum()),live=int((v&mask).sum()),
         target=int(((d==0)&mask).sum()),contacts=int(((d==1)&common).sum()),
         good=m['strict95'],bad=int(np.any((d==1)&common)),intact=m['intact'],tracks=1)
    return d[common],s
def measure(before,trial):
    da,a=before
    db,b=trial
    require(a['rays']==b['rays']and a['dual']==b['dual']and a['live']==b['live'],'Support changed')
    moves=np.bincount(da*4+db,minlength=16).reshape(4,4)
    require(moves[3,3]==moves[3].sum()==moves[:,3].sum(),'Changed holes')
    out=dict(fixed=(1-a['good'])*b['good'],damaged=(1-b['good'])*a['good'],
      clear=a['bad']*(1-b['bad']),introduced=b['bad']*(1-a['bad']),
      b_to_a=int(moves[1,0]),b_to_unknown=int(moves[1,2]),a_to_b=int(moves[0,1]),
      unknown_to_b=int(moves[2,1]),a_to_unknown=int(moves[0,2]),unknown_to_a=int(moves[2,0]))
    require(a['contacts']-b['contacts']==out['b_to_a']+out['b_to_unknown']-out['a_to_b']-out['unknown_to_b'],
           'Contact transition accounting')
    return dict(**b,**out)
def quads(frame,p,b,n,grid,org,v,d):
    z=np.zeros((2,len(frame.area)),bool)
    if p is None:return z
    local=np.where(v[...,None],grid-org,np.nan)
    if d==24:local=np.pad(local,((20,20),(0,0),(0,0)),constant_values=np.nan)
    live,ok=area.evaluate(local,b,n,p,False)
    band=p.band[2 if d==24 else 0]
    z[:,p.idx]=np.array([live&band,ok&band])
    return z
def union(frame,before,after):
    value=lambda mask:float(frame.area[mask].sum())
    a=before[1].any(0)
    seen,ok=after
    b=ok.any(0)
    return dict(usable=value(seen.any(0)),aligned=value(b),gained=value(b&~a),lost=value(a&~b),
      largest=sums.largest(frame.shape,frame.index[b],frame.area[b]),conflicting=value(b&(seen&~ok).any(0)))
def recover(a,r,j,site,m,ct,b,n,v,old,log,prior):
    out=a.out/'replay'/r['roll']/m/tag(r,j)
    p=out/'height.npy'
    h=np.load(p,allow_pickle=False)
    if m=='Near':prior=prior[20:-20]
    require(sha(p)==log['height']and np.array_equal(h,prior,equal_nan=True),'Depth differs from geometry clock')
    proposed,warn,accepted=proposal(old,v,b,n,h,ct.shape,np.array(r['origin']))
    require(io14.digest(proposed)==log['mesh']and accepted==log['accepted']and
            int((v&(proposed!=old).any(-1)).sum())==log['changed']and int(warn.sum())==log['warnings'],'Wrong proposal')
    dest=out/'review.tifxyz'
    blank=np.zeros_like(v)
    for f,z,flags in [(dest,proposed,warn),(out/'undo.tifxyz',old,blank),(out/'redo.tifxyz',proposed,warn)]:
        check_saved(f,z,v,flags,site)
        cfg=read(f/'rc14.json')
        require(cfg['mesh_hash']==io14.digest(z)and cfg['patch_hash']==sha(f/'change.npz')and
            cfg['meta_hash']==sha(f/'meta.json'),'Bad signature')
    require(all((dest/k).is_file()for k in ['texture.png','xy-overlay.png','xy.png','section.json'])and
             read(dest/'section.json')['edges']==log['section'],'Inspection files')
    return io14.read_mesh(dest)[0]
def scene(a,env,site,r,slot,times,meta,manifest):
    ct=base.cut(a.root,r)
    k=r['roll'];org=np.asarray(r['origin'])
    comp=meta['sites'][str(r['id'])]
    (u,n1),(z,n2)=[ref.surface(a.root,comp[key],r)for key in ('a','b')]
    require(n1==n2==site['scan']and comp['a']['name']==site['key']and comp['b']['name']!=site['key'],'Ground truth identity')
    frame=area.reference(env,r,site,False)
    keys=ARMS+['Profile64','Profile24']
    summary={m:[]for m in keys}
    codes={m:[]for m in keys}
    for j,marks in enumerate(r['marks']):
        b,n=recto.fixed14.plane(ct,np.array(marks)-org)
        ab=paired.labels(u,z,b,n)
        p=area.project(frame,b,n)
        for d in SPAN:
            source_name='Profile'+str(d)
            B,A=(b,ab)if d==64 else(b[20:-20],[x[20:-20]for x in ab])
            old,v=source(a,r,site,j,d,manifest)
            first=side(B,n,old,org,v,A)
            summary[source_name].append(measure(first,first))
            codes[source_name].append(quads(frame,p,b,n,old,org,v,d))
            for m in [m for m in ARMS if width(m)==d]:
                key=geometry(m)
                i=6*slot+j
                prior=experiment.depth(a.root/'geometry',r,j,key,env.log[k,key][i])
                proposal=recover(a,r,j,site,m,ct,B,n,v,old,times[m][i],prior)
                result=side(B,n,proposal,org,v,A)
                summary[m].append(measure(first,result))
                codes[m].append(quads(frame,p,b,n,proposal,org,v,d))
    codes={m:np.stack(v,axis=1)for m,v in codes.items()}
    records={}
    for m in keys:
        source_name='Profile'+str(width(m))
        regs=times[m][6*slot:6*slot+6]if m in ARMS else None
        for stamp,limit in BUDGETS.items():
            if not regs and stamp!='60':continue
            which=np.asarray([r['t']<=limit for r in regs])if regs else np.zeros(6,bool)
            used=[p for p,done in zip(regs,which)if done]if regs else []
            data=sums.total([summary[m][i]if done else summary[source_name][i]for i,done in enumerate(which)])
            codes0=codes[source_name]
            data['area']=union(frame,codes0,np.where(which[None,:,None],codes[m],codes0))
            data['processed']=len(used)
            data['saved']=sum(int(p['changed']>0)for p in used)
            data['declined']=sum(int(not p['accepted'])for p in used)
            data['xy_intersections']=sum(int(p['section']>0)for p in used)
            records.setdefault(m,{})[stamp]=data
    return records,summary
def score(a,doc,sites):
    f=a.out
    sealed=read(f/'sealed.json')
    require(sha(f/'config.json')==sealed['config']and signature(a)==read(f/'config.json'),'Changed methods')
    env=area.inputs(a.root)
    manifest=read(f/'source.json')
    metadata=read(a.root/'reference.json')
    require(metadata['predictions']==sha(a.root/'geometry/sealed.json'),'Other references')
    per={};details={};seconds={}
    for k in KEYS:
        times={}
        for m in ARMS:
            path=f/'replay'/k/m
            require(sha(path/'timing.json')==sealed['receipts'][k+'/'+m],'Bad timing log')
            times[m]=receipts(path,doc[k])
        seconds[k]={m:items[-1]['t']for m,items in times.items()}
        rows=[]
        for i,(r,site)in enumerate(zip(doc[k],sites[k],strict=True)):
            item,logs=scene(a,env,site,r,i,times,metadata,manifest)
            details[str(r['id'])]=dict(roll=k,results=item,tracks=logs)
            rows.append(item)
        per[k]=sums.total(rows)
        print(k,[(m,v['60']['good'],v['60']['contacts'])for m,v in per[k].items()],flush=True)
    total=sums.total([per[k]for k in KEYS])
    intervals={}
    for m in ARMS:
        trial='Near'if m in SHORT else 'RC14'
        source_name='Profile'+str(width(m))
        x=total[source_name]['60']
        for y in total[m].values():
            require(y['good']==x['good']+y['fixed']-y['damaged']and y['bad']==x['bad']-y['clear']+y['introduced']
                and abs(y['area']['aligned']-x['area']['aligned']-y['area']['gained']+y['area']['lost'])<1.e-8,
                'Nonadditive transitions')
        def by(metric):
            def get(k,arm):
                v=per[k][arm]['60']
                return v['area'][metric]if metric in v['area']else v[metric]
            return sums.uncertainty([get(k,trial)-get(k,m)for k in KEYS])
        intervals[m]={metric:by(metric)for metric in ['good','contacts','bad','aligned','largest','target']}
    lock(f/'tracks.json',details)
    lock(f/'scores.json',dict(ordered=KEYS,per_scan=per,total=total,against_recto=intervals,seconds=seconds,
        seal=sha(f/'sealed.json'),tracks=sha(f/'tracks.json'),reference=sha(a.root/'reference.json')))
    for m,t in total.items():
        v=t['60']
        print(m,*[v[k]for k in ('processed','saved','fixed','damaged','good','contacts','bad','b_to_a','a_to_b')],round(v['area']['aligned'],4))
