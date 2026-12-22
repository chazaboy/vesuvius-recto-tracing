"""Rank old strips at fixed review cost, preserving support and proving exact undo and redo."""
from pathlib import Path
from time import perf_counter as now
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from replicate import (w,np,read,sha,lock,require,torch,base,io14,recto,REVISE,KEYS,
    record,depth,check_config,sync)
import geometry14,inspect14
def binding(a):
    src=[Path(m.__file__)for m in (geometry14,io14,inspect14,recto,recto.relax)]
    return dict(inputs=sha(a.inputs),geometry=sha(a.root/'geometry/sealed.json'),methods=REVISE,proposals=7,
                code={f.name:sha(f)for f in src})
def changes(folder,item,ct,org,marks,dec,meta):
    """Dispatch the package writer once per selected edit. Never change the source."""
    k,j=item['method'],item['slot']
    path=folder/(k+'-'+str(j)+'.npz')
    require(sha(path)==item['digest'],'Changed prior to review')
    with np.load(path,allow_pickle=False)as z:
        old,new,v=[z[t]for t in ['before','after','measured']]
    second,prior,updated,info=recto.proposal(ct,org,dec,old,v)
    require(all(info[t]==item[t]for t in info)and np.array_equal(second,new),'Proposal changed at review')
    root=folder/k/str(j);root.mkdir(parents=True)
    changed=(old!=new).any(-1)&v
    def draw(p,xyz,seen):
        recto.emit(p,dec,old,v,prior,updated,info)
        inspect14.snapshot((ct,org,None),np.array(info['xyz']),marks=np.array([info['xyz']]),previous=old)(p,xyz,seen)
    if not info['eligible']or not changed.any():
        require(np.array_equal(old,new),'Skipped proposal altered a surface')
        draw(root,new,v)
        return False
    shift=np.linalg.norm(old-new,axis=-1)
    risk=(shift>4.)|(recto.mass(dec[-1],updated)<.5)
    _,bad,danger=recto.relax.quality(np.where(v[...,None],new,np.nan))
    for y,x in np.ndindex(2,2):risk[y:y+len(bad),x:x+bad.shape[1]]|=danger
    patch=dict(index=np.argwhere(changed),before=old[changed],after=new[changed],spacing=np.asarray(2.),
               original=np.array(io14.digest(old)),updated=np.array(io14.digest(new)),warnings=risk[changed])
    dest=root/'revision.tifxyz'
    reg={} if not meta else dict(volume=meta['scan'][:14],coordinates=dict(volume_uuid=meta['scan'][:14],scale_factor=1.))
    io14.write_mesh(dest,new,2.,dict(marks=marks,review=info,command='revise',review_only=True),
                    source_meta=reg,change=patch,proof=draw,flags=risk)
    previous=root/'undo.tifxyz';repeat=root/'redo.tifxyz'
    geometry14.reverse(dest,previous)
    geometry14.reverse(previous,repeat,True)
    for f,expected in [(previous,old),(repeat,new)]:
        xyz,live,step,s=io14.read_mesh(f)
        require(np.array_equal(xyz,expected)and np.array_equal(live,v)and step==2 and
                all(s[key]==r for key,r in reg.items()),'Revision round trip failed')
    return True
def verify(folder):
    result=read(folder/'ranking.json')
    require(set(result['rows'])==set(REVISE),'Missing baselines')
    for key,m in result['rows'].items():
        sel=sorted(range(36),key=lambda j:(-m['items'][j]['score'],j))[:7]
        require(sel==m['selected']and len(m['items'])==36 and len(m['proofs'])==7,'Selection changed')
        for j,t in enumerate(m['items']):
            require(sha(folder/(key+'-'+str(j)+'.npz'))==t['digest']and t['slot']==j and t['method']==key,'Proposed mesh changed')
        for u in m['proofs']:
            where=folder/key/str(u['slot'])
            require(u['slot']in sel and u['files']=={f.relative_to(where).as_posix():sha(f)for f in where.rglob('*')if f.is_file()},'Review files changed')
        require(m['seconds']>=m['before_export']>=0,'Impossible time')
    return result
def run_one(a,rows,k,seal,model):
    tmp=io14.outdir(a.root/'edits'/k)
    root=a.root/'geometry'
    costs={};old={};items={}
    for m in REVISE:
        t=now()
        old[m]=record(root,m,rows,seal)
        costs[m]=now()-t
        items[m]=[]
    shared=0.
    for row in rows:
        t=now()
        ct=base.cut(a.root,row);org=np.array(row['origin'])
        shared+=now()-t
        for j,line in enumerate(row['marks']):
            t=now();pos=len(items[REVISE[0]])
            dec=recto.decode(ct,np.array(line)-org,model)
            sync(a)
            b,n=dec[:2]
            shared+=now()-t
            for method in np.roll(REVISE,j+row['id']).tolist():
                t=now()
                h=depth(root,row,j,method,old[method][pos])
                mesh,v=recto.revise14.measured(b,n,h,ct.shape,org)
                new,_,_,rec=recto.proposal(ct,org,dec,mesh,v)
                p=tmp/(method+'-'+str(pos)+'.npz')
                with p.open('xb')as stream:np.savez(stream,before=mesh,after=new,measured=v)
                with np.load(p,allow_pickle=False)as z:
                    require(np.array_equal(z['before'],mesh)and np.array_equal(z['after'],new)and
                            np.array_equal(z['measured'],v),'Bad proposed mesh')
                items[method].append(dict(id=row['id'],trace=j,slot=pos,method=method,digest=sha(p),**rec))
                costs[method]+=now()-t
    methods={}
    for m in REVISE:
        t=now()
        selected=sorted(range(36),key=lambda j:(-items[m][j]['score'],j))[:7]
        c=tmp/(m+'.json')
        lock(c,dict(items=items[m],selected=selected))
        require(read(c)==dict(items=items[m],selected=selected),'Ranking readback')
        before=costs[m]+shared+now()-t
        start=now()
        proofs=[]
        for pos in selected:
            r=rows[pos//6];j=pos%6
            org=np.array(r['origin'])
            line=r['marks'][j]
            ct=base.cut(a.root,r)
            dec=recto.decode(ct,np.array(line)-org,model)
            sync(a)
            edited=changes(tmp,items[m][pos],ct,org,line,dec,None)
            where=tmp/m/str(pos)
            files={p.relative_to(where).as_posix():sha(p)for p in where.rglob('*')if p.is_file()}
            proofs.append(dict(slot=pos,edited=edited,files=files,t=before+now()-start))
        methods[m]=dict(items=items[m],selected=selected,proofs=proofs,before_export=before,
                        previous=old[m][-1]['t'],seconds=before+now()-start)
    lock(tmp/'ranking.json',dict(rows=methods,shared=shared))
    io14.commit(tmp,a.root/'edits'/k)
@torch.inference_mode()
def edit(a,doc):
    seal=check_config(a)
    root=a.root/'edits'
    lock(root/'config.json',binding(a))
    model=recto.load(a.device)
    s=w.META['groups']['original31'][0]
    recto.decode(w.reader(a,s,'volume'),w.inputs(a,s)[0][1],model)
    sync(a)
    logs={}
    for k in KEYS:
        if (root/'pause').exists():return
        if not (root/k).exists():run_one(a,doc[k],k,seal,model)
        check=verify(root/k)
        logs[k]=sha(root/k/'ranking.json')
        print(k,[round(t['seconds'],3)for t in check['rows'].values()],flush=True)
    require(binding(a)==read(root/'config.json'),'Changed revision package')
    lock(root/'sealed.json',dict(config=sha(root/'config.json'),objects=logs))
