"""Paired editing from the same pre-existing Scroll Trace profile grids. See EDIT_PROTOCOL.md."""
from pathlib import Path
from time import perf_counter as clock
import sys,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import replicate as experiment,replica_access as atlas,mesh_change14 as change,inspect14
from replicate import torch,np,w,base,read,lock,require,sha,sync,KEYS,io14,recto
from joint_clock import geometry,ARMS,SHORT
SPAN=(64,24)
def width(m):return 24 if m in SHORT else 64
def tag(r,j):return '%02d-%d'%(r['id'],j)
def registration(site):
    uid=site['scan'][:14]
    return dict(volume=uid,coordinates=dict(volume_uuid=uid,scale_factor=1.))
def path_of(a,r,j,d):
    return a.out/'inputs'/str(d)/(tag(r,j)+'.tifxyz')
def original(a,r,site,ct,j,d):
    f=path_of(a,r,j,d)
    rail=np.asarray(r['marks'][j])-r['origin']
    grid=w.sg.grow(ct,rail,d,2,mode='profile')
    v=np.isfinite(grid).all(-1)
    require(v.any()and ((grid[v]>=0)&(grid[v]<=255)).all(),'Unexpected profile support')
    old=np.where(v[...,None],grid+r['origin'],-1.).astype('f4')
    if not f.exists():
        io14.write_mesh(f,old,2.,dict(method='Scroll Trace profile',marks=r['marks'][j]),um=site['pitch'],source_meta=registration(site))
    mask,data=load(f,site)
    require(np.array_equal(mask,v)and np.array_equal(old,data),'Saved profile')
    return dict(mesh=io14.digest(old),valid=int(v.sum()),meta=sha(f/'meta.json'))
def load(f,site):
    grid,v,pitch,reg=io14.read_mesh(f)
    require(pitch==2. and io14.registration(reg)==registration(site)and reg['voxel_size_um']==site['pitch'] and
       not change.mask(f,v).any(),'Pre-existing surface registration')
    return v,grid
def source(a,r,site,j,d,manifest):
    path=path_of(a,r,j,d)
    v,old=load(path,site)
    check=manifest[str(d)][tag(r,j)]
    require(check==dict(mesh=io14.digest(old),valid=int(v.sum()),meta=sha(path/'meta.json')),'Different source')
    return old,v
def signature(a):
    files=[Path(__file__),D/'edit_score.py',D/'joint_clock.py',D/'replication_sites.json',D/'covered_area.py',
      D/'area_totals.py',D/'pair_grade.py',D/'replica_grade.py',recto.MODEL,
      *[Path(m.__file__)for m in (experiment,atlas,io14,change,inspect14,recto,recto.revise14,recto.net,recto.fixed14)]]
    return dict(methods=ARMS,limits=[55,60,65],models=base.config(a),inputs=sha(a.out/'source.json'),
       code={f.name:sha(f)for f in files})
def make(a,doc,sites):
    manifest={str(d):{}for d in SPAN}
    for k in KEYS:
        for row,site in zip(doc[k],sites[k],strict=True):
            require(row['id']==site['id'],'Site mismatch')
            ct=base.cut(a.root,row)
            for d in SPAN:
                for j in range(6):manifest[str(d)][tag(row,j)]=original(a,row,site,ct,j,d)
        print('Prepared',k,flush=True)
    lock(a.out/'source.json',manifest)
def proposal(old,v,b,n,h,shape,origin):
    new,ok=recto.revise14.measured(b,n,h,shape,origin)
    require(old.shape==new.shape and v.shape==h.shape,'Guide shape')
    covered=bool(np.all(~v|ok))
    new=np.where(v[...,None],new,old)if covered else old.copy()
    warn=np.linalg.norm(new-old,axis=-1)>4.
    return new,warn,covered
def check_saved(p,new,v,flags,site):
    a,live,pitch,meta=io14.read_mesh(p)
    require(pitch==2. and np.array_equal(a,new)and np.array_equal(v,live)and
       io14.registration(meta)==registration(site)and meta['voxel_size_um']==site['pitch'] and
       np.array_equal(change.mask(p,v),flags),'Recovery validation failed')
def visit(a,row,site,ct,j,m,system,root,manifest,start):
    folder=root/tag(row,j)
    folder.mkdir()
    d=width(m)
    old,v=source(a,row,site,j,d,manifest)
    marks=np.asarray(row['marks'][j])
    org=np.asarray(row['origin'])
    rail=marks-org
    b,n=recto.fixed14.plane(ct,rail)
    h=experiment.solve(system,geometry(m),ct,rail)
    if m=='Near':h=h[20:-20]
    if d==24:b=b[20:-20]
    sync(a)
    np.save(folder/'height.npy',h,allow_pickle=False)
    new,warn,accepted=proposal(old,v,b,n,h,ct.shape,org)
    changed=v&(new!=old).any(-1)
    blank=np.zeros_like(v)
    delta=change.record(old,new,v,blank,warn,2.)
    i=np.unravel_index(np.where(v,np.linalg.norm(new-old,axis=-1),-1.).argmax(),v.shape)
    image=inspect14.snapshot((ct,org,None),new[i],marks=marks,previous=np.where(v[...,None],old,np.nan))
    dest=folder/'review.tifxyz';undo=folder/'undo.tifxyz';redo=folder/'redo.tifxyz'
    rec=io14.write_mesh(dest,new,2.,dict(command='session',model=m,marks=marks.tolist(),review_only=True,
       review_version=1,accepted=accepted),um=site['pitch'],flags=warn,change=delta,proof=image,source_meta=registration(site))
    change.reverse(dest,undo,False)
    change.reverse(undo,redo,True)
    for f,z,flags in [(dest,new,warn),(undo,old,blank),(redo,new,warn)]:check_saved(f,z,v,flags,site)
    result=dict(id=row['id'],trace=j,mesh=rec['mesh_hash'],accepted=accepted,changed=int(changed.sum()),warnings=int(warn.sum()),
      height=sha(folder/'height.npy'),section=read(dest/'section.json')['edges'])
    result['t']=clock()-start
    return result
def receipts(folder,rows):
    items=read(folder/'timing.json')
    require([(x['id'],x['trace'])for x in items]==[(r['id'],j)for r in rows for j in range(6)]and
         np.min(np.diff([0.]+[t['t']for t in items]))>0,'Order or clock')
    return items
def install(a):
    t=clock()
    s,ctrl=base.install(a)
    s['RC14']=recto.load(a.device)
    k=w.META['groups']['original31'][0]
    ct=w.reader(a,k,'volume')
    line=w.inputs(a,k)[0][1]
    for m in ARMS:
        h=experiment.solve(s,geometry(m),ct,line)
        require(np.isfinite(h).any(),'Warmup output')
    sync(a)
    print('Common setup',round(clock()-t,3),ctrl,flush=True)
    return s,ctrl
def run(a,doc,sites):
    s,ctrl=install(a)
    manifest=read(a.out/'source.json')
    cfg=signature(a)
    probe=a.phase=='probe'
    if not probe:lock(a.out/'config.json',cfg)
    logs={}
    for ix,k in enumerate(KEYS):
        for m in np.roll(ARMS,2*ix+1).tolist():
            if (a.out/'pause').exists():return
            folder=a.out/('probe'if probe else 'replay')/k/m
            if not folder.exists():
                tmp=io14.outdir(folder)
                sync(a);start=clock()
                out=[]
                for row,site in zip(doc[k],sites[k],strict=True):
                    require(row['id']==site['id'],'Wrong site')
                    ct=base.cut(a.root,row)
                    for j in range(1 if probe else 6):
                        out.append(visit(a,row,site,ct,j,m,s,tmp,manifest,start))
                    if probe:break
                lock(tmp/'timing.json',out)
                io14.commit(tmp,folder)
            if probe:print(k,m,read(folder/'timing.json')[0],flush=True);continue
            data=receipts(folder,doc[k])
            logs[k+'/'+m]=sha(folder/'timing.json')
            print(k,m,round(data[-1]['t'],3),sum(t['t']<=60 for t in data),
                   sum(t['accepted']for t in data),sum(t['changed']>0 for t in data),flush=True)
        if probe:return
    require(signature(a)==cfg,'Inputs changed during replay')
    lock(a.out/'sealed.json',dict(config=sha(a.out/'config.json'),receipts=logs,control=ctrl))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['make','probe','run','score'])
    for k in ['root','out','cubes','relay','scroll-trace']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    a.inputs=a.root/'crops.json';a.secondary=None;a.fetch=False
    require(__debug__ and sha(a.inputs)==atlas.index()['inputs'],'Input mismatch')
    doc=base.release_inputs(a.root,read(a.inputs))
    sites=atlas.index()['sites']
    w.setup(a)
    if a.phase=='make':make(a,doc,sites)
    elif a.phase=='score':
        from edit_score import score
        score(a,doc,sites)
    else:run(a,doc,sites)
if __name__=='__main__':main()
