"""Falsification checks on a single off-center response. See RESPONSE.md before interpretation."""
from pathlib import Path
import sys,argparse
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent),str(D.parent/'core14'),str(D.parent/'legacy13')]
import remote_wide as wide, remote_grade as ev, map_context as common
import sheet_measure as measure,atlas_access as src,panorama14 as pan
from remote_wide import read,save,check,sha,np,torch,nd
NAME='014-1-joint-RC14'
SIZE=768
def publication(a,key='arc'):
    base=a.root/('common_'+key)
    summary=read(base/'summary.json')
    check(summary['code']==sha(Path(common.__file__))and summary['protocol']==sha(D/'CONTEXT.md'),'Different mapping')
    record=next(s for s in summary['studies']if s['name']==NAME)
    check(record['tag']=='PHerc0800'and record['order']==0 and abs(record['pitch']-8.64)<1.e-5,'Wrong original')
    f=base/(NAME+'.npz')
    check(sha(f)==record['sha'],'Changed common field')
    return record,f
def allocation(a):
    doc,f=publication(a)
    with np.load(f,allow_pickle=False)as z:
        maps=z['fields']
        eligible=z['shared']
        ok=((maps[:,:,0]>=128)&(maps[:,:,1]<128)).all((0,1))&eligible
    labels,n=nd.label(ok,np.ones((3,3),'u1'))
    size=np.bincount(labels.ravel())[1:]
    check(ok.sum()==953 and size.max()==855 and n==7,'Different region')
    main=labels==size.argmax()+1
    coords=np.stack(np.where(main),1)
    center=coords[np.argmin(np.linalg.norm(coords-coords.mean(0),axis=1))]
    return doc,f,eligible,ok,main,center
def persisted(p,**values):
    with p.open('xb')as f:np.savez_compressed(f,**values)
    with np.load(p,allow_pickle=False)as z:
        for k,v in values.items():check(np.array_equal(z[k],v,equal_nan=True),'Readback')
    return sha(p)
def references(a,doc):
    r=next(s for s in read(D/'replication_sites.json')['sites'][doc['tag']]if s['id']==14)
    g,v=src.grid(a.root,r)
    p,n,mask,c=pan.parameterize(g,v,SIZE,SIZE,doc['chart_xy'][::-1])
    plan=read(D/'focus_wide_blocks.json')
    check(14==plan['sites'][NAME]['uid'],'Different anchor')
    vol=wide.Volume(a.root,r,plan['blocks'][NAME])
    return p,n,mask,vol,r
def stats(v):
    if not len(v):return dict(n=0)
    q=np.percentile(v,[5,50,95,99])
    return dict(n=len(v),p05=q[0],median=q[1],p95=q[2],p99=q[3],maximum=float(v.max()))
def compare_ct(data,targets,ring,inside):
    results={}
    cs=data.astype('f4')
    for k,x in [('middle',cs[10]),('peak',cs.max(0)),('gradient',abs(np.diff(cs,axis=0)).max(0))]:
        b=x[ring&inside]
        r=results[k]=dict(ring=stats(b),selected=stats(x[targets&inside]))
        if len(b):r['above_ring_95']=float((x[targets&inside]>r['ring']['p95']).mean())
    return results
def reference(a):
    doc,file,eligible,take,main,center=allocation(a)
    p,n,m,vol,r=references(a,doc)
    check(not (take&~m).any(),'Ineligible sample')
    distance=nd.distance_transform_edt(~take)
    ring=(distance>=24)&(distance<=64)&eligible
    ct,valid=pan.sample_stack((vol,vol.org,vol.cover),p,n,m)
    inside=nd.distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]>24
    xyz=p[take];norm=n[take]
    desc=read(D/'replication_second.json')['14']
    bg,bv=src.grid(a.root,dict(r,key=desc['name'],primary=desc['hashes']))
    b=bg.astype('f8');b[~bv]=np.nan
    test=measure.Hits(a.library)(*measure.surface(b),xyz,norm)
    reliable=test.unique&(abs(test.near)>=12)&(abs(test.near)<=56)&(test.cos>=.7)
    ready=inside&valid
    result=dict(fixed=sha(file),roll=doc['tag'],protocol=sha(D/'RESPONSE.md'),source=sha(Path(__file__)),
               mapped=int(eligible.sum()),positive=int(take.sum()),main=int(main.sum()),
               inside=int(ready[take].sum()),ring=int(ring.sum()),selected=center.tolist(),
               chosen=p[tuple(center)].tolist(),normal=n[tuple(center)].tolist(),
               unique=int(test.unique.sum()),competing=int(reliable.sum()),gap=stats(abs(test.near[reliable])),
               levels=compare_ct(ct,take,ring,ready),ct=vol.verify())
    if reliable.any():
        # Comparison is an intensity control along A normals. B never determines a score or a location.
        at=np.zeros_like(take);at[take]=reliable
        coords=p.copy()
        coords[at]+=test.near[reliable,None]*n[at]
        opposite,seen=pan.sample_stack((vol,vol.org,vol.cover),coords,n,at)
        result['competitor_level']=stats(opposite[10][seen])
        result['target_matched_level']=stats(ct[10][seen&ready])
    raw=a.out/'reference.npz'
    a.out.mkdir(parents=True,exist_ok=True)
    idx=np.arange(take.size,dtype='i4').reshape(take.shape);idx[~ready]=-1
    result['data']=persisted(raw,ct=ct,v=valid,sample=idx,selected=take,main=main,
         normals=n[take],xyz=p[take],ring=ring,separation=test.near,competitor=reliable)
    save(a.out/'reference.json',result)
    print(result,flush=True)
def fresh(a):
    f=a.out/'reference.json'
    rec=read(f)
    check(rec['protocol']==sha(D/'RESPONSE.md')and rec['source']==sha(Path(__file__))and rec['data']==sha(a.out/'reference.npz'),'Control changed')
    with np.load(a.out/'reference.npz',allow_pickle=False)as z:
        return rec,z['selected'],z['main']
def input_views(a,rec):
    with np.load(a.out/'reference.npz',allow_pickle=False)as src:
        yield 'original',src['ct'],src['v'],src['sample'],rec['data']
    for k in ('arc','recto'):
        sub=a.root/('focus_wide'if k=='arc'else'focus_recto_wide')
        doc,file=publication(a,k)
        with np.load(file,allow_pickle=False)as z:
            indices=z['sample']
        seal=read(sub/'seal.json')
        for j,index in enumerate(indices):
            base=sub/NAME/str(j)
            proof=read(base/'view.json')
            p=base/(str(j)+'.npz')
            check(sha(base/'view.json')==seal['results'][NAME+'/'+str(j)]and sha(p)==proof['sha'],'New CT')
            with np.load(p,allow_pickle=False)as data:
                yield k+str(j),data['ct'],data['v'],index,proof['sha']
def center_for(index,target,take):
    # With an unobserved center, translate from the nearest measurable position in A.
    # This chooses a window only. The missing score remains missing.
    k=np.stack(np.where((index>=0)&take),1)
    if not len(k):k=np.stack(np.where(index>=0),1)
    if not len(k):return np.asarray([384,384])
    a=k[np.argmin(np.linalg.norm(k-target,axis=1))]
    q=np.array(np.unravel_index(index[tuple(a)],index.shape))
    return q+(target-a)
def offsets(center):
    used=set()
    for shift in [[0,0],[-48,0],[48,0],[0,-48],[0,48]]:
        lo=np.clip(center+np.array(shift)-192,0,384)
        if tuple(lo)not in used:
            yield lo
            used.add(tuple(lo))
def evaluate(data,valid,index,center,take,nets):
    flat=index[take]
    n=len(flat);uv=np.stack(np.unravel_index(np.maximum(flat,0),valid.shape),1)
    results=[];rois=[];origins=[]
    for lo in offsets(center):
        r,c=lo
        sl=np.s_[r:r+384,c:c+384]
        raw=data[(slice(None),*sl)]
        v=valid[sl]
        x=np.pad(raw,((2,2),(0,0),(0,0)))
        inner=nd.distance_transform_edt(np.pad(v,1))[1:-1,1:-1]>24
        local=uv-lo
        idx=(flat>=0)&(local>=0).all(1)&(local<384).all(1)
        which=np.flatnonzero(idx)
        idx[which]&=inner[tuple(local[which].T)]
        f=np.zeros((4,5,2,n),'u1')
        for i,m in enumerate(ev.NAMES):
            if not idx.any():break
            y,known=ev.fields(nets[m],dict(pixels=x,v=v))
            where=tuple(local[idx].T)
            check(known[where].all(),'Missing 8.64 um coverage')
            f[i][:,:,idx]=y[(slice(None),slice(None),*where)]
        results.append(f);rois.append(idx);origins.append(lo)
    return np.stack(results),np.stack(rois),np.stack(origins),flat
@torch.inference_mode()
def run(a):
    rec,take,main=fresh(a)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    nets,weights=ev.networks(a)
    out=a.out/'measured'
    config=dict(nets=weights,region=sha(a.out/'reference.json'),protocol=rec['protocol'],
           model=sha(Path(ev.__file__)),logic=sha(Path(ev.local.__file__)),arc=sha(a.root/'common_arc/summary.json'),
           recto=sha(a.root/'common_recto/summary.json'),device=a.device,version=str(torch.__version__))
    save(out/'settings.json',config)
    jobs={}
    for label,data,valid,index,key in input_views(a,rec):
        if (a.out/'pause').exists():return
        p=out/(label+'.npz');log=out/(label+'.json')
        if not log.exists():
            center=center_for(index,np.array(rec['selected']),take)
            f,v,lo,flat=evaluate(data,valid,index,center,take,nets)
            s=persisted(p,scores=f,visible=v,origins=lo,flat=flat)
            save(log,dict(view=key,source=sha(out/'settings.json'),fields=s,center=center.tolist(),regions=lo.tolist()))
        proof=read(log)
        check(proof['view']==key and proof['fields']==sha(p) and proof['source']==sha(out/'settings.json'),'Different view')
        jobs[label]=sha(log)
        print(label,len(proof['regions']),'frames',flush=True)
    check(len(jobs)==9,'Views missing')
    save(out/'sealed.json',dict(settings=sha(out/'settings.json'),jobs=jobs))
def summarize(a):
    info,take,main=fresh(a)
    root=a.out/'measured'
    data=read(root/'sealed.json')
    check(sha(root/'settings.json')==data['settings']and read(root/'settings.json')['region']==sha(a.out/'reference.json'),'Wrong source')
    rows={};items={}
    for name,stamp in data['jobs'].items():
        p=root/(name+'.npz');d=root/(name+'.json')
        check(sha(d)==stamp and read(d)['fields']==sha(p),'Changed predictions')
        with np.load(p,allow_pickle=False)as src:
            f=src['scores'];seen=src['visible'];flat=src['flat']
        raw=((f[:,:,0,0]>=128)&(f[:,:,0,1]<128))
        depth=((f[:,:,:4,0]>=128)&(f[:,:,:4,1]<128)).all(2)
        full=depth&(f[:,:,4,0]<128)
        for j in range(len(f)):
            for m in range(4):
                from_trial=ev.local.direction(f[j,m,:,:,None,:])[0,0]
                check(np.array_equal(from_trial,full[j,m]),'Different perturbation rule')
        one=dict(support=seen,ordered=raw.all(1)&seen,depth=depth.all(1)&seen,
                 controls=full.all(1)&seen,reversed=((f[:,:,0,1]>=128)&(f[:,:,0,0]<128)).all(1)&seen)
        one.update({k:full[:,j]&seen for j,k in enumerate(ev.NAMES)})
        items[name]={key:v[0]for key,v in one.items()}
        items[name].update({'shift_'+k:y.all(0)for k,y in one.items()})
        q=rows[name]=dict(frames=len(f),distinct=int(len(np.unique(flat[flat>=0]))))
        q['centers']=[int(x)for x in (raw&seen[:,None]).all(1).sum(1)]
        q['controls']=[int(x)for x in (full&seen[:,None]).all(1).sum(1)]
    groups=dict(original=['original'],arc=['arc'+str(j)for j in range(4)],recto=['recto'+str(j)for j in range(4)])
    groups.update(all=list(items))
    book={}
    for section,names in groups.items():
        report=book[section]={}
        for key in items[names[0]]:
            keep=np.logical_and.reduce([items[q][key]for q in names])
            whole=np.zeros_like(take);whole[take]=keep
            report[key]=dict(pixels=int(keep.sum()),main=int(whole[main].sum()),largest=common.describe(whole)['largest'])
        print(section,*[report[s]['pixels']for s in ('support','ordered','depth','controls','shift_support','shift_controls','reversed')],flush=True)
    save(a.out/'summary.json',dict(views=rows,tests=book,source=sha(a.out/'reference.json'),sealed=sha(root/'sealed.json')))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['reference','run','score'])
    for k in ['root','out','weights','ink864','library']:p.add_argument('--'+k,type=Path,required=k in ['root','out'])
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    {'reference':reference,'run':run,'score':summarize}[a.phase](a)
if __name__=='__main__':main()
