"""Register four re-traces against the same original XYZ points, including negative controls."""
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import time,hashlib
from remote_check import D,rc,read,save,check,sha,np,torch,validated,scanned,getcube
import atlas_access as source, survey_local as local,survey_support as sup,ink14

NAMES=('v3','v4','argus','ink864')
INK='0d595490692be9b3d0f3a512e5d96f3784e8ce43e5b0ed91ba1020315f07dc6f'
def networks(a):
    from safetensors.torch import load_file
    check(a.ink864 and sha(a.ink864)==INK,'Use inkfond_held0841_A.safetensors')
    paths=ink14.checkpoints(a.weights,NAMES[:3])
    nets=ink14.engines(paths,a.device,False)
    w=load_file(str(a.ink864),device='cpu')
    check(len(w)==508 and all(k.startswith('model.')for k in w),'Unknown Ink864 file')
    weights={k[6:]:v.to(a.device)for k,v in w.items()if '.all_modules.'not in k}
    check(len(weights)==264 and sum(x.numel()for x in weights.values())==34546498,'Ink864 architecture')
    nets['ink864']=ink14.Engine(SimpleNamespace(w=weights,device=torch.device(a.device)),
                               'fp16'if a.device=='cuda'else'fp32',4)
    return nets,dict(ink864=INK,**{n:sha(path)for n,path in paths.items()})
def resize(a,h,w):
    n,m=a.shape
    def axis(src,dst):
        p=np.clip((np.arange(dst,dtype='f8')+.5)*src/dst-.5,0,src-1)
        lo=np.floor(p).astype('i4')
        return lo,np.minimum(src-1,lo+1),p-lo
    l,r,c=axis(m,w);u,v,t=axis(n,h)
    f=a[:,l]*(1.-c)+a[:,r]*c
    return f[u]*(1.-t[:,None])+f[v]*t[:,None]
def match_pitch(z,pitch):
    x,v=z['pixels'],z['v']
    step=8.64/pitch
    h,w=[round(q/step)for q in v.shape]
    mask=resize(v.astype('f8'),h,w)>.999999
    known=v&(resize(mask.astype('f8'),*v.shape)>.999999)
    full=np.zeros((21,h,w),'u1')
    for j,r in enumerate(np.arange(-10,11)*step+12):
        low=int(r);f=r-low
        y=resize(x[low]*(1.-f)+x[low+1]*f,h,w)
        full[j,mask]=np.clip(y[mask]+.5,1,255).astype('u1')
    y,x=(h-384)//2,(w-384)//2
    cut=np.s_[y:y+384,x:x+384]
    a=np.pad(full[(slice(None),*cut)],((2,2),(0,0),(0,0)))
    inside=np.zeros_like(mask);inside[cut]=mask[cut]
    active=known&(resize(inside.astype('f8'),*v.shape)>.99999)
    return a,mask[cut],active,cut,mask.shape
def fields(net,z,scale=None):
    v=z['v'];out=np.zeros((5,2,*v.shape),'u1')
    if not v.any():return out,v
    if not scale or abs(scale-8.64)<.01:return local.predict('rc14',net,z['pixels'],v,2/3)[0],v
    x,m,active,cut,shape=match_pitch(z,scale)
    if not m.any():return out,np.zeros_like(v)
    data=local.predict('rc14',net,x,m,2/3)[0]
    for u,i in np.ndindex(5,2):
        y=np.zeros(shape,float);y[cut]=data[u,i]
        out[u,i,active]=np.rint(resize(y,*v.shape)[active]).astype('u1')
    return out,active
def original(a,row,t,q):
    loc=a.active/row['roll']
    y,x=t['yx']
    off=np.mgrid[-8:9,-8:9].reshape(2,-1).T
    roi=np.ravel_multi_index(tuple((off+[y,x]).T),(384,384))
    base,_=sup.render_now(row,a.root)
    base['p']+=base['offset']
    base['warn']=np.zeros_like(base['v'])
    check(base['v'].ravel()[roi].all()and np.linalg.norm(q-base['p'].reshape(-1,3)[roi],axis=1).max()<.002,
         'Anchor transform changed')
    del base['ct']
    def selected(arm):
        path=loc/arm/(str(t['uid'])+'.npz')
        doc=read(path.with_suffix('.json'))
        check(hashlib.sha256(base['pixels'].tobytes()).hexdigest()==doc['raw'] and sha(path)==doc['sha'],'Different control')
        return path
    with np.load(selected('rc14'))as z:reference=z['fields']
    with np.load(selected(t['arm']))as z:
        at=z['at']
        good=np.isin(roi,at)
        idx=np.searchsorted(at,roi[good])
        check(np.array_equal(at[idx],roi[good]),'Different original position')
        earlier=local.direction(z['fields']).reshape(2,-1)[:,roi]&good
        for j in (0,1):
            # The early check kept a 1-D list of core indices, not a full image.
            sparse=z[f'f{j}']
            check(sparse.shape==(5,2,len(at)),'Unregistered early predictions')
            yes=local.direction(sparse[...,None])[:,:,0][:,idx]&z[f'good{j}'][idx]
            earlier[:,good]&=yes
        check(int(earlier.any(0).sum())==t['stable'],'Short support changed')
    return base,roi,earlier,reference
def registered(src,j,c,data,q,n):
    with np.load(src/f'raw-{j}.npz')as z:g=z['xyz']
    tile,v,xyz,normals=rc.tile(g,c,data)
    with np.load(src/f'window-{j}.npz')as z:
        check(np.array_equal(z['ct'],tile)and np.array_equal(z['valid'],v),'Rendering changed')
        inside=z['inside'];good=z['supported'];dist=z['distance']
    keys=np.flatnonzero(inside)
    d,u=cKDTree(xyz.reshape(-1,3)[keys]).query(q)
    idx=keys[u]
    check(np.array_equal(good,(d<=4)&((normals.reshape(-1,3)[idx]*n).sum(1)>=.7))and np.allclose(d,dist),'Invalid registration')
    flag=np.asarray(Image.open(src/f'view-{j}.tifxyz/check.png'))>0
    check(flag.shape==g.shape[:2],'Flag dimensions')
    valid=np.isfinite(g).all(-1)
    ctr=np.argwhere(valid)[np.linalg.norm(g[valid]-c,axis=1).argmin()]
    uv=np.mgrid[-192:192,-192:192]*.5+ctr[:,None,None]
    warn=nd.map_coordinates(flag.astype('f4'),uv,order=1,prefilter=False,cval=1.)>0
    pix=np.pad(np.where(v,np.maximum(tile,1),np.uint8(0)),((2,2),(0,0),(0,0)))
    return dict(p=xyz,n=normals,v=v,inside=inside,pixels=pix,warn=warn),idx,good,dist
def persist(dest,**arrays):
    with dest.open('xb')as f:np.savez_compressed(f,**arrays)
    with np.load(dest,allow_pickle=False)as z:
        check(all(np.array_equal(z[k],v,equal_nan=True)for k,v in arrays.items()),'Changed array')
    return sha(dest)
def evaluate(a,t,row,blocks,src,dest,nets):
    start=time.perf_counter()
    readback=read(src/'review.json')
    grid,v=source.grid(a.root,row)
    loc=np.mgrid[-8:9,-8:9].reshape(2,-1).T
    q,n=rc.positions(grid,v,loc*.5+np.asarray(t['region']['yx']))
    center=np.array(readback['target'])
    check(np.linalg.norm(q[144]-center)<.002,'Wrong center')
    z0,roi,earlier,ref=original(a,row,t,q)
    ct,measured,origin=getcube(scanned(row,blocks),a.root)
    data=ct,origin,measured
    votes=[];clean=[];covered=[];logs=[];files={}
    order=t['order']
    for j in range(-1,4):
        if j==-1:z=z0;idx=roi;good=np.ones(289,bool);dist=np.zeros(289)
        elif j>=len(readback['views'])or not readback['views'][j]['success']:continue
        else:z,idx,good,dist=registered(src,j,center,data,q,n)
        clear=good&~z['warn'].ravel()[idx]
        scores=[];support=[];passed=[]
        for key in NAMES:
            f,k=fields(nets[key],z,row['pitch']if key=='ink864'else None)
            if j==-1 and key=='v3':check(np.array_equal(ref,f),'Different V3 reference output')
            yes=(local.direction(f)&k&z['inside']).reshape(2,-1)[:,idx]&good
            scores.append(f);support.append(k);passed.append(yes)
        current=np.stack(passed);votes.append(current)
        clean.append(clear);covered.append(good)
        p=dest/f'view-{j}.npz'
        files[p.name]=persist(p,scores=np.stack(scores),known=np.stack(support),passed=current,ctr=z['pixels'][12],
                      warning=z['warn'],valid=z['v'],interior=z['inside'],q=idx,eligible=good,clean=clear,distance=dist,short=earlier)
        logs.append(dict(j=j,available=int(good.sum()),clean=int(clear.sum()),pixels=int(z['inside'].sum()),
            same=current[:,order].sum(1).tolist(),opposite=current[:,1-order].sum(1).tolist(),all4=int(current[:,order].all(0).sum())))
    result=dict(tag={k:v for k,v in t.items()if k!='region'},order=order,pitch=row['pitch'],views=logs,files=files)
    for name,include in [('available',True),('complete',len(votes)==5)]:
        v=np.logical_and.reduce(votes)&include
        ok=np.logical_and.reduce(covered)&include
        m=np.logical_and.reduce(clean)&include
        confirm=v[:,order].all(0)
        joint=confirm&m&earlier[order]
        result[name]=dict(pos=int(ok.sum()),clean=int(m.sum()),same=v[:,order].sum(1).tolist(),
            opposite=v[:,1-order].sum(1).tolist(),all4=int(confirm.sum()),clear=int((confirm&m).sum()),
            allchecks=int(joint.sum()),largest=local.big(joint.reshape(17,17)),short_in_order=int(earlier[order].sum()),
            most=int((v[:,order]&m&earlier[order]).sum(0).max()),clean_v3=int((v[0,order]&m&earlier[order]).sum()))
    result['seconds']=time.perf_counter()-start
    return result
@torch.inference_mode()
def grade(a):
    plan,rows,blocks=validated(a)
    folder=a.out/'evidence';folder.mkdir(exist_ok=True)
    nets,digests=networks(a)
    config=dict(seal=sha(a.out/'seal.json'),models=digests,
                code={p.name:sha(p)for p in [Path(__file__),Path(ink14.__file__),Path(local.__file__),Path(sup.__file__)]})
    save(folder/'config.json',config)
    entries=[]
    for t in plan['todo']:
        if (a.out/'pause').exists():return
        name=t['name'];dest=folder/name
        if not dest.exists():
            tmp=rc.outdir(dest)
            result=evaluate(a,t,rows[t['uid']],blocks[name],a.out/name,tmp,nets)
            save(tmp/'scores.json',result)
            rc.commit(tmp,dest)
        record=read(dest/'scores.json')
        check(record['tag']['name']==name and all(sha(dest/k)==h for k,h in record['files'].items()),'Unexpected evidence')
        entries.append(record)
        print(name,len(record['views'])-1,record['views'][0]['same'],record['complete']['same'],
              record['complete']['all4'],record['complete']['allchecks'],flush=True)
    save(folder/'summary.json',dict(plan=config,rows=entries))
