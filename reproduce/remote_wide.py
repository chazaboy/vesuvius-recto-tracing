"""Repeat the independent guides on wider, measured CT support. No coordinates from B."""
from pathlib import Path
import sys,time,argparse,itertools
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import remote_check as base,remote_grade as ev
from remote_check import rc,read,save,check,sha,np,torch,guides14,march14
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import atlas_access as src,sparse14,panorama14 as pan,ink14

class Volume(sparse14.BlockVolume):
    def __init__(self,root,r,values,limit=384):
        r=base.scanned(r,values)
        records=[dict(zyx=list(map(int,k.split('/'))),sha256=v,
                 file='ct/'+r['roll']+'/'+k.replace('/','-')+'.z')for k,v in r['blocks'].items()]
        super().__init__(root/'index.json',records,limit)
        self.proof={}
    def block(self,key):
        if key not in self.index:return None
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        path,sig=self.index[key]
        stat=path.stat()
        data=src.load(path,sig,True)
        s=stat.st_size,stat.st_mtime_ns
        check(self.proof.setdefault(path,s)==s,'CT changed during sampling')
        self.loads+=1
        self.seen[key]=sig
        if len(self.cache)>=self.limit:self.cache.popitem(last=False)
        out=np.frombuffer(data,'u1').reshape((128,)*3)
        self.cache[key]=out
        return out
    def verify(self):
        check(all((p.stat().st_size,p.stat().st_mtime_ns)==s for p,s in self.proof.items()),'CT changed')
        return dict(used=len(self.seen),blocks=len(self.index),loads=self.loads,cache_mib=2*self.limit)

def selection(items):
    valid=[r for r in items if r['tag']['role']!='low']
    def priority(r):
        c=r['complete'];t=r['tag']
        return (-c['allchecks'],-c['most'],-c['clean_v3'],-t['area'],t['uid'],t['idx'],t['arm'])
    found=set();seen=set()
    for r in sorted(valid,key=priority):
        k=r['tag']['roll']
        if k in seen or not r['complete']['allchecks']:continue
        seen.add(k);found.add(r['tag']['name'])
    if not found and valid:found.add(min(valid,key=priority)['tag']['name'])
    return found

def prepare(a):
    plan,rows,blocks=base.requested(a,True)
    results=a.remote/'evidence/summary.json'
    prior=read(results)
    check(prior['plan']['seal']==sha(a.remote/'seal.json'),'Changed earlier geometry')
    selector=prior
    if getattr(a,'recto',False):
        # Take the original two regions irrespective of the new local answers.
        earlier=a.root/'focus/evidence/summary.json'
        selector=read(earlier)
        check(plan['evidence']==sha(earlier),'Original ranking changed')
        check([u['tag']for u in selector['rows']]==[u['tag']for u in prior['rows']],'Earlier high and low sites changed')
    check(selection(selector['rows'])==set(blocks),'Selected sites differ. Review without substitution.')
    plan['remote']=sha(results)
    plan['code']={p.name:sha(p)for p in [Path(__file__),Path(pan.__file__),Path(sparse14.__file__),Path(ev.__file__),Path(src.__file__)]}
    return plan,rows,blocks,{r['tag']['name']:r for r in prior['rows']}

def render(v,g,warning,center,q,n):
    good=np.isfinite(g).all(-1)
    check(good.any(),'No valid mesh')
    pivot=np.argwhere(good)[np.argmin(np.linalg.norm(g[good]-center,axis=1))]
    xyz,norm,visible,_=pan.parameterize(g,good,768,768,pivot)
    pixels,mask=pan.sample_stack((v,v.org,v.cover),xyz,norm,visible)
    known=np.flatnonzero(mask)
    if len(known):
        idx=np.random.default_rng(2655).choice(known,min(128,len(known)),replace=False)
        y=xyz.reshape(-1,3)[idx]-v.org
        z=norm.reshape(-1,3)[idx]
        for d in (-10,0,10):
            value=v.samples((y+d*z)[:,::-1].T,'u1')
            if not np.array_equal(value,pixels[d+10].ravel()[idx]):raise RuntimeError('Sparse CT disagreement')
    ij=np.mgrid[-384:384,-384:384]*.5+pivot[:,None,None]
    flag=nd.map_coordinates(warning.astype('f4'),ij,order=1,prefilter=False,cval=1.)>0
    interior=nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]>24
    check(interior.any(),'No measured interior')
    dist,j=cKDTree(xyz[interior]).query(q)
    eligible=(dist<=4)&(np.sum(norm[interior][j]*n,axis=1)>=.7)
    sub=np.stack(np.unravel_index(np.flatnonzero(interior)[j],mask.shape),-1)
    return dict(ct=pixels,v=mask,warn=flag,inside=interior,ij=sub,distance=dist,eligible=eligible,pivot=pivot)

def build(a,v,t,j,entry,mesh,valid,net,folder):
    t0=time.perf_counter()
    doc=dict(j=j,ok=False)
    target=np.asarray(t['xyz'])
    check(j==entry['index'],'Guide ordering changed')
    if 'marks' not in entry:
        return dict(doc,reason='No recorded guide')
    pts=np.asarray(entry['marks'])
    actual,normal=rc.positions(mesh,valid,np.asarray(entry['ij']))
    check(np.array_equal(pts,actual) and entry['distance']>=72 and np.min(np.linalg.norm(pts-target,axis=1))>=71.998,'Guide changed')
    q,n=rc.positions(mesh,valid,np.mgrid[-8:9,-8:9].reshape(2,-1).T*.5+np.asarray(t['region']['yx']))
    try:
        marks=rc.check_points(pts,(v,v.org,v.cover),5)
        full_precision=getattr(a,'recto',False)
        if full_precision:from curved14 import run as follow
        else:follow=march14.run
        first,flag,_,ca=follow(v,marks,net,width=448,support=v.cover,half=not full_precision)
        if not np.allclose(first[224,::8],marks):raise RuntimeError('Guide did not survive first pass')
        second=guides14.transverse(first,48)
        plane,warn,_,cb=follow(v,second,net,width=384,support=v.cover,half=not full_precision)
        grid,warn,dots=rc.align(plane+v.org,warn,entry['axis'],pts,normal)
        defects=rc.relax.quality(grid)[2]
        for y,x in np.ndindex(2,2):warn[y:y+len(defects),x:x+defects.shape[1]]|=defects
        data=render(v,grid,warn,q[144],q,n)
    except ValueError as err:
        doc.update(reason=str(err))
    else:
        digest=ev.persist(folder/f'{j}.npz',**data,grid=grid,flags=warn,first=first+v.org,
                          first_flags=flag,secondary=second+v.org)
        clear=data['eligible']&~data['warn'][tuple(data['ij'].T)]
        doc.update(ok=True,sha=digest,calls=int(ca+cb),votes=dots,second=len(second),
         available=int(data['eligible'].sum()),no_warning=int(clear.sum()),native_pixels=int(data['v'].sum()),
         center=data['ij'][144].tolist(),bad_cells=int(defects.sum()),warnings=int(warn.sum()))
    doc.update(seconds=time.perf_counter()-t0,CT=v.verify())
    return doc

@torch.inference_mode()
def run(a):
    plan,rows,blocks,old=prepare(a)
    save(a.out/'lock.json',plan)
    receipts={}
    if getattr(a,'recto',False):
        import bent14,recto_action
        net=bent14.LocalModel(recto_action.load(a.device))
    else:net=rc.geometry_model(a.device)
    for t in plan['todo']:
        name=t['name']
        r=rows[t['uid']]
        folder=a.out/name
        mesh,valid=src.grid(a.root,r)
        known=read(a.remote/'seal.json')
        prev=a.remote/(name+'.json')
        check(sha(prev)==known['files'][name]and read(prev)['files']['review.json']==sha(a.remote/name/'review.json'),'Earlier guide changed')
        u=read(a.remote/name/'review.json')
        v=Volume(a.root,r,blocks[name])
        for j,entry in enumerate(u['views']):
            if (a.out/'pause').exists():return
            area=folder/str(j)
            if not area.exists():
                tmp=rc.outdir(area)
                value=build(a,v,t,j,entry,mesh,valid,net,tmp)
                save(tmp/'view.json',value)
                rc.commit(tmp,area)
            value=read(area/'view.json')
            if value['ok']:check(value['sha']==sha(area/f'{j}.npz'),'Changed CT preview')
            receipts[name+'/'+str(j)]=sha(area/'view.json')
            print(name,j,value['ok'],value.get('available'),value.get('no_warning'),value.get('reason'),round(value.get('seconds',0),2),flush=True)
        v.verify()
        del v
    save(a.out/'seal.json',dict(config=sha(a.out/'lock.json'),results=receipts))
def panorama(x,v,net,pitch=None):
    # These maps are only for inspecting structure. The independent registered
    # controls are run below on one original-size window per surface.
    source=v
    if pitch and abs(pitch-8.64)>.01:
        step=8.64/pitch
        w=round(len(v)/step)
        v=ev.resize(v.astype('f8'),w,w)>.999999
        new=np.zeros((21,w,w),'u1')
        for j,p in enumerate(np.arange(-10,11)*step+10):
            lo=int(p);f=p-lo
            z=ev.resize(x[lo]*(1.-f)+x[lo+1]*f,w,w)
            new[j,v]=np.clip(z[v]+.5,1,255).astype('u1')
        x=new
    h=len(v);window=384
    axis=np.sin((np.arange(window)+.5)*np.pi/window)**2
    axis[:16]=axis[-16:]=0
    weight=np.outer(axis,axis).astype('f4')
    total=np.zeros((h,h),'f4');scores=np.zeros((2,h,h),'f4')
    origins=sorted(set(range(0,h-window+1,128))|{h-window})
    for y,t in itertools.product(origins,origins):
        area=np.s_[y:y+window,t:t+window]
        mask=v[area];u=weight*mask
        if not u.any():continue
        z=ink14.measured(x[(slice(None),*area)],mask)
        out=net.run([z[::-1],z])
        check(out.shape==(2,384,384)and np.isfinite(out).all(),'Bad mosaic')
        scores[(slice(None),*area)]+=out*u
        total[area]+=u
    keep=total>0
    prob=scores/np.maximum(total,1.e-10)
    if source.shape!=v.shape:
        keep=source&(ev.resize(keep.astype('f8'),*source.shape)>.999999)
        prob=np.stack([ev.resize(p,*source.shape)for p in prob])
    prob[:,~keep]=0.
    return np.rint(255*prob.clip(0,1)).astype('u1'),keep

def evaluate(a,dst,t,old,r,seal,nets):
    name=t['name'];order=t['order']
    early=[];wide=[];clean=[];available=[]
    for row in old['views']:
        j=row['j']
        p=a.remote/'evidence'/name/f'view-{j}.npz'
        check(sha(p)==old['files'][p.name],'Changed local pass')
        with np.load(p,allow_pickle=False)as data:
            early.append(data['passed']&data['clean']&data['short'])
    prior=np.logical_and.reduce(early)&(len(early)==5)
    check(int(prior[:,order].all(0).sum())==old['complete']['allchecks'],'Earlier intersection changed')
    check(int((prior[:,order]).sum(0).max())==old['complete']['most'],'Earlier network count changed')
    views=[]
    for j in range(4):
        key=name+'/'+str(j)
        if key not in seal['results']:continue
        folder=a.out/name/str(j)
        check(sha(folder/'view.json')==seal['results'][key],'Changed view receipt')
        meta=read(folder/'view.json')
        if not meta['ok']:continue
        file=folder/f'{j}.npz'
        check(sha(file)==meta['sha'],'Changed wide view')
        with np.load(file,allow_pickle=False)as rec:
            z={k:rec[k]for k in ['v','ct','inside','warn','ij','eligible']}
        full=z['ij']
        uv=full-192
        inframe=((uv>=0)&(uv<384)).all(1)
        ids=tuple(np.clip(uv,0,383).T)
        orig=tuple(full.T)
        cut=np.s_[192:576,192:576]
        good=z['eligible']&inframe&z['inside'][orig]
        clear=good&~z['warn'][orig]
        m=z['v'][cut];pix=z['ct'][(slice(None),*cut)]
        inner=nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]>24
        pixels=np.pad(np.where(m,np.maximum(pix,1),np.uint8(0)),((2,2),(0,0),(0,0)))
        sets=[];masks=[];passed=[];values=[]
        for k in ev.NAMES:
            pitch=r['pitch']if k=='ink864'else None
            fields,known=ev.fields(nets[k],dict(pixels=pixels,v=m),pitch)
            result=(ev.local.direction(fields)&known&inner)[:,ids[0],ids[1]]&good
            values.append(fields[:,:,ids[0],ids[1]])
            passed.append(result)
            qc,seen=panorama(z['ct'],z['v'],nets[k],pitch)
            sets.append(qc);masks.append(seen)
        p=np.stack(passed)
        digest=ev.persist(dst/f'window-{j}.npz',passed=p,clear=clear,correspondence=good,
              local=np.stack(values),panorama=np.stack(sets),seen=np.stack(masks))
        views.append(dict(j=j,same=p[:,order].sum(1).tolist(),opposite=p[:,1-order].sum(1).tolist(),
            clean=int(clear.sum()),eligible=int(good.sum()),sha=digest))
        wide.append(p);clean.append(clear);available.append(good)
    valid=len(wide)==4
    merged=np.logical_and.reduce(wide) if valid else np.zeros_like(prior)
    clear=np.logical_and.reduce(clean) if valid else np.zeros(289,bool)
    support=np.logical_and.reduce(available)if valid else np.zeros(289,bool)
    alltests=prior&merged&clear
    final=alltests[:,order].all(0)
    confirmation=dict(eligible=int(support.sum()),clear=int(clear.sum()),earlier=int(prior[:,order].all(0).sum()),
        wide=merged[:,order].sum(1).tolist(),opposite=merged[:,1-order].sum(1).tolist(),clean=(merged[:,order]&clear).sum(1).tolist(),
        prior=prior[:,order].sum(1).tolist(),complete=alltests[:,order].sum(1).tolist(),allchecks=int(final.sum()),
        most=int(alltests[:,order].sum(0).max()),largest=ev.local.big(final.reshape(17,17)))
    return dict(name=name,tag=old['tag'],views=views,result=confirmation)

@torch.inference_mode()
def grade(a):
    plan,rows,blocks,old=prepare(a)
    seal=read(a.out/'seal.json')
    check(sha(a.out/'lock.json')==seal['config']and read(a.out/'lock.json')==plan,'Changed wide inputs')
    nets,hashes=ev.networks(a)
    folder=a.out/'evidence'
    cfg=dict(geometry=sha(a.out/'seal.json'),nets=hashes)
    save(folder/'config.json',cfg)
    out=[]
    for t in plan['todo']:
        if (a.out/'pause').exists():return
        name=t['name']
        dst=folder/name
        if not dst.exists():
            tick=time.perf_counter()
            tmp=rc.outdir(dst)
            rec=evaluate(a,tmp,t,old[name],rows[t['uid']],seal,nets)
            rec['seconds']=time.perf_counter()-tick
            save(tmp/'scores.json',rec)
            rc.commit(tmp,dst)
        rec=read(dst/'scores.json')
        for e in rec['views']:check(sha(dst/('window-'+str(e['j'])+'.npz'))==e['sha'],'Changed panorama')
        out.append(rec)
        print(name,len(rec['views']),rec['result'],flush=True)
    save(folder/'summary.json',dict(config=cfg,rows=out))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('run','grade'))
    p.add_argument('--device',default='cuda',choices=('cpu','cuda'))
    for k in ['root','active','remote','out','weights','ink864']:
        p.add_argument('--'+k,type=Path,required=k not in ('weights','ink864'))
    a=p.parse_args()
    check(__debug__,'Use Python without -O')
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    if a.phase=='run':run(a)
    else:grade(a)
if __name__=='__main__':main()
