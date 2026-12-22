"""Training cases for the recto model. The primary nine objects are fully excluded."""
from pathlib import Path
import sys,argparse,hashlib,re
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import atlas_access as src
from atlas_access import np,read,save,sha,check
from scipy import ndimage as nd
from PIL import Image
import pair_grade
import rc14,fixed14

def manifest():
    doc=read(D/'recto_sites.json')
    rows=doc['sites'];test=set(src.catalog()['sites'])
    held={'PHerc0139','PHerc0257','PHerc0483A'}
    check(len(rows)==77 and len(set(v['key']for v in rows))==77,'Changed recto data')
    seen=set();locations={}
    for r in rows:
        k=r['roll']
        check(k not in test and k!='PHerc0175B' and re.fullmatch(r'PHerc\d{4}[AB]?',k),'Training object overlap')
        check(r['group']==('development'if k in held else'fit'),'Wrong group')
        check(len(r['blocks'])==8 and not set((k,t)for t in r['blocks'])&seen,'Overlapping or incomplete block assignment')
        check(re.fullmatch(k+r'-x\d+-y\d+-z\d+',r['key']) and re.fullmatch(
               r'\d{14}-[0-9.]+um-[0-9.]+m-\d+keV-masked',r['scan']),'Unrecognized source')
        seen.update((k,t)for t in r['blocks'])
        locations.setdefault(k,set()).add(r['group'])
    check(len(locations)==12 and all(len(g)==1 for g in locations.values()),'Object reused')
    check(sum(r['group']=='fit'for r in rows)==57,'Different training count')
    return rows

def load(root,r,fetch,local=None):
    k=r['roll']
    if local is None:
        for f in src.FILES:
            url=src.ATLAS+'/'.join([k,r['scan'],r['key'],f])
            src.ensure_asset(root,url,root/'surfaces'/r['key']/f,r['primary'][f],fetch)
        grid,v=src.grid(root,r)
    else:
        path,raw=local(r)
        check(all(sha(path/f)==r['primary'][f]for f in src.FILES),'Mesh changed')
        meta=read(path/'meta.json')
        check(meta['scan']==r['scan']and meta['scroll']==k and meta['uuid']==r['key']and meta['surface_side']=='recto'
            and meta['grid_step_vx']==2 and meta['voxel_size_um']==r['pitch'],'Bad local index')
        grid=np.stack([np.array(Image.open(path/(f+'.tif')))for f in 'xyz'],-1)
        v=np.asarray(Image.open(path/'mask.tif'))>0
        check(np.array_equal(v,(grid>0).all(-1))and grid.dtype=='f4','Invalid grid')
    ct=np.empty((256,)*3,'u1')
    done=set()
    for b,sig in r['blocks'].items():
        data=raw(b)if local is not None else src.block(root,r,b,fetch)
        check(hashlib.sha256(data).hexdigest()==sig and len(data)==128**3,'CT mismatch')
        start=128*np.array(list(map(int,b.split('/'))))-np.array(r['origin'])[::-1]
        check(set(start)<={0,128} and tuple(start)not in done,'Bad block origin')
        done.add(tuple(start))
        ct[tuple(slice(i,i+128)for i in start)]=np.frombuffer(data,'u1').reshape((128,)*3)
    return ct,grid.astype('f8')-r['origin'],v
def starts(r,g,v):
    key=int(sha_seed(r['key'])[:8],16)
    rng=np.random.default_rng(key)
    center=np.asarray(v.shape)//2
    seq=[]
    for axis in (0,1):
        for dy in [0,-16,16]:
            p=np.stack([np.full(4,dy),np.arange(-12,13,8)],1)
            seq.append(p if axis==0 else p[:,::-1])
    if r['group']=='fit':
        for _ in range(122):
            angle=rng.uniform(0.,np.pi)
            pivot=rng.uniform(-22.,22.,2)
            points=np.arange(-12,13,8)[:,None]*np.array([np.sin(angle),np.cos(angle)])
            seq.append(pivot+points)
    for index,rel in enumerate(seq):
        q=(center+rel).T
        if nd.map_coordinates(v.astype('f4'),q,order=1,prefilter=False).min()<.999999:continue
        line=np.stack([nd.map_coordinates(t,q,order=1,prefilter=False)for t in g.transpose(2,0,1)],-1)
        if line.min()<5 or line.max()>250:continue
        yield index,line
def sha_seed(name):return hashlib.sha256(('recto-cross-26 '+name).encode()).hexdigest()
def frames(ct,g,v,r):
    from collections import Counter
    err=Counter();records=[];ram=0
    tri=pair_grade.triangles(v,g)
    lo=tri.min(1);hi=tri.max(1)
    tri=tri[~((hi<0)|(lo>255)).any(1)]
    for i,line in starts(r,g,v):
        ram+=1
        try:b,n=fixed14.plane(ct,line)
        except ValueError:
            err['plane']+=1;continue
        h,_,multi=pair_grade.intersect(tri,b,n)
        marker=np.linalg.norm(b[32,:,None]-line[None],axis=-1).min(1)<1.e-5
        check(marker.sum()==4,'Unregistered marks')
        if h.shape[1]<17 or h.shape[1]>49:
            err['width']+=1;continue
        if not np.isfinite(h).any():
            err['no target']+=1;continue
        records.append((i,line,n,b[32],(b[33,0]-b[32,0])*.5,h,marker,int(multi.sum())))
    N=len(records)
    check(N>0,'No usable guides for '+r['key'])
    width=np.array([len(t[3])for t in records])
    data=dict(width=width,rail=np.array([t[1]for t in records]),normal=np.array([t[2]for t in records]),
        guide=np.zeros((N,49,3),'f4'),step=np.array([t[4]for t in records]),height=np.full((N,65,49),np.nan,'f4'),
        mark=np.zeros((N,49),bool),index=np.array([t[0]for t in records]),multi=np.array([t[-1]for t in records]))
    for j,(_,_,_,p,_,h,marker,_)in enumerate(records):
        data['guide'][j,:len(p)]=p;data['height'][j,:,:len(p)]=h;data['mark'][j,:len(p)]=marker
    return data,dict(n=N,measured=int(np.isfinite(data['height']).sum()),rays=int(65*width.sum()),
        start_rejected=(128 if r['group']=='fit'else 6)-ram,failures=dict(err),multi=int(data['multi'].sum()))
def binding():
    return dict(data=sha(D/'recto_sites.json'),frames=sha(Path(__file__)),labels=sha(D/'pair_grade.py'),plane=sha(Path(fixed14.__file__)))
def prepare(a,local=None):
    rows=manifest()
    save(a.out/'frames/config.json',binding())
    entries={}
    for r in rows:
        if (a.out/'pause').exists():return
        if a.probe and entries:break
        name=r['key'];folder=a.out/'frames'
        rec=folder/(name+'.json')
        path=rec.with_suffix('.npz')
        if not rec.exists():
            ct,g,v=load(a.root,r,a.fetch,local)
            data,info=frames(ct,g,v,r)
            tmp=path.with_suffix('.partial')
            with tmp.open('xb')as f:np.savez(f,**data)
            tmp.rename(path)
            save(rec,dict(group=r['group'],sha=sha(path),**info))
        result=read(rec)
        check(result['sha']==sha(path)and result['group']==r['group'],'Changed reference heights')
        entries[name]=sha(rec)
        print(name,result['n'],round(result['measured']/result['rays'],4),result['start_rejected'],result['failures'],flush=True)
    if not a.probe:save(a.out/'frames/sealed.json',dict(inputs=entries,config=sha(a.out/'frames/config.json')))
def consume(root,r):
    p=root/'frames'/(r['key']+'.npz')
    cfg=root/'frames/config.json'
    seal=read(root/'frames/sealed.json')
    check(sha(cfg)==seal['config']and binding()==read(cfg)and seal['inputs'][r['key']]==sha(p.with_suffix('.json')),'Source binding changed')
    check(sha(p)==read(p.with_suffix('.json'))['sha'],'Bad heights')
    with np.load(p,allow_pickle=False)as z:return dict(z)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--probe',action='store_true')
    prepare(p.parse_args())
