"""Materialize the 448-cubes or the separate 384-cube replay, optionally one site only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,re,argparse,itertools
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import atlas_access as src
from atlas_access import read,save,sha,check,np
KEYS=['PHerc'+u for u in '0125 0175A 0800 0826 1203 1218 1545 0846A 0846B'.split()]
SOURCE=D/'sheet_sources.json'
REF=D/'sheet_references.json'
def use_replay():
    global SOURCE,REF
    SOURCE=D/'replay384_inputs.json'
    REF=D/'replay384_references.json'
def ids(lo,side=448):
    return {'/'.join(map(str,u))for u in itertools.product(*(range(i//128,(i+side-1)//128+1)for i in lo[::-1]))}
def registry():
    table=read(SOURCE);cases=table['inputs']
    replay=SOURCE.name=='replay384_inputs.json'
    check(replay==(table.get('prior')=='second panel'),'Wrong study registration')
    check(set(cases)==set(KEYS),'Unexpected objects')
    order=0
    for k in KEYS:
        sites=cases[k];used=set();centers=[]
        check(len(sites)==6 if replay else len(sites)<=3,'Object count')
        for r in sites:
            marks=np.asarray(r['marks'])
            lo=np.asarray(r['origin'])
            check(r['id']==order and r['roll']==k and re.fullmatch(r'\d{14}-[0-9.]+um-[0-9.]+m-\d+keV-masked',r['scan']),'Unexpected site')
            side=r.get('side',448)
            check(side==(384 if replay else 448),'Wrong crop size')
            check(marks.shape==(4,3)and np.isfinite(marks).all()and (lo>=0).all()and lo.dtype.kind in 'iu','Wrong clicks')
            center=np.rint(marks.mean(0))
            if replay:
                check((lo%128==0).all()and abs(center-lo-192).max()<=85 and 0<=(marks-lo).min()and
                    (marks-lo).max()<=383,'Wrong replay origin')
            else:check(np.array_equal(lo,center-224),'Wrong origin')
            if replay:
                # The old panel has its own spacing rule. Verify actual physical boxes.
                check(all(np.max(abs(v-lo))>=side for v in centers),'Reused boxes overlap')
                centers.append(lo)
            else:
                check(all(np.linalg.norm(v-marks.mean(0))>=1024. for v in centers),'New centers too close')
                centers.append(marks.mean(0))
            need=ids(lo,side)
            check(set(r['blocks'])==need and not need.intersection(used),'Block coverage')
            used.update(need)
            order+=1
    check(order>0,'No eligible sites')
    return cases
def cut(root,r):
    if any(q is None for q in r['blocks'].values()):return None
    lo=np.asarray(r['origin'])[::-1]
    side=r.get('side',448)
    check(side in (384,448)and set(r['blocks'])==ids(np.asarray(r['origin']),side),'CT support')
    out=np.empty((side,)*3,'u1')
    for k in sorted(r['blocks']):
        data=src.block(root,r,k)
        xyz=128*np.asarray(list(map(int,k.split('/'))))-lo
        low=np.maximum(0,xyz)
        high=np.minimum(side,xyz+128)
        index=lambda start:tuple(slice(i-s,j-s)for i,j,s in zip(low,high,start))
        out[index([0,0,0])]=np.frombuffer(data,'u1').reshape((128,)*3)[index(xyz)]
    return out
def reference(root,r,desc):
    k=r['roll']
    def fetch(key,sigs):
        meta=dict(r,key=key,primary=sigs)
        grid,v=src.grid(root,meta)
        g=grid.astype('f8')-r['origin']
        g[~v]=np.nan
        return g
    a=fetch(desc['key'],desc['primary'])
    y,x=np.asarray(a.shape[:2])//2
    offsets=np.arange(-12,13,8)
    pts=a[y,x+offsets]if desc['axis']==0 else a[y+offsets,x]
    check(np.array_equal(pts,np.asarray(r['marks'])-r['origin']),'Mismatched guide')
    if SOURCE.name=='replay384_inputs.json':
        check(desc['prior_distance']==0 and desc['prior']==r['id'],'Wrong replay source')
    else:check(desc['prior_distance']>=1536.,'Previous chart too close')
    b=fetch(desc['shadow'],desc['other'])if desc['other']else None
    return a,b
def materialize(a):
    if a.replay:use_replay()
    cases=registry()
    if a.phase=='references':
        seal=a.root/'trial/sealed.json'
        check(a.site is None,'Reference replay requires the whole panel')
        check(read(seal)['inputs']==sha(SOURCE)==read(REF)['inputs']and read(seal)['config']==sha(seal.parent/'config.json'),
            'Finish the trial before materializing the references')
        defs=read(REF)['sites']
    with ThreadPoolExecutor(4)as pool:
        matched=0
        for k in KEYS:
            for r in cases[k]:
                i=r['id']
                if a.site is not None and i!=a.site:continue
                matched+=1
                if a.phase=='references':
                    d=defs[str(i)]
                    for name,dig in [(d['key'],d['primary']),(d['shadow'],d['other'])]:
                        if dig is None:continue
                        check(re.fullmatch(k+r'-x\d+-y\d+-z\d+',name)and set(dig)==set(src.FILES),'Unexpected reference')
                        def supply(f):
                            url=src.ATLAS+'/'.join((k,r['scan'],name,f))
                            src.ensure_asset(a.root,url,a.root/'surfaces'/name/f,dig[f],a.fetch)
                        list(pool.map(supply,src.FILES))
                    reference(a.root,r,d)
                else:
                    def provide(b):
                        if r['blocks'][b] is not None:src.block(a.root,r,b,a.fetch)
                    list(pool.map(provide,r['blocks']))
                    if a.phase=='demo':
                        check(a.site is not None and a.out is not None,'Set --site and --out')
                        ct=cut(a.root,r)
                        check(ct is not None,'Unavailable input')
                        a.out.mkdir(exist_ok=False,parents=True)
                        save(a.out/'guide.json',dict(marks=r['marks']))
                        with (a.out/'crop.npz').open('xb')as f:np.savez(f,ct=ct,origin=r['origin'])
                        print('Use --volume',r['scan'][:14],'--um',r['pitch'],'--width 192')
                print(k,i,flush=True)
    check(matched>0,'Site outside registry')
    if a.phase=='references':save(a.root/'revealed.json',dict(source=sha(REF),seal=sha(seal)))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prepare','demo','references'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--site',type=int)
    p.add_argument('--replay',action='store_true',help='Use the retrospective 384-cube study, in its own directory')
    p.add_argument('--out',type=Path)
    materialize(p.parse_args())
