"""Reproduce single-tile CT and marked solutions for training and development, not testing."""
from pathlib import Path
from types import SimpleNamespace
import sys,argparse,time
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import recto_data as data,panel6_data as panel,scatter_profile as profile
from recto_data import check,save,read,sha,np,pair_grade
from io14 import outdir,commit
def cases(mods,ct,xyz,known,rec,folder):
    """Keep upstream conventions in local ZYX and the ATLAS reference in XYZ."""
    span,tie,slope=mods.ink_span,mods.ink_tie,mods.ink_slope
    obj=span.Span(np.array([rec['origin'][::-1]]),[span.tile(ct)])
    full=known & ((xyz>=24)&(xyz<=231)).all(-1)
    points=xyz[full][:,::-1].astype(float)
    check(len(points)>=3,'Not enough within-volume reference')
    sample=mods.pick(points,3)
    # Use the scarce three-mark trial and a longer, independent one-mark run.
    vol=slope.pack(obj,lambda i:slope.tensor(ct))
    tri=pair_grade.triangles(known,xyz)
    tri=tri[~((tri.max(1)<0)|(tri.min(1)>255)).any(1)]
    out={}
    for count in [1,3]:
        marks=points[sample[:count]]
        try:
            mesh=tie.solve(obj,marks)
            base,info=slope.refine(obj,mesh,marks,vol)
        except ValueError as e:
            out[str(count)]=dict(attempt=len(points),error=str(e))
            continue
        seats=tie.chart(obj,marks)[1]
        check(tie.residual(base,seats,marks).max()<=.02,'Mismatch at mark')
        ok=np.isfinite(base).all(-1)
        y=np.full(ok.shape,np.nan,'f4')
        heights,_,multi=pair_grade.intersect(tri,base[ok][:,None,::-1],obj.ax[2,::-1])
        y[ok]=heights[:,0]
        x=profile.sample(obj,[ct],base,marks)
        check(np.array_equal(profile.active(x)[...,40],ok)and np.isfinite(y).any(),'Profile/atlas mismatch')
        f=folder/('case'+str(count)+'.npz')
        params={k:getattr(obj,k)for k in ('ax','shift','size','origins','base','center','starts')}
        if rec['group']=='development':params.update(reference=xyz[full],where=np.argwhere(full),shape=full.shape)
        with f.open('xb')as fp:np.savez(fp,**params,mesh=base,marks=marks,depth=y,**x)
        t=abs(y[np.isfinite(y)])
        out[str(count)]=dict(attempt=len(points),measured=len(t),supported=int(ok.sum()),
            above4=int((t>4).sum()),above12=int((t>12).sum()),above24=int((t>24).sum()),
            multiple=int(multi.sum()),sha=sha(f),slope=info)
    return out
def signature(mods):
    return dict(solver=mods.version,source={p.name:sha(p)for p in [Path(__file__),Path(profile.__file__),
                Path(data.__file__),Path(pair_grade.__file__),D/'recto_sites.json',Path(panel.__file__)]})
def prepare(a,local=None):
    start=time.perf_counter()
    mods=panel.module(a.layers)
    save(a.out/'config.json',signature(mods))
    table={}
    items=sorted(data.manifest(),key=lambda q:q['group']!='development')
    for i,r in enumerate(items):
        if (a.out/'pause').exists():return
        key=r['key']
        dest=a.out/key
        if not dest.exists():
            ct,grid,seen=data.load(a.root,r,False,local)
            tmp=outdir(dest)
            note=cases(mods,ct,grid,seen,r,tmp)
            save(tmp/'receipt.json',dict(cases=note,group=r['group'],roll=r['roll']))
            commit(tmp,dest)
            del ct,grid
        row=read(dest/'receipt.json')
        table[key]=sha(dest/'receipt.json')
        print(i+1,key,[(j,t.get('measured',0),t.get('above4',0),t.get('error',''))for j,t in row['cases'].items()],
              round(time.perf_counter()-start,1),flush=True)
        if i==19:save(a.out/'development.json',dict(config=sha(a.out/'config.json'),records=table))
        if a.probe and i>=1:return
    check(read(a.out/'config.json')==signature(mods),'Modified data generation')
    save(a.out/'sealed.json',dict(config=sha(a.out/'config.json'),records=table))
def loaded(folder,group):
    check(group in ('development','fit'),'Bad partition')
    seal=read(folder/('development.json'if group=='development'else'sealed.json'))
    check(sha(folder/'config.json')==seal['config'],'Unbound cases')
    for r in data.manifest():
        if r['group']!=group:continue
        k=r['key'];p=folder/k
        check(sha(p/'receipt.json')==seal['records'][k],'Unregistered training case')
        rec=read(p/'receipt.json')
        check(rec['group']==group and rec['roll']==r['roll'],'Data leakage')
        for count,item in rec['cases'].items():
            if 'error'in item:
                yield r,count,item,None
                continue
            file=p/('case'+count+'.npz')
            check(sha(file)==item['sha'],'Changed profile')
            with np.load(file,allow_pickle=False)as q:part=dict(q)
            yield r,count,item,part
def frame(case,mods):
    obj=mods.ink_span.Span.__new__(mods.ink_span.Span)
    for k in ('ax','shift','size','origins','base','center','starts'):setattr(obj,k,case[k])
    return obj
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','out','layers'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--probe',action='store_true')
    prepare(p.parse_args())
