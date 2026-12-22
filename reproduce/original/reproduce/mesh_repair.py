"""Apply a proposed registered surface to independently parameterized TIFXYZ outputs."""
from pathlib import Path
from time import perf_counter
import sys,argparse
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent),str(D.parent/'core14'),str(D.parent/'legacy13')]
import sheet_measure as metric,sheet_assets as src,project14 as project,mesh_change14 as change
from sheet_assets import read,save,check,sha,np
from pair_grade import add
import recto_data as room
ARMS=['Slope','Mounted','Arc','Unchanged']
def site(hits,grid,b,axis,pitch,size,marks,methods,origin):
    width,far=(80,48)if size==256 else(176,96)
    ref=metric.domain(hits,grid,b,axis,pitch,(size,)*3,width,far)
    masks={};details={}
    def absolute(g):
        v=np.isfinite(g).all(-1)
        a=np.where(v[...,None],g+origin,-1.).astype('f4')
        return a,v
    def local(a,v):return np.where(v[...,None],a.astype('f8')-origin,np.nan)
    target,flags=methods['Bent']
    q,live=absolute(target)
    clicks=marks+origin
    for k in ARMS:
        mesh=grid if k=='Unchanged'else methods[k][0]
        old,v=absolute(mesh)
        start=perf_counter()
        updated,warn,log=change.project_roi(old,v,q,live,flags,clicks)if live.any()else(old,np.zeros_like(v),dict(changes=0,reason='empty'))
        seconds=perf_counter()-start
        direct,_,status,risky=project.proposals(old,v,q,live,flags,clicks)
        check(np.array_equal(updated,direct),'Patch boundary changed the proposal')
        modes={}
        for name,g in [('before',old),('after',updated),('unsafe',risky)]:
            modes[name]=metric.evaluate(hits,ref,local(g,v))
        metrics=metric.summarize(ref,modes)
        before,after=modes['before'],modes['after']
        area=lambda m:float(ref.area[m].sum())
        hard0,_=project.quality(old,v);hard,_=project.quality(updated,v)
        bad=int((hard&~hard0).sum())
        check(not bad and np.array_equal((updated>=0).all(-1),v),'Introduced invalid cell')
        accounting=dict(count=1,seconds=seconds,entries=int(v.sum()),edited=int(log['changes']>0),changes=log['changes'],
            warnings=int(warn.sum()),bad=bad,new_unsafe=log.get('unprotected_damage',0),
            lost=area(before['good']&~after['good']),added=area(after['good']&~before['good']),
            fixed=area(before['contact']&after['good']),switched=area(after['contact']&before['good']),
            severe_to_good=area(before['extreme']&after['good']),good_to_severe=area(before['good']&after['extreme']))
        masks[k]=dict(measure=metrics,account=accounting)
        details[k]=log
    return dict(rows=masks,detail=details)
def summarize(data):
    by={k:add([v['rows']for v in rows])for k,rows in data.items()if rows}
    tab=add(list(by.values()))
    net=err=0.
    for k,q in tab.items():
        z=q['measure']['all']['methods']
        delta=z['after']['good']-z['before']['good']
        severe=z['after']['extreme']-z['before']['extreme']
        if k!='Unchanged':
            net+=delta;err+=severe
        if k=='Slope':slope=delta
        print(k,'matched before, after, change, delta >8, B, edited, unsafe',*[round(t,5)for t in
            [z['before']['good'],z['after']['good'],delta,severe,z['after']['contact']-z['before']['contact'],
             q['account']['edited'],q['account']['new_unsafe']]],flush=True)
    control=tab['Unchanged']
    loss=control['account']['lost']/max(1.e-9,control['measure']['all']['methods']['before']['good'])
    go=bool(slope>0. and net>0. and err<=1.e-10 and loss<=.005 and not any(q['account']['bad']for q in tab.values()))
    print('Net',net,'severe',err,'known good losses',loss,'gate',go,flush=True)
    return dict(gate=go,net=net,severe=err,control=loss,by=by,pooled=tab)
def trial(a,local=None):
    hits=metric.Hits(a.library)
    data={}
    info={}
    if a.phase=='dev':
        folder=a.root/'dev'
        original=read(folder/'summary.json')
        info['study']=sha(folder/'summary.json')
        def emit():
            for r in room.manifest():
                if r['group']!='development':continue
                f=folder/(r['key']+'.json')
                check(sha(f)==original['cases'][r['key']],'Development case')
                row=read(f)
                p=folder/'fields'/(r['key']+'.npz')
                check(sha(p)==row['notes']['Bent']['fields'],'Development traces changed')
                _,grid,ok=room.load(a.root,r,False,local)
                grid[~ok]=np.nan
                with np.load(p,allow_pickle=False)as z:methods={m:(z[m+'_xyz'],z[m+'_flags'])for m in [*ARMS[:-1],'Bent']}
                yield r['roll'],r['key'],(grid,None,row['axis'],r['pitch'],256,np.asarray(row['marks']),methods,np.asarray(r['origin']))
    else:
        import sheet_scores as ev
        cases=src.registry()
        stats=ev.records(a.root,cases)
        docs=read(src.REF)['sites']
        dev=read(a.root/'dev_edits/summary.json')
        check(dev['gate'],'Do not rank unvalidated proposals')
        info['seal']=sha(a.root/'revealed.json')
        info['dev']=sha(a.root/'dev_edits/summary.json')
        check(read(a.root/'dev_edits/config.json')['model']==sha(Path(project.__file__)),'Change in projection algorithm')
        def emit():
            for k in src.KEYS:
                for r in cases[k]:
                    i=r['id']
                    doc=docs[str(i)]
                    mesh,other=src.reference(a.root,r,doc)
                    origin=np.asarray(r['origin'])
                    fields={m:ev.output(a.root,r,entry)for m,entry in stats[i].items()}
                    yield k,str(i),(mesh,other,doc['axis'],r['pitch'],448,np.asarray(r['marks'])-origin,fields,origin)
    save(a.out/'config.json',dict(info,model=sha(Path(project.__file__)),driver=sha(Path(__file__)),
        core=sha(Path(change.__file__)),evaluation=sha(Path(metric.__file__))))
    files={}
    for k,key,values in emit():
        f=a.out/(key+'.json')
        if not f.exists():save(f,site(hits,*values))
        files[key]=sha(f)
        row=read(f)
        data.setdefault(k,[]).append(row)
        print(k,key,[row['rows'][m]['account']['changes']for m in ARMS],flush=True)
    result=summarize(data)
    save(a.out/'summary.json',dict(result,files=files,config=sha(a.out/'config.json')))
def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['dev','score'])
    for k in ['root','out','library']:p.add_argument('--'+k,type=Path,required=True)
    return p.parse_args()
if __name__=='__main__':trial(args())
