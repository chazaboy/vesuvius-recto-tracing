"""Development only. The large published six-mark panels and any ink labels are excluded."""
from pathlib import Path
from collections import defaultdict
import argparse,sys,time
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import scatter_fit as ft,panel6_data as panel
from scatter_fit import net,data,read,save,sha,np,check,torch
RULES={'mean':('mean',1.),'peak':('peak',1.),'reliable':('reliable',1.),'half':('mean',.5)}
def solution(mods,obj,z):
    known=np.zeros(tuple(z['shape']),bool);xyz=np.zeros((*known.shape,3),'f4')
    points=z['reference']
    ids=tuple(z['where'].T)
    known[ids]=True;xyz[ids]=points
    region=np.arange(len(points));owner=np.zeros(len(region),int)
    def metric(keep):
        return mods.geometry(xyz,known,region,keep,owner,10.)
    full=metric(np.ones(len(region),bool))['area_mm2']
    check(full>0,'Unmeasurable reference')
    def score(mesh):
        valid=np.isfinite(mods.ink_reread.lattice(mesh)).all(-1)
        dist,_=mods.measure(obj,mesh,np.zeros(valid.shape,'f4'),valid,points[:,::-1])
        stats=metric(dist<=4.)
        return dict(n=len(points),support=int(np.isfinite(dist).sum()),area=full,largest=stats['largest_mm2'],
            total=stats['area_mm2'],two=int((dist<=2.).sum()),four=int((dist<=4.).sum()),eight=int((dist<=8.).sum()),
            large=int((dist>12).sum()))
    return score
def combine(rs):
    total={k:sum(r[k]for r in rs)for k in rs[0]}
    value=(.5*total['four']+.2*total['two']+.1*total['eight'])/total['n']+.2*total['largest']/total['area']
    return total,value
def summary(rows):
    agg={}
    for k in rows[0]['scores']:
        levels=defaultdict(list)
        for r in rows:levels[r['roll'],r['marks']].append(r['scores'][k])
        val=defaultdict(list)
        for (name,count),p in levels.items():val[name].append(combine(p)[1])
        agg[k]=dict(rolls={name:float(np.mean(v))for name,v in val.items()},overall=combine([r['scores'][k]for r in rows])[0])
    for key,t in agg.items():
        gain=t['changes']={k:v-agg['initial']['rolls'][k]for k,v in t['rolls'].items()}
        t['score']=float((np.mean(list(gain.values()))+min(gain.values()))*.5)
    return agg
def show(info):
    for name in sorted(info,key=lambda k:-info[k]['score']):
        x=info[name];a=x['overall']
        print(name,round(x['score'],5),list(np.round(list(x['changes'].values()),5).astype(float).tolist()),
              a['n'],a['two'],a['four'],a['eight'],round(a['largest']/a['area'],4),flush=True)
def check_fit(a):
    ft.setup(a.device)
    mods=panel.module(a.layers)
    cfg=read(a.models/'config.json')
    check(cfg['data']==sha(a.frames/'sealed.json')and read(a.frames/'config.json')==data.signature(mods),'Changed fitting data')
    for m in (net,ft,ft.recto14,net.profile,data):
        p=Path(m.__file__)
        check(sha(p)==cfg['programs'][p.name],'Changed code '+p.name)
    return mods
def run(a):
    mods=check_fit(a)
    rows=[];start=time.perf_counter()
    if a.control:
        prev=read(a.out/'development.json')
        step,recipe=prev['chosen'].split('-')
        steps=[int(step)]
    else:steps=[16]if a.probe else list(ft.STEPS)
    paths={s:a.models/f'profile-{s}.npz'for s in steps}
    nets={s:net.load(p,a.device)for s,p in paths.items()}
    for r,count,row,case in data.loaded(a.frames,'development'):
        check(case is not None,'A published development run is missing')
        obj=data.frame(case,mods)
        score=solution(mods,obj,case)
        initial=case['mesh']
        record=dict(key=r['key'],marks=int(count),roll=r['roll'],scores={'initial':score(initial)},updates={},seconds={})
        if a.control:
            tasks=[(int(step),[recipe],k,views,flag)for k,views,flag in [('normal',2,False),('one',1,False),('no_profile',2,True)]]
        else:tasks=[(s,list(RULES),str(s),2,False)for s in steps]
        for state,keys,key,views,ablate in tasks:
            start_infer=time.perf_counter()
            pred=net.estimate(nets[state],case,views,ablate)
            record['seconds'][key]=time.perf_counter()-start_infer
            for method in keys:
                label=key+'-'+method
                moved,info=net.update(mods,obj,initial,case['marks'],case,pred,*RULES[method])
                record['scores'][label]=score(moved)
                record['updates'][label]=info
        rows.append(record)
        if len(rows)%2==0:print(r['key'],len(rows),round(time.perf_counter()-start,3),flush=True)
        if a.probe and len(rows)>=2:break
    table=summary(rows)
    show(table)
    chosen=max((k for k in table if k!='initial'),key=lambda k:table[k]['score'])
    if a.control:
        check(len(rows)==len(prev['rows']),'Incomplete comparison')
        for a1,b1 in zip(rows,prev['rows']):
            check(a1['key']==b1['key'] and a1['marks']==b1['marks']and
                 a1['scores']['normal-'+recipe]==b1['scores'][prev['chosen']],'Retained model is not repeatable')
    dest='probe'if a.probe else 'controls'if a.control else'development'
    save(a.out/(dest+'.json'),dict(code=sha(Path(__file__)),config=sha(a.models/'config.json'),dev=sha(a.frames/'development.json'),
         snapshots={str(k):sha(p)for k,p in paths.items()},chosen=chosen,rows=rows,metric=table))
    print('selected',chosen,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('frames','models','layers','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--probe',action='store_true')
    p.add_argument('--control',action='store_true')
    run(p.parse_args())
