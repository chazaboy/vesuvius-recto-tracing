"""Retrospective evaluation on exposed ATLAS sites. No replay or replacement of old predictions."""
from pathlib import Path
from time import perf_counter as now
import argparse,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from replicate import (read,sha,require,lock,np,torch,io14,base,recto,KEYS,record,depth,sync,clock,w)
from replica_grade import labels,counts,interval
from pair_grade import surface,add
from revision_grade import pair_counts,report
PRIOR=base.ARMS
MODES=['RC11','RC12','RC13','Wide','Relay','First','RC14']
def signature(a):
    return dict(previous=sha(a.root/'geometry/sealed.json'),input_hash=sha(a.root/'crops.json'),
        method='RC14',model=sha(recto.MODEL),device=a.device,seconds=60,old=PRIOR,panels=sha(D/'atlas_sites.json'),
        files={p.name:sha(p)for p in [Path(__file__),D/'replicate.py',D/'replica_grade.py',D/'revision_grade.py',
          D/'pair_grade.py',D/'second_panel.py',Path(recto.__file__),Path(recto.net.__file__),Path(recto.fixed14.__file__)]})
@torch.inference_mode()
def run(a,cases):
    setup=signature(a)
    lock(a.out/'config.json',setup)
    model=recto.load(a.device)
    warm=cases[KEYS[0]][0]
    recto.decode(base.cut(a.root,warm),np.asarray(warm['marks'][0])-warm['origin'],model)
    sync(a)
    logs={}
    for roll in KEYS:
        group=cases[roll]
        p=a.out/roll/'RC14'
        if not p.exists():clock(a,roll,group,'RC14',dict(RC14=model),p)
        receipts=record(a.out,'RC14',group)
        logs[roll+'/RC14']=sha(p/'timing.json')
        print(roll,round(receipts[-1]['t'],3),len(receipts),flush=True)
    require(signature(a)==setup,'Sources changed')
    lock(a.out/'sealed.json',dict(config=sha(a.out/'config.json'),traces=logs))

def score(a,cases):
    import second_panel as adapter
    import inspect
    require(inspect.getsource(counts).strip().replace("q[label+'60']","q['strict95_60'if label=='strict95'else label+'60']")==
            inspect.getsource(adapter.counts).strip(),'Changed criteria')
    previous=a.root/'geometry'
    seal=read(a.out/'sealed.json');old=read(previous/'sealed.json')
    src=read(a.root/'reference.json')
    first=read(previous/'scores.json')
    require(seal['config']==sha(a.out/'config.json')and read(a.out/'config.json')==signature(a)and
        src['predictions']==first['source']==sha(previous/'sealed.json')and first['references']==sha(a.root/'reference.json'),'Changed inputs')
    model=recto.load(a.device)
    allrolls=[]
    for index,roll in enumerate(KEYS):
        rows=cases[roll];events=[];review={m:[]for m in MODES[:-1]}
        plans={m:record(previous,m,rows,old)for m in PRIOR}
        fresh=record(a.out,'RC14',rows,seal)
        priors=first['charts'][index]
        require(priors['roll']==roll,'Changed order')
        for i,r in enumerate(rows):
            ct=base.cut(a.root,r);org=np.asarray(r['origin'])
            refs=src['sites'][str(r['id'])]
            (u,p),(v,q)=[surface(a.root,refs[key],r)for key in ('a','b')]
            require(p==q and refs['a']['name']!=refs['b']['name'],'Mismatched A and B')
            for j,line in enumerate(r['marks']):
                pos=6*i+j
                data=recto.decode(ct,np.asarray(line)-org,model)
                b,n,h,_=data
                require(np.array_equal(h,depth(a.out,r,j,'RC14',fresh[pos]),equal_nan=True),'Unsealed predictions')
                ab=labels(u,v,b,n)
                descs={m:depth(previous,r,j,m,plans[m][pos])for m in PRIOR}
                times={m:plans[m][pos]['t']for m in PRIOR}
                descs['First']=descs.pop('RC14');times['First']=times.pop('RC14')
                descs['RC14']=h;times['RC14']=fresh[pos]['t']
                for m,d in list(descs.items()):
                    z=b+d[...,None]*n
                    descs[m]=np.where(((z>=0)&(z<=255)).all(-1),d,np.nan)
                    if m=='RC14':continue
                    initial,mask=recto.revise14.measured(b,n,d,ct.shape,org)
                    proposed,before,after,info=recto.proposal(ct,org,data,initial,mask)
                    tested=pair_counts(b,n,tuple(info['yx']),ab,before,after)
                    review[m].append(dict(score=info['score'],eligible=info['eligible'],**tested))
                events.append({s:adapter.counts(b,n,ab,descs,times,d)for s,d in [('full',0),('outer',12)]})
        total=add(events)
        for b,d in total.items():
            for m in PRIOR:
                ref=priors['stats'][b]['results'][m]
                n=d['results']['First'if m=='RC14'else m]
                require(all(n[k]==ref[k]for k in ('target','other','missing','wrong_traces','intact','strict95','ontime')),'Different historical totals')
        ranked={}
        for name,items in review.items():
            best=sorted(range(36),key=lambda j:(-items[j]['score'],j))[:7]
            ranked[name]=dict(skipped=sum(not items[j]['eligible']for j in best),
                **{k:report([u[k]for u in items],best)for k in ('full','outer')})
        allrolls.append(dict(scan=roll,seconds=fresh[-1]['t'],stats=total,review=ranked))
        print(roll,*[total['full']['results']['RC14'][k]for k in ('target','other','strict95')],flush=True)
    overview=add([d['stats']for d in allrolls])
    changes=add([d['review']for d in allrolls])
    for k,v in overview.items():
        paired=v['paired']={}
        for m,d in v['results'].items():
            trials=[r['stats'][k]['results']for r in allrolls]
            paired[m]={t:interval([r['RC14'][t]-r[m][t]for r in trials])for t in ('target','other','strict95','wrong_traces')}
            print(k,m,*[d[t]for t in ('target','other','strict95','wrong_traces','shared_target','shared_other','move10','move01')])
    lock(a.out/'summary.json',dict(rolls=allrolls,exposed=True,stats=overview,edits=changes,
              source=sha(a.out/'sealed.json'),prior=sha(previous/'scores.json')))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['run','grade'])
    for k in ['root','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    require(__debug__ and sha(a.root/'crops.json')==read(D/'atlas_sites.json')['inputs'],'Different marks')
    sites=base.release_inputs(a.root,read(a.root/'crops.json'))
    if a.phase=='run':run(a,sites)
    else:score(a,sites)
if __name__=='__main__':main()
