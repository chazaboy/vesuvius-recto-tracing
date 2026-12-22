"""Audit guide specificity on the completed ATLAS comparison. No fitting or retuning."""
from pathlib import Path
import sys,collections,time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import sign_trial as trial,guide_score as guide,replica_grade as grade
from sign_trial import np,sha,read,ensure,commit,base,experiment,w,recto,METHODS
from pair_grade import add,surface
def reference(a,labels,row):
    u,v=[surface(a.root,labels['sites'][str(row['id'])][p],row)for p in ('a','b')]
    ensure(u[1]==v[1],'Physical scans differ')
    return u[0],v[0]
def project(ct,points,faces):
    b,n=recto.fixed14.plane(ct,points)
    center=b[len(b)//2]
    ids=np.linalg.norm(center[:,None]-points[None],axis=-1).argmin(0)
    ensure(len(set(ids))==4 and np.array_equal(points,center[ids]),'Missing click')
    a,c=grade.labels(*faces,center[ids],n)
    if not np.all(abs(a)<=4):return None,'A mismatch'
    if not np.isfinite(c).all():return None,'No complete second guide'
    if not ((c>0).all()or (c<0).all()):return None,'Different sides'
    line=points+c[:,None]*n
    try:recto.fixed14.plane(ct,line)
    except ValueError:return None,'Ineligible guide'
    return line,'Paired'
def plan(a,doc):
    labels=read(a.root/'reference.json')
    ensure(labels['predictions']==sha(a.root/'geometry/sealed.json'),'Changed base comparison')
    results={};data=[];count=collections.Counter()
    for k in base.KEYS:
        for r in doc[k]:
            ct=base.cut(a.root,r)
            faces=reference(a,labels,r)
            new=[]
            for j,marks in enumerate(r['marks']):
                line=np.array(marks)-r['origin']
                second,status=project(ct,line,faces)
                count[status]+=1
                if second is not None:new.append(dict(j=j,line=second.tolist()))
            data.append(dict(id=r['id'],roll=k,origin=r['origin'],blocks=r['blocks'],lines=new))
        results[k]=sum(len(t['lines'])for t in data if t['roll']==k)
    ensure(sum(count.values())==324,'Missing strips')
    commit(a.out/'guides.json',dict(program=sha(Path(__file__)),groups=results,status=dict(count),
        inputs=sha(a.root/'crops.json'),ref=sha(a.root/'reference.json'),cuts=data))
    print(results,dict(count),flush=True)
def configuration(a):
    paths=[Path(q.__file__)for q in (trial,experiment,recto,recto.net,recto.fixed14,base,w,guide)]
    return dict(guides=sha(a.out/'guides.json'),settings=METHODS,model=sha(recto.MODEL),device=a.device,
         software={p.name:sha(p)for p in paths},v5=w.META['upstream_sha'],relay=w.SOURCES)
@trial.torch.inference_mode()
def predict(a):
    data=read(a.out/'guides.json')
    ensure(data['program']==sha(Path(__file__)),'Changed selection')
    commit(a.out/'protocol.json',configuration(a))
    sys,_=trial.initialize(a)
    checks={};started=time.monotonic()
    for rec in data['cuts']:
        if (a.out/'pause').exists():return
        uid=str(rec['id'])
        folder=a.out/'results'/uid
        if not folder.exists():
            ct=base.cut(a.root,rec)
            fields={}
            for j in rec['lines']:
                x=np.array(j['line']);b,n=recto.fixed14.plane(ct,x)
                left,nt=w.sg.seed_grid(ct,x,64,2)
                ensure(np.array_equal(left,b)and np.array_equal(n,nt),'Different ray field')
                key=str(j['j'])
                fields['b'+key]=b;fields['n'+key]=n
                for arm in METHODS:
                    if arm=='Plane':h=trial.fit_plane(b,n,x)[0]
                    elif arm=='Zero':h=np.zeros(b.shape[:2])
                    else:h=experiment.solve(sys,arm,ct,x)
                    fields[arm+key]=h
            trial.store(folder,dict(uid=uid,guide_count=len(rec['lines'])),fields)
        checks[uid]=trial.recover(folder,uid)[1]
        if len(checks)%6==0:print(len(checks),round(time.monotonic()-started,2),flush=True)
    ensure(configuration(a)==read(a.out/'protocol.json'),'Model configuration changed')
    commit(a.out/'sealed.json',dict(protocol=sha(a.out/'protocol.json'),rows=checks))
def measure(a,doc):
    seal=read(a.out/'sealed.json')
    ensure(configuration(a)==read(a.out/'protocol.json')and seal['protocol']==sha(a.out/'protocol.json'),'New protocol')
    data=read(a.out/'guides.json')
    ensure(data['program']==sha(Path(__file__))and data['ref']==sha(a.root/'reference.json'),'Different labels')
    ensure(data['inputs']==sha(a.root/'crops.json'),'Different first guides')
    d={r['id']:r for r in data['cuts']}
    labels=read(a.root/'reference.json')
    geometry=a.root/'geometry';idx=read(geometry/'sealed.json')
    report=read(a.root/'replication/scores.json')
    ensure(report['primary']==sha(geometry/'sealed.json')and report['ref']==data['ref'],'New primary runs')
    all_a=[];both=[];events={};fallback=0
    for k in base.KEYS:
        mset=[name for name in METHODS if name not in ('Plane','Zero')]
        table={m:experiment.record(geometry,m,doc[k],idx)for m in mset}
        events[k]=[]
        for i,r in enumerate(doc[k]):
            uid=str(r['id'])
            f=a.out/'results'/uid
            record,digest=trial.recover(f,uid)
            ensure(seal['rows'][uid]==digest,'Unsealed reverse trace')
            rec=d[int(uid)]
            loc={t['j']:t['line']for t in rec['lines']}
            if loc:
                with np.load(f/'predictions.npz',allow_pickle=False)as p:z={k0:p[k0]for k0 in p.files}
            else:z={}
            ct=base.cut(a.root,r)
            faces=reference(a,labels,r)
            for j,marks in enumerate(r['marks']):
                x=np.asarray(marks)-r['origin']
                b,n=recto.fixed14.plane(ct,x)
                h,ok=trial.fit_plane(b,n,x)
                fallback+=int(not ok)
                one=dict(Zero=np.zeros_like(h),Plane=h)
                for m in mset:one[m]=experiment.depth(geometry,r,j,m,table[m][6*i+j])
                one=guide.entry(b,n,one)
                ab=grade.labels(*faces,b,n)
                first=guide.bands(b,n,ab,one)
                all_a.append(first)
                row=dict(id=r['id'],j=j,first=first)
                if j in loc:
                    y=np.asarray(loc[j]);k0=str(j)
                    b2,n2=recto.fixed14.plane(ct,y)
                    ensure(np.array_equal(b2,z['b'+k0])and np.array_equal(n2,z['n'+k0]),'Other B frame')
                    two=guide.entry(b2,n2,{m:z[m+k0]for m in METHODS})
                    ba=grade.labels(*faces[::-1],b2,n2)
                    second=guide.bands(b2,n2,ba,two)
                    switched={name:guide.switch(b,n,ab,one,b2,n2,two,name)for name in ('central','full')}
                    row['paired']=dict(first=first,second=second,switched=switched)
                    both.append(row['paired'])
                events[k].append(row)
        print(k,len(both),flush=True)
    original=add(all_a)
    for band,summary in original.items():
        lookup=report['groups']['all']['stats'][band]
        for key,entry in summary['methods'].items():
            if key in ('Plane','Zero'):continue
            for tag in ('target','other','dual_target','strict95','missing','wrong_traces','hit2','intact'):
                ensure(entry[tag]==lookup['results'][key][tag],'Prior score changed '+key+' '+tag)
    ensure(len(all_a)==324 and len(both)==data['status']['Paired'],'Different coverage')
    final=add(both)
    commit(a.out/'trials.json',events)
    commit(a.out/'summary.json',dict(original=original,paired=final,plan=data['status'],fallback=fallback,
              tests=sha(a.out/'trials.json'),seal=sha(a.out/'sealed.json')))
    guide.print_summary(original)
    guide.print_summary(final['second'])
    for label,stats in final['switched'].items():
        print('Matched',label,stats['total'],stats['shared'])
        for m,t in stats['methods'].items():print(m,t)
def main():
    p=trial.argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('plan','run','grade'))
    for key in ('root','cubes','relay','scroll-trace'):
        p.add_argument('--'+key,type=Path,required=key=='root')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    a.out=a.root/'reverse_check';a.secondary=None;a.fetch=False
    if a.phase=='run':predict(a);return
    doc=base.release_inputs(a.root,read(a.root/'crops.json'))
    if a.phase=='plan':plan(a,doc)
    else:measure(a,doc)
if __name__=='__main__':main()
