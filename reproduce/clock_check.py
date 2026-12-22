"""Repeat matched tasks to check input, timing and reproducibility. See TIMING.md."""
from pathlib import Path
import sys,uuid
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import sheet_trial as trial,sheet_scores as ev
from sheet_trial import torch,clock,solver,expand,KEYS,inputs,ARMS,io14,read,save,check,sha,np

def plan(cases):
    ordered=[cases[k][0]for k in KEYS]+cases['PHerc1545'][1:]
    check(len(ordered)==14 and len(set(t['id']for t in ordered))==14,'Timing check sites')
    return [(r,np.roll(ARMS,-i).tolist())for i,r in enumerate(ordered)]
def compare(root,base,row,m,a,b):
    roll=row['roll']
    same=dict(trace=a['trace_ok']==b['trace_ok'],render=a['render_ok']==b['render_ok'])
    def record(folder):
        f=folder/'trial'/roll/m/str(row['id'])
        return f/'window/native.npz'
    if same['trace']and a['trace_ok']:
        g,u=ev.output(root,row,a)
        h,v=ev.output(base,row,b)
        ok=g.shape==h.shape
        same.update(mesh=bool(ok and np.array_equal(g,h,equal_nan=True)),flags=bool(ok and np.array_equal(u,v)))
        with np.load(record(root),allow_pickle=False)as x,np.load(record(base),allow_pickle=False)as y:
            keys={'ct','valid','inside','warning','yx','fields','strict'}
            check(set(x.files)==set(y.files)and keys<=set(x.files),'Missing output')
            same.update({k:bool(np.array_equal(x[k],y[k]))for k in keys})
    return same
@torch.inference_mode()
def run(a):
    check(a.replay,'This test uses the registered 384 regions')
    inputs.use_replay()
    cases=inputs.registry()
    main=a.root/'trial'
    config=trial.settings(a)
    check(config==read(main/'config.json')and sha(main/'config.json')==read(main/'sealed.json')['config'],'Source changed')
    dest=a.root/('timing'if a.phase=='run'else 'timing_probe')
    seq=plan(cases)
    setup=dict(original=sha(main/'sealed.json'),code=sha(Path(__file__)),protocol=sha(D/'TIMING.md'),
             order={str(row['id']):v for row,v in seq})
    save(dest/'schedule.json',setup)
    models,control=solver.install(a)
    reader,signature=expand.revisit.engine(a.reader,a.device)
    check(config['reader']==signature,'Wrong Reader')
    for m in ARMS:
        marker=dest/('warm-'+m+'-'+uuid.uuid4().hex[:10])
        tmp=io14.outdir(marker)
        result=trial.clock_one(a,m,seq[0][0],models,reader,tmp,clock())
        io14.commit(tmp,marker)
        print(m,'warmup',round(result['t'],2),flush=True)
    if a.phase!='run':return
    stamps={}
    for row,arms in seq:
        for m in arms:
            if (dest/'pause').exists():return
            k=row['roll']
            folder=dest/str(row['id'])/'trial'/k/m
            if not folder.exists():
                tmp=io14.outdir(folder)
                solver.sync(a.device)
                task=trial.clock_one(a,m,row,models,reader,tmp,clock())
                save(tmp/'clock.json',[task])
                io14.commit(tmp,folder)
            entry=trial.verify(folder,[row],m)[0]
            stamps[str(row['id'])+'/'+m]=sha(folder/'clock.json')
            print(k,row['id'],m,round(entry['finished'],3),flush=True)
    save(dest/'sealed.json',dict(schedule=sha(dest/'schedule.json'),inputs=stamps,control=control))
    grade(a.root,dest,cases,seq)
def grade(root,dest,cases,seq):
    proof=read(dest/'sealed.json')
    check(proof['schedule']==sha(dest/'schedule.json'),'Schedule changed')
    history=ev.records(root,cases)
    table=[]
    for r,arms in seq:
        k=r['roll'];i=r['id']
        j=cases[k].index(r)
        for m in arms:
            base=dest/str(i);folder=base/'trial'/k/m
            check(proof['inputs'][str(i)+'/'+m]==sha(folder/'clock.json'),'Measured task changed')
            new=trial.verify(folder,[r],m)[0]
            old=history[i][m]
            before=old['finished']-(history[cases[k][j-1]['id']][m]['finished']if j else 0.)
            eq=compare(root,base,r,m,old,new)
            table.append(dict(roll=k,site=i,method=m,first=(j==0),equal=eq,old=before,new=new['finished'],
                trace=[t.get('solve_s',0.)for t in (old,new)],render=[t.get('render_s',0.)for t in (old,new)]))
    save(dest/'report.json',dict(seal=sha(dest/'sealed.json'),jobs=table))
    for m in ARMS:
        by=[r for r in table if r['method']==m]
        for rows in ([r for r in by if r['first']],[r for r in by if r['roll']=='PHerc1545']):
            print(m,len(rows),*[round(sum(t[key]for t in rows),3)for key in ('old','new')],
                   sum(all(t['equal'].values())for t in rows),flush=True)
if __name__=='__main__':run(trial.args())
