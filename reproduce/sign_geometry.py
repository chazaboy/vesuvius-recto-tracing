"""Compare sealed predictions at the locations of published signs. Geometry only."""
from pathlib import Path
import sys,collections,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import sign_trial as trial,guide_score as grade,pair_grade as ref,sign_access as access
from sign_trial import g,np,ensure,read,sha,commit,METHODS
from pair_grade import add
def faces(s,r):
    y,x=np.mgrid[-160:161:2,-160:161:2]
    p,_,v=g.lift(s,np.stack([y,x],-1)+r['yx'],False)
    f=ref.triangles(v,p-np.asarray(r['origin']))
    return f
def score(s,r,entry,z):
    f=faces(s,r);rows=[];skip=[]
    for j,line in enumerate(entry['lines']):
        ensure(line['j']==j,'Order')
        if line['status']!='traced':
            skip.append(line['status']);continue
        key=str(j)
        b,n=z['b'+key],z['n'+key]
        ensure(np.array_equal(line['marks'],r['lines'][j]),'Different marks')
        marks=np.asarray(line['marks'])-np.asarray(r['origin'])
        origin=b[32]
        ensure(np.all(np.linalg.norm(origin[None]-marks[:,None],axis=-1).min(1)<1.e-6),'Different core')
        h,_,multi=ref.intersect(f,b,n)
        null=np.full_like(h,np.nan)
        measured=grade.entry(b,n,{m:z[m+key]for m in METHODS})
        report=grade.bands(b,n,(h,null),measured)
        rows.append(dict(j=j,stats=report,underdetermined=int(not line['plane']),multiple=int(multi.sum())))
    return rows,skip
def grouped(records):
    totals=[]
    for r in records:
        rows=r['rows']
        if rows:totals.append(add([p['stats']for p in rows]))
    return dict(sites=len(records),eligible=len(totals),traced=sum(len(t['rows'])for t in records),
       status=dict(collections.Counter(t['status']for t in records)),stats=add(totals)if totals else {})
def groups(rows,fn=grouped):
    groups={'all':rows,'representative':[q for q in rows if q['representative']==q['uid']]}
    groups['duplicate']=[q for q in rows if q['representative']!=q['uid']]
    by_roll=collections.defaultdict(list);by_canvas=collections.defaultdict(list);by_num=collections.defaultdict(list)
    for q in rows:
        by_canvas[str(q['canvas'])].append(q)
        if q['representative']==q['uid']:
            by_roll[q['roll']].append(q)
            by_num[q['roll'][:9]].append(q)
    return {k:{name:fn(rr)for name,rr in table.items()}for k,table in [
        ('groups',groups),('canvas',by_canvas),('roll',by_roll),('number',by_num)]}
def phase(root,name):
    p=root/name
    seal=read(p/'sealed.json');cfg=read(p/'protocol.json')
    ensure(sha(D/'sign_sources.json')==seal['pin']==cfg['pin']and not cfg['probe'],'Wrong experiment')
    ensure(seal['protocol']==sha(p/'protocol.json')and cfg['phase']==name,'Wrong phase')
    return seal['rows']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    root=p.parse_args().root
    d,sites=access.plan(root)
    seal=phase(root,'trace')
    ensure(set(seal)==set(d['selected']),'Incomplete trace study')
    table=[];reasons=collections.Counter();s=None;current=-1
    for r in sites:
        uid=r['uid'];i=r['canvas'];dest=root/'trace'/uid
        item=dict(uid=uid,canvas=i,roll=r['roll'],representative=r['representative'],rows=[])
        table.append(item)
        if uid not in seal:
            item['status']='excluded';continue
        entry,h=trial.recover(dest,uid)
        ensure(h==seal[uid],'Changed predictions')
        item['status']=entry['status']
        if entry['status']!='processed':continue
        if i!=current:s=access.ref(root,d,i);current=i
        if 'prediction'in entry:
            with np.load(dest/'predictions.npz',allow_pickle=False)as arr:
                rows,why=score(s,r,entry,arr)
            item['rows']=rows
            reasons.update(why)
        else:reasons.update(p['status']for p in entry['lines'])
        if len(table)%10==0:print(uid,len(table),flush=True)
    out=root/'guide_scores'
    commit(out/'records.json',table)
    result=groups(table)
    commit(out/'totals.json',dict(**result,total=len(table),excluded_lines=dict(reasons),
          seal=sha(root/'trace'/'sealed.json'),rows=sha(out/'records.json')))
    print('Outcomes',result['groups']['all']['status'],'Exclusions',reasons)
    grade.print_summary(result['groups']['representative']['stats'])
if __name__=='__main__':main()
