"""Published letter controls with an adjacent-block exclusion and a withheld-object sensitivity."""
from pathlib import Path
import argparse,itertools,collections
import sign_scores as ink,sign_geometry as guide,sign_access as src,exposure
from sign_access import sha,read,commit,ensure,g
def guards(root):
    d,sites=src.plan(root)
    examples=exposure.read('recto_sites')['sites']
    trained={exposure.number(t['roll'])for t in examples}
    prior=exposure.table(examples)
    protected=collections.defaultdict(set)
    for r,s,b in prior:
        for t in itertools.product((-1,0,1),repeat=3):
            protected[r,s].add(tuple(a+u for a,u in zip(b,t)))
    pilot=read(root/'pilot/sealed.json')
    older={};new={};same={}
    for row in sites:
        k=row['roll'];scan=d['scans'][k]['scan']
        uid=row['uid'];group=row['representative']
        all_blocks=set(row['core']+row['render'])
        def touched():return any(exposure.xy(b)in protected[k,scan]for b in all_blocks)
        if touched():older[uid]=group
        f=root/'pilot'/uid/'reading.json'
        ensure(sha(f)==pilot['rows'][uid],'Different target list')
        for groups in read(f).get('paths',[]):
            for pair in groups:
                for rail in pair:
                    if rail is None:continue
                    o=g.np.floor(g.np.mean(rail,axis=0)).astype(int)-128
                    if (o<0).any()or (o[::-1]+256>d['scans'][k]['shape']).any():continue
                    all_blocks.update(g.core(o))
        if touched():new[uid]=group
        if exposure.number(k)in trained:same[uid]=group
    ensure(set(older)=={'2-000','5-005'}and set(older)<=set(new)<=set(same),'Changed prior exposure')
    report=exposure.report()
    ensure(report['extended_signs'],'Register the extra blocks first')
    return dict(early=older,guard=new,number=same,
          pilot=sha(root/'pilot/sealed.json'),blocks=report,code=sha(Path(__file__)))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('phase',choices=['register','score'])
    a=p.parse_args()
    out=a.root/'transfer';reg=guards(a.root)
    f=out/'exposure.json'
    if a.phase=='register':commit(f,reg)
    ensure(read(f)==reg,'Different exclusions')
    print('Exclusions',len(reg['guard']),len(set(reg['guard'].values())),len(set(reg['number'].values())),flush=True)
    if a.phase=='register':return
    results={}
    for source,fn in [('guide_scores',guide.grouped),('ink_scores',ink.grouped)]:
        folder=a.root/source
        entries=read(folder/'records.json')
        ensure(sha(folder/'records.json')==read(folder/'totals.json')['rows'],'Other label table')
        cases=[t for t in entries if t['uid']==t['representative']]
        keep=results[source]={}
        for group in ('early','guard','number'):
            ids=set(reg[group].values())
            keep[group]=fn([r for r in cases if r['uid']not in ids])
            ensure(keep[group]['sites']==146-len(ids),'Bad controls')
        keep['excluded']=fn([r for r in cases if r['uid']in set(reg['number'].values())])
        print(source,{k:t['sites']for k,t in keep.items()})
    commit(out/'summary.json',dict(results,registry=sha(f),code=sha(Path(__file__))))
if __name__=='__main__':main()
