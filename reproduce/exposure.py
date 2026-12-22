"""Compare actual CT block identities, scan alignment, immediate adjacency, and repeated subjects."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,argparse,itertools
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(filename):return json.loads((D/(filename+'.json')).read_bytes())
def xy(s):
    key=tuple(map(int,s.split('/')))
    if len(key)!=3 or min(key)<0:raise ValueError('Unrecognized block key')
    return key
def number(roll):return roll[:9]
def add(rows,roll,scan,key,h):
    point=(roll,scan,xy(key))
    if rows.setdefault(point,h)!=h:raise ValueError('Different content in an identical scan block')
def table(items):
    s={}
    for r in items:
        for k,h in r['blocks'].items():add(s,r['roll'],r['scan'],k,h)
    return s
def guides(which,extra):
    groups=read(which)['sites']
    s=table(r for rows in groups.values()for r in rows)
    if extra:
        for k,rs in read('revisit_blocks')['extra'].items():
            for i,b in rs.items():
                r=next(r for r in groups[k]if str(r['id'])==i)
                for key,h in b.items():add(s,k,r['scan'],key,h)
    return s
def signs(extra):
    v=read('sign_sources')
    s={}
    for b in [v['block_sha']]+([read('sign_extra')['block_sha']]if extra else[]):
        for full,h in b.items():
            roll,k=full.split('/',1)
            if h is not None:add(s,roll,v['scans'][roll]['scan'],k,h)
    return s
def against(source,ref):
    hashes=set(ref.values())-{None}
    scan={k for k,_,_ in ref};ids={number(k)for k in scan}
    near=set();present={number(k)for k,_,_ in source}
    for r,s,pos in ref:
        if number(r)not in present:continue
        for ds in itertools.product((-1,0,1),repeat=3):
            near.add((r,s,tuple(a+b for a,b in zip(pos,ds))))
    group=defaultdict(list)
    for p in source:group[p[0]].append(p)
    result={}
    for k,g in group.items():
        use=set(g)
        result[k]=dict(count=len(use),source_name=k in scan,number=number(k)in ids,
            hash=sum(source[p]in hashes for p in g),exact=len(use.intersection(ref)),
            guard=len(use.intersection(near)),compared=sum(row[0]==k for row in ref))
    return dict(total=len(source),compared=len(ref),objects=len(group),groups=result,
             by_hash=sum(s['hash']for s in result.values()),by_key=sum(s['exact']for s in result.values()),
             adjacent_or_same=sum(s['guard']for s in result.values()))
def report():
    train=read('recto_sites')['sites']
    sets={g:table(r for r in train if r['group']==g)for g in ['fit','development']}
    first=guides('atlas_sites',False)
    second=guides('replication_sites',False)
    recheck=guides('replication_sites',True)
    more=(D/'sign_extra.json').exists()
    signed=signs(more)
    if len(sets['fit'])+len(sets['development'])!=616:raise ValueError('Training split')
    result=dict(extended_signs=more,assignment=against(sets['development'],sets['fit']),
                earlier=against(second,first),additional=against(recheck,first))
    for group,ref in sets.items():
        for key,series in [('first',first),('second',second),('revisit',recheck),('published',signed)]:
            result[key+'_'+group]=against(series,ref)
    result['published_first']=against(signed,first)
    result['published_second']=against(signed,recheck)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    r=report()
    for k,row in r.items():
        if isinstance(row,dict):
            print(k,row['total'],row['compared'],row['by_key'],row['by_hash'],row['adjacent_or_same'],
                 [key for key,u in row['groups'].items()if u['number']])
    if args.out:
        with args.out.open('x',encoding='utf8')as f:json.dump(r,f,sort_keys=True,allow_nan=False,indent=1)
