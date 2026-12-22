"""Prepare the later human-labelled locations. There is no ink-mask access in this step."""
from pathlib import Path
from collections import defaultdict
import sys,hashlib,itertools
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
from order_replay import read,sha,asset,ensure,np

def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def catalog(preparing=False):
    m=read(D/'selector_sites.json')
    groups=defaultdict(list);rows=[];seen=set()
    suppressed=set()
    if not preparing:
        log=read(D/'selector_excluded.json')
        ensure(log['source']==sha(D/'selector_sites.json'),'Changed inputs to duplicate detection')
        suppressed=set(log['excluded'])
    for k,g in m['groups'].items():
        groups[g['group']].append(k)
        ensure(g['reference']is True,'Training-only ink label')
        ensure(g['group'].endswith('-proxy')==(g['kind']=='prediction'),'Mixed proxy and manual labels')
        ensure(g['group'].endswith(('-manual','-proxy')),'Unknown reference type')
        tiles=g['rows']
        for a,b in itertools.combinations(tiles,2):
            ensure(np.max(np.abs(np.asarray(a['yx'])-b['yx']))>=512,'Adjacent windows overlap')
        for row in tiles:
            name=row['uid']
            ensure(name.startswith(k+'-')and name not in seen,'Repeated site')
            ensure(np.array_equal(np.array(row['outer'])+64,row['yx']),'Offset 512 context')
            row['visual_match']=name in suppressed
            seen.add(name)
            rows.append(row)
    ensure(set(groups)=={'Paris4-manual','1667-manual','Scroll5-manual'}and len(m['groups'])==48 and
           len(rows)==120 and suppressed<=seen,'Unexpected reader panel')
    return m,dict(groups)
def eligible(g,r):
    return r['measured']>0 and not (g['old_label']or r['overlap']or r['context_overlap']or r['visual_match'])
def data(m,k,row,root,fetch=False):
    import imagecodecs
    out=np.zeros((21,512,512),'u1')
    h,w=m['groups'][k]['size']
    y,x=row['outer']
    seen=set()
    for entry in row['tiles']:
        ensure(entry not in seen,'Repeated CT chunk')
        seen.add(entry)
        p=asset(m,k,root,entry,fetch)
        _,j,i=map(int,entry.split('.'))
        data=imagecodecs.blosc_decode(p.read_bytes(),numthreads=1)
        block=np.frombuffer(data,'u1').reshape(21,256,256)
        sy=max(j*256,y);ey=min(h,(j+1)*256,y+512)
        sx=max(i*256,x);ex=min(w,(i+1)*256,x+512)
        if ey<=sy or ex<=sx:continue
        out[:,sy-y:ey-y,sx-x:ex-x]=block[:,sy-j*256:ey-j*256,sx-i*256:ex-i*256]
    return out
def check(x,v,r):
    ensure(x.dtype==np.uint8 and x.shape==(21,512,512)and v.dtype==bool and v.shape==(384,384),'Expected a 512 input with 384 score mask')
    c=x[:,64:448,64:448]
    ensure(digest(x)==r['context']and digest(c)==r['digest'],'Changed CT or center crop')
    ensure(np.array_equal(c[2:-2].any(0),v)and int(v.sum())==r['measured'],'Different measurement')
    return c
def prepared(a,k,row):
    f=a.out/'inputs'/k/(row['uid']+'.npz')
    with np.load(f,allow_pickle=False)as z:x,v=z['outer'],z['valid']
    return x,check(x,v,row),v
def prepare(a):
    m,groups=catalog(True)
    for k,g in m['groups'].items():
        folder=a.out/'inputs'/k
        folder.mkdir(exist_ok=True,parents=True)
        for row in g['rows']:
            p=folder/(row['uid']+'.npz')
            if not p.exists():
                x=data(m,k,row,a.root,a.fetch)
                v=x[2:-2,64:448,64:448].any(0)
                check(x,v,row)
                with p.open('xb')as f:np.savez_compressed(f,outer=x,valid=v)
            prepared(a,k,row)
        print(k,len(g['rows']),sum(eligible(g,r)for r in g['rows']),flush=True)
