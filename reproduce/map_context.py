"""Map four independently regenerated wide readings onto the starting chart.
See CONTEXT.md for the limits of this secondary measurement.
"""
from pathlib import Path
import sys, argparse, json
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent),str(D.parent/'core14'),str(D.parent/'legacy13')]
import panorama14 as pan, atlas_access as src
from io14 import ensure,sha
READERS=('V3','V4','Argus','Ink864')
def read(f):return json.loads(f.read_bytes())
def select(x,indices):return x.reshape((-1,3))[indices]
def link(ref,local,measured,warn,seen):
    """Find nearest geometry, then reject inconsistent normals, warnings and missing predictions."""
    a,n,usable=ref
    b,v,region=local
    ij=np.flatnonzero(usable)
    far=np.flatnonzero(region&measured)
    where=np.full(usable.shape,-1,'i4')
    notes=dict(chart=len(ij),available=len(far))
    if len(ij)==0 or len(far)==0:return where,notes
    r=select(a,ij)
    q=select(b,far)
    dist,index=cKDTree(q).query(r)
    mapped=far[index]
    known=dist<=4.
    notes['near']=int(known.sum())
    normal=select(n,ij)
    known&=np.sum(normal*select(v,mapped),-1)>=.70
    notes['normal']=int(known.sum())
    diff=q[index]-r
    tangent=diff-np.sum(diff*normal,-1)[:,None]*normal
    known&=np.linalg.norm(tangent,axis=-1)<=1.5
    notes['tangent']=int(known.sum())
    take=np.flatnonzero(known)
    if len(take):
        back=ij[cKDTree(r).query(q[index[take]])[1]]
        ab=np.array(np.unravel_index(back,usable.shape))
        ba=np.array(np.unravel_index(ij[take],usable.shape))
        known[take]&=np.linalg.norm(ab-ba,axis=0)<=1.5
    notes['reciprocal']=int(known.sum())
    known&=~warn.flat[mapped]
    notes['clean']=int(known.sum())
    known&=seen.flat[mapped]
    notes['registered']=int(known.sum())
    where.flat[ij[known]]=mapped[known]
    return where,notes
def describe(v):
    labels,count=nd.label(v,np.ones((3,3),'u1'))
    sizes=np.bincount(labels.ravel())[1:]
    ensure(len(sizes)==count,'Components')
    i=int(np.argmax(sizes))+1 if count else None
    region=nd.find_objects(labels)[i-1] if i else None
    return dict(pixels=int(v.sum()),components=count,largest=int(sizes.max(initial=0)),
                bounds=[[s.start,s.stop]for s in region] if i else [])
def summarize(fields,valid,o):
    ok=(fields[:,:,o]>=128)&(fields[:,:,1-o]<128)
    passed=ok.all(0)&valid
    votes=passed.sum(0)
    return {**{name:describe(passed[k])for k,name in enumerate(READERS)},
           'three_plus':describe(votes>=3),'all_four':describe(votes==4)}
def view(folder,t,ev,j,fixed,seal):
    here=folder/t['name']/str(j);meta=here/'view.json'
    ensure(sha(meta)==seal['results'][t['name']+'/'+str(j)],'Different view')
    row=read(meta)
    f=here/f'{j}.npz'
    if not row['ok']:
        return None,dict(rejected=row.get('reason','Unknown error'))
    ensure(sha(f)==row['sha'],'Reconstruction changed')
    later=folder/'evidence'/t['name']/f'window-{j}.npz'
    info=next(x for x in ev['views'] if x['j']==j)
    ensure(sha(later)==info['sha'],'Reader fields changed')
    with np.load(f,allow_pickle=False)as z,np.load(later,allow_pickle=False)as w:
        g=z['grid'];v=np.isfinite(g).all(-1)
        x,n,ok,_=pan.parameterize(g,v,768,768,z['pivot'])
        ensure(np.all(~z['v']|ok)and np.all(~z['inside']|z['v']),'Bad CT support')
        p=w['panorama'];visible=w['seen'].all(0)
        ensure(p.shape==(4,2,768,768)and p.dtype==np.uint8,'Reader dimensions')
        mapping,d=link(fixed,(x,n,ok),z['inside'],z['warn'],visible)
        take=mapping>=0
        ct=np.zeros_like(mapping,'u1');ct[take]=z['ct'][10].flat[mapping[take]]
        fields=np.zeros_like(p)
        fields[:,:,take]=p.reshape(4,2,-1)[:,:,mapping[take]]
        return (fields,ct,mapping),d
def case(root,folder,t,ev,seal,out):
    spec=next(r for r in read(D/'replication_sites.json')['sites'][t['roll']]if r['id']==t['uid'])
    g,v=src.grid(root,spec)
    a,n,eligible,c=pan.parameterize(g,v,768,768,t['region']['yx'])
    ensure(np.linalg.norm(a[384,384]-t['xyz'])<=1.e-3,'Unrelated center')
    ensure(ev['tag']['name']==t['name']and ev['tag']['order']==t['order'],'Different starting chart')
    res=[]
    notes=[]
    for j in range(4):
        data,log=view(folder,t,ev,j,(a,n,eligible),seal)
        res.append(data);notes.append(log)
    doc=dict(name=t['name'],tag=t['roll'],order=t['order'],pitch=spec['pitch'],chart_xy=c[::-1].tolist(),restarts=notes)
    if any(x is None for x in res):
        return dict(doc,incomplete=True,support=0)
    fields,ct,xy=map(np.stack,zip(*res))
    valid=(xy>=0).all(0)
    center=valid.copy()
    center[:376]=False;center[393:]=False;center[:,:376]=False;center[:,393:]=False
    o=t['order']
    payload=dict(fields=fields,ct=ct,sample=xy,shared=valid,chart=eligible)
    dest=out/(t['name']+'.npz')
    with dest.open('xb')as f:np.savez_compressed(f,**payload)
    with np.load(dest,allow_pickle=False)as saved:
        ensure(all(np.array_equal(saved[k],v)for k,v in payload.items()),'Readback error')
    return dict(doc,support=int(valid.sum()),center=int(center.sum()),shape=list(valid.shape),sha=sha(dest),
        same=summarize(fields,valid,o),opposite=summarize(fields,valid,1-o),
        target_same=summarize(fields,center,o),target_opposite=summarize(fields,center,1-o))
def test():
    y,x=np.mgrid[:16,:17];p=np.stack([x,y,np.zeros_like(x)],-1).astype(float)
    n=np.zeros_like(p);n[:,:,2]=1
    ok=np.ones(p.shape[:2],bool)
    ref=(p,n,ok)
    for h,sign,expect in [(0.,1,True),(4.,1,True),(4.001,1,False),(0.,-1,False)]:
        q=p[:,::-1]+h*n
        warn=~ok;warn[2,2]=True
        seen=ok.copy();seen[3,2]=False
        dest,d=link(ref,(q,n*sign,ok),ok,warn,seen)
        expected=np.arange(ok.size).reshape(ok.shape);expected[2:4,2]=-1
        if not expect:expected.fill(-1)
        ensure(np.array_equal(dest,expected[:,::-1]),'Incorrect placement or invalid guard')
    scores=np.zeros((4,4,2,16,17),'u1')
    scores[:,:,1,:,3:6]=128
    scores[0,0,0,0,3]=128
    a=summarize(scores,ok,1)
    ensure(a['all_four']['pixels']==47 and a['three_plus']['largest']==48,'Unreliable control')
    ensure(summarize(scores,ok,0)['three_plus']['pixels']==0,'Wrong order')
    print('PASS position, reversed chart, missing, normal, near/far, order and connectivity')
def run(root,folder,out):
    seal=read(folder/'seal.json');ev=read(folder/'evidence/summary.json')
    ensure(seal['config']==sha(folder/'lock.json')and ev['config']['geometry']==sha(folder/'seal.json'),'Wrong experiment')
    todo=read(folder/'lock.json')['todo']
    doc={r['name']:r for r in ev['rows']}
    ensure(len(todo)==2 and set(doc)=={r['name']for r in todo},'Expected both scheduled cases')
    metadata=dict(geometry=sha(folder/'seal.json'),predictions=sha(folder/'evidence/summary.json'),
             code=sha(Path(__file__)),protocol=sha(D/'CONTEXT.md'),studies=[])
    out.mkdir(parents=True)
    for t in todo:
        row=case(root,folder,t,doc[t['name']],seal,out)
        metadata['studies'].append(row)
        print(row['tag'],row['support'],row.get('center'),*[row.get(k,{}).get('all_four')for k in ('same','opposite')],flush=True)
    with (out/'summary.json').open('x',encoding='utf-8')as f:json.dump(metadata,f,sort_keys=True,indent=1)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test',action='store_true')
    for name in ['root','folder','out']:p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    if a.test:test()
    else:run(a.root,a.folder,a.out)
