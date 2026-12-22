"""Additional matched-coverage evaluation of saved winding predictions. No retraining."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

LABELS=['target','competitor','both','neither','uncovered']
def require(test,why):
    if not test:raise ValueError(why)
def dot(x,y):
    return np.einsum('...j,...j->...',x,y)
def facets(g):
    """Both triangles of fully measured quadrilaterals, clockwise or counterclockwise."""
    o,a,b,c=g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]
    mask=np.isfinite(np.stack([o,a,b,c])).all((0,3))
    p,q,r=[np.concatenate([u[mask],v[mask]])for u,v in ((o,o),(a,b),(b,c))]
    return p,q-p,r-p
def distances(tris,point,direction,span):
    """Möller–Trumbore line intersections, signed distance from the target."""
    p,e,f=tris
    h=np.cross(direction,f)
    det=dot(e,h)
    s=point-p
    k=np.cross(s,e)
    inv=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1e-10)
    a=dot(s,h)*inv
    b=dot(k,direction)*inv
    t=dot(k,f)*inv
    hits=np.sort(t[(inv!=0)&(a>=-1.e-9)&(b>=-1.e-9)&(a+b<=1+1.e-9)&(t>=-16)&(t<=span+16)])
    if not len(hits):return hits
    return hits[np.r_[True,np.diff(hits)>1.e-5]]
def reference(t,other,ok):
    gap=np.where(ok,np.linalg.norm(other-t[:,None],axis=-1),np.inf)
    closest=gap.argmin(1)
    size=gap.min(1)
    require((np.isfinite(size)&(size>0)).all(),'Need a distinct neighbor')
    return (other[np.arange(len(t)),closest]-t)/size[:,None],size
def rate(grid,t,directions,span):
    g=grid.astype('f8',copy=False)
    require(g.ndim==3 and g.shape[-1]==3,'Bad XYZ surface')
    triangles=facets(g)
    area=np.linalg.norm(np.cross(*triangles[1:]),axis=1).sum()/2
    outcomes=[];counts=[]
    for pt,d,n in zip(t,directions,span,strict=True):
        z=distances(triangles,pt,d,n)
        counts.append(len(z))
        a=np.any(np.abs(z)<=4.)
        b=np.any(np.abs(z-n)<=4.)
        outcomes.append(4 if not len(z)else 2 if a and b else 0 if a else 1 if b else 3)
    return dict(codes=outcomes,count=counts,area=float(area),nodes=int(np.isfinite(g).all(-1).sum()))
def checked_tests():
    g=np.array([[[-2,-2,0],[2,-2,0]],[[-2,2,0],[2,2,0]]],float)
    target=np.array([[0.,0,0],[0.,0,-10],[0.,0,-3],[0.,0,-6],[9.,0,0],[0.,0,17]])
    ct=target+np.array([0.,0.,10.])
    ct[2,2]=1.
    ct[3,2]=6.
    d,s=reference(target,ct[:,None],np.ones((6,1),bool))
    for matrix in [np.eye(3),np.array([[0,1,0],[0,0,-1],[-1,0,0]])]:
        for chart in (g,g[::-1]):
            r=rate(chart@matrix,target@matrix,d@matrix,s)
            require(r['codes']==[0,1,2,3,4,4] and r['count']==[1,1,1,1,0,0] and r['area']==16,'Intersection regression')
    cut=g.copy();cut[0,0]=np.nan
    require(not any(rate(cut,target,d,s)['count']),'Must not bridge an absent corner')
    folded=np.concatenate([g,g[:1]+[0,0,20]])
    require(rate(folded,target,d,s)['count'][0]==2,'Unexpected crossing count')
def summary(rows,names):
    require(len(rows)>0 and len(names)>=2,'Missing matched records')
    station=np.repeat([r['station']for r in rows],10)
    bins=np.unique(station)
    runs=np.random.default_rng(250342).integers(0,len(bins),(10000,len(bins)))
    cat=lambda k,v:np.concatenate([r['scores'][k][v]for r in rows])
    values={k:cat(k,'codes')for k in names}
    counts={k:cat(k,'count')for k in names}
    wide=np.concatenate([r['separated']for r in rows]).astype(bool)
    joint=np.logical_and.reduce([counts[k]>0 for k in names])
    single=np.logical_and.reduce([counts[k]==1 for k in names])
    subsets={'all':np.ones(len(station),bool),'separated':wide,'common':joint,'common_separated':joint&wide,
             'single':single,'single_separated':single&wide}
    groups={}
    for k in names[:-1]:
        subsets['paired_'+k]=(counts[k]>0)&(counts[names[-1]]>0)
    for label,mask in subsets.items():
        scores={k:np.bincount(x[mask],minlength=5).tolist()for k,x in values.items()}
        stats={}
        for k in names[:-1]:
            comparison=[]
            for event in [0,1]:
                effect=((values[names[-1]]==event).astype(int)-(values[k]==event).astype(int))*mask
                block=np.array([effect[station==j].sum()for j in bins])
                comparison.append(dict(net=int(block.sum()),stations=block.tolist(),
                    ci=np.percentile(block[runs].sum(1),[2.5,97.5]).tolist()))
            stats[k]=comparison
        groups[label]=dict(n=int(mask.sum()),counts=scores,paired=stats)
    return dict(labels=LABELS,groups=groups,rows=rows,arms=names)
def main(a):
    import turn_replay as turns
    checked_tests()
    names=['original','mounted','joint' if a.cohort=='third'else 'texture']
    folder=a.predictions
    hashes=json.loads((folder/'predictions.json').read_bytes())
    axis=sorted(turns.document(a,turns.MAN['axis'],'axis.z')['control_points'],key=lambda r:r['z'])
    rows=[]
    for j,(i,*g)in enumerate(turns.MAN['cohorts'][a.cohort]):
        for turn in range(3):
            files=[folder/f'{j}-{turn}-{k}.npy'for k in names]
            if not any(f.name in hashes for f in files):continue
            v,c=turns.load_line(a,i)
            t,r,ok=turns.competitors(v,c,axis,g[turn],turn)
            direction,span=reference(t,r,ok)
            scores={}
            for k,f in zip(names,files):
                require(hashlib.sha256(f.read_bytes()).hexdigest()==hashes[f.name],'Unsealed prediction')
                scores[k]=rate(np.load(f,allow_pickle=False),t,direction,span)
            rows.append(dict(station=j,turn=turn,separated=(span>8).tolist(),scores=scores))
    report=summary(rows,names)
    print(report['groups']['common'])
    with a.out.open('x',encoding='utf8')as f:json.dump(report,f,allow_nan=False,indent=1)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lines',type=Path,required=True)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cohort',choices=['replication','third'],default='third')
    main(p.parse_args(namespace=argparse.Namespace(fetch=False)))
