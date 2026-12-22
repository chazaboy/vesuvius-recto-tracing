"""Grouped cross-validation for a chart-level score combination. Only the first 90 windows."""
from pathlib import Path
import sys,argparse,hashlib
from scipy.optimize import minimize
from scipy.special import expit
from PIL import Image
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import rc14,family14 as gate,automatic14,dev_reader
from panel_order import panels,read,save,sha,ensure,ref,np
from panel_grade import counts

SCHEMES=['four','order','equal','constant','adaptive','villa','scan']
def chart(a,m,c,seal):
    f=ref.asset(m,c,a.root,'origin_label.png',False)
    image=np.asarray(Image.open(f))
    arrays=[];targets=[];parts=[]
    for i,row in enumerate(m['groups'][c]['rows']):
        k=row['uid']
        p=a.dev/(k+'.npy');r=a.dev/(k+'.json')
        ensure(sha(r)==seal['rows'][k]and sha(p)==read(r)['sha'],'Unknown cached scores')
        _,v=dev_reader.ingest(a.inputs/c,row)
        data=np.load(p,allow_pickle=False)
        ensure(data.shape==(12,2,v.sum())and np.isfinite(data).all(),'Development table axes')
        y,x=row['yx']
        labels=image[y:y+384,x:x+384][v]
        ensure(np.isin(labels,[0,1,2,255]).all(),'Unexpected annotation level')
        arrays.append(np.stack([(data[0]+data[1]+data[2]+data[3])*.25,data[8],data[9]]))
        targets.append(labels)
        parts.append(np.full(len(labels),i,'i4'))
    values=np.concatenate(arrays,axis=-1)
    y=np.concatenate(targets)
    windows=np.concatenate(parts)
    features,order,info=gate.summary(values)
    reverse,back,_=gate.summary(values[:,::-1])
    ensure(np.array_equal(reverse[::-1],features)and set(order)==set(1-i for i in back),'Wrong chart reversal')
    return dict(rows=values[:,:,y<2],labels=y[y<2]==1,window=windows[y<2],order=order,
               features=features,central=automatic14.decide(values[0])['orders'],diagnostic=info)
def load(a):
    s=read(a.dev/'done.json');cfg=read(a.dev/'config.json')
    ensure(s['config']==sha(a.dev/'config.json')and cfg['recipes']==list(dev_reader.TOOLS)
           and cfg['manifest']==sha(D/'panel_inputs.json')and len(s['rows'])==90,'Only 90 development windows')
    m,pan=panels()
    groups={}
    for name,entries in pan.items():
        groups[name]=[chart(a,m,c,s)for c in entries]
    ensure(len(groups)==7 and sum(map(len,groups.values()))==17,'Changed object allocation')
    return groups
def sample(data,rng,n=8192):
    pairs=np.concatenate([r['rows'].transpose(2,1,0)for r in data])
    labels=np.concatenate([r['labels']for r in data])
    charts=np.concatenate([np.full(len(r['labels']),i,'i4')for i,r in enumerate(data)])
    features=np.stack([r['features']for r in data])
    available=np.array([[j in r['order']for j in range(2)]for r in data])
    best=np.where(available[charts],pairs.mean(2),-1.).max(1)
    pos=np.flatnonzero(labels);neg=np.flatnonzero(~labels)
    ensure(len(pos)>0 and len(neg)>0,'Empty stratum')
    size=max(len(neg)//20,1)
    top=neg[np.argpartition(best[neg],-size)[-size:]]
    idx=np.stack([rng.choice(pos,n),np.r_[rng.choice(neg,n//2),rng.choice(top,n-n//2)]],1)
    return features,available,charts[idx],pairs[idx].astype('f8')
def problem(groups):
    offset=0;z=[];mask=[];chart=[];values=[]
    for x,m,h,q in groups:
        z.append(x);mask.append(m);chart.append(h+offset);values.append(q);offset+=len(x)
    X=np.concatenate(z);cover=np.concatenate(mask)
    idx=np.concatenate(chart);p=np.concatenate(values)
    def objective(theta):
        b=np.zeros(7);b[:len(theta)]=theta
        w=gate.weights(X,b)
        score=(w[idx]*p).sum(-1)
        best=np.where(cover[idx],score,-2.).argmax(-1)
        # Each independently drawn pair has unit weight. d/dlogit softmax is w_i*(x_i-mu).
        a=np.arange(len(p))[:,None];j=np.arange(2)[None]
        aa=idx*2+best
        top=score[a,j,best]
        d=12.*(top[:,1]-top[:,0])
        loss=np.logaddexp(0.,d).mean()+.0125*(b@b)
        coeff=(12./len(p))*expit(d)[:,None]*np.array([-1.,1.])
        grad=coeff[...,None]*(p[a,j,best]-top[...,None])*w[idx,best]
        reduced=np.stack([np.bincount(aa.ravel(),weights=q.ravel(),minlength=2*len(X))
                    for q in np.moveaxis(grad,-1,0)],1).reshape(len(X),2,3)
        return loss,((X*reduced[...,None]).sum((0,1,2))+.025*b)[:len(theta)]
    return objective
def train(data,dim):
    fun=problem(data)
    theta=np.zeros(dim)
    # A directional derivative independent of the labels' order verifies the analytic gradient.
    vec=np.linspace(-.19,.13,dim)
    delta=1.e-6
    numeric=(fun(vec*(1.+delta))[0]-fun(vec*(1.-delta))[0])/(2*delta)
    ensure(abs(numeric-fun(vec)[1]@vec)<2.e-5,'Ranking gradient')
    opt=minimize(fun,theta,method='L-BFGS-B',bounds=[(-2.,2.)]*dim,jac=True,options={'maxiter':120})
    ensure(opt.success and np.isfinite(opt.x).all(),'The predeclared optimizer did not converge')
    return np.pad(opt.x,(0,7-dim)).tolist()
def test(rows,models):
    y=np.concatenate([r['labels']for r in rows])
    w=np.concatenate([q['window']+16*j for j,q in enumerate(rows)])
    pred={k:[]for k in SCHEMES}
    picks=[]
    for row in rows:
        x=row['rows']
        pred['four'].append(x[0].max(0));pred['order'].append(x[0,row['central']].max(0))
        pred['villa'].append(x[1].max(0));pred['scan'].append(x[2].max(0))
        choices={}
        for code,coef in models.items():
            selection=dict(weights=gate.weights(row['features'],coef).tolist(),orders=row['order'])
            choices[code]=selection
            out=gate.fuse(x,selection)
            reverse=dict(weights=selection['weights'][::-1],orders=sorted(1-j for j in selection['orders']))
            ensure(np.array_equal(out,gate.fuse(x[:,::-1],reverse)[::-1]),'Fusion changed under reversal')
            pred[code].append(out.max(0))
        picks.append(choices)
    items={k:counts(y,np.concatenate(v),w,np.ones(len(y),bool),False)for k,v in pred.items()}
    return items,picks
def criterion(table):
    total={name:sum(y[name]['tp']for y in table.values())for name in SCHEMES}
    delta={name:np.array([(y[name]['tp']-y['four']['tp'])/y[name]['positive']for y in table.values()])for name in SCHEMES}
    mean={name:float(d.mean())for name,d in delta.items()}
    floors={name:float(d.min())for name,d in delta.items()}
    wins={name:int((d>0).sum())for name,d in delta.items()}
    success=(total['adaptive']>total['four']and wins['adaptive']>=4 and
          mean['adaptive']>max(mean['equal'],mean['constant'])and floors['adaptive']>=-.05)
    fallback=total['equal']>total['order']and mean['equal']>mean['order']and floors['equal']>=-.05
    return dict(total=total,mean_delta=mean,worst_delta=floors,positive_objects=wins,
                selected='adaptive'if success else 'equal'if fallback else'order')
def run(a):
    data=load(a)
    rng=np.random.default_rng(127240)
    samples={group:sample(rows,rng)for group,rows in data.items()}
    table={};folds={}
    for group,rows in data.items():
        fit=[v for k,v in samples.items()if k!=group]
        models={'equal':[0.]*7,'constant':train(fit,2),'adaptive':train(fit,7)}
        summary,choices=test(rows,models)
        folds[group]=dict(fit=[k for k in samples if k!=group],coef=models,choices=choices)
        table[group]=summary
        print(group,*[table[group][k]['tp']for k in SCHEMES],flush=True)
    decision=criterion(table)
    entire=list(samples.values())
    policy=dict(rule=decision['selected'],adaptive=train(entire,7),constant=train(entire,2),equal=[0.]*7)
    a.out.mkdir(exist_ok=True,parents=True)
    save(a.out/'gate.json',policy)
    save(a.out/'development.json',dict(table=table,folds=folds,decision=decision,
         training=sha(a.dev/'done.json'),implementation=sha(Path(gate.__file__)),code=sha(Path(__file__)),
         output=sha(a.out/'gate.json')))
    print(decision,policy,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','inputs','dev','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
