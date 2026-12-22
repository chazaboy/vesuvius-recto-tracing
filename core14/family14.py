"""Choose order and weights per registered chart. Input is three independent pairs of score maps."""
import numpy as np
FAMILIES=('four','final','transfer')
def require(ok,reason):
    if not ok:raise ValueError(reason)
def summary(x):
    """Three families, two depth orders, measured positions only. No location features."""
    require(x.ndim==3 and x.shape[:2]==(3,2)and np.isfinite(x).all(),'Need three pairs of finite score maps')
    if not x.shape[-1]:
        return np.zeros((2,3,7)),[0,1],dict(measured=0)
    have=x.shape[-1]
    require(x.min()>=0 and x.max()<=1,'Use probabilities in [0,1]')
    # Bound the cost on long charts. Use identical positions in all six arrays.
    y=x[:,:,::max(1,(have+262143)//262144)].astype(np.float64)
    sd=y.std(-1)
    q0,q5,q1=np.quantile(y,[.5,.95,.99],axis=-1)
    vote=(sd>1.05*sd[:,::-1])&(q1>q1[:,::-1])
    how=vote.sum(0)
    order=[int(how.argmax())]if max(how)>=2 else[0,1]
    mask=y>q5[...,None]
    z=y-y.mean(-1,keepdims=True)
    z/=np.maximum(sd[...,None],1.e-7)
    cor=np.empty((3,2));agreement=np.empty((3,2))
    for m in range(3):
        others=[j for j in range(3)if j!=m]
        cor[m]=np.mean(np.mean(z[m]*z[others],axis=-1),axis=0)
        hit=(mask[m]&mask[others]).sum(-1)
        size=mask[m].sum(-1)+mask[others].sum(-1)
        agreement[m]=(2*hit/np.maximum(1,size)).mean(0)
    features=np.stack([np.log(sd+.001),np.log((sd+.001)/(sd[:,::-1]+.001)),
        np.log(np.maximum(q1-q0,0)+.001),cor,agreement],-1)
    features=(features-features.mean(axis=0)).transpose(1,0,2).clip(-3.,3.)
    intercepts=np.broadcast_to(np.eye(3)[:,1:][None],(2,3,2))
    full=np.concatenate([intercepts,features],-1)
    return full,order,dict(measured=have,sampled=y.shape[-1],votes=vote.astype(int).tolist(),
             sd=sd.tolist(),q99=q1.tolist(),correlation=cor.tolist(),overlap=agreement.tolist())
def weights(x,beta):
    a=np.asarray(beta,dtype='f8')
    require(a.shape==(7,)and np.isfinite(a).all()and abs(a).max()<=2.,'Invalid coefficients')
    t=x@a
    s=np.exp(t-t.max(axis=-1,keepdims=True))
    return s/s.sum(axis=-1,keepdims=True)
def choose(x,beta):
    f,order,info=summary(x)
    p=weights(f,beta)
    return dict(orders=order,weights=p.tolist(),coefficients=list(map(float,beta)),families=list(FAMILIES),**info)
def fuse(x,decision):
    """Both channels available when polarity is ambiguous. Never pool opposing layers."""
    orders=decision['orders']
    require(orders in ([0],[1],[0,1]),'Unknown orientation')
    weights=np.asarray(decision['weights'],dtype=float)
    require(weights.shape==(2,3)and np.allclose(weights.sum(1),1.)and np.all(weights>=0),'Bad family weights')
    require(x.shape[:2]==(3,2),'Check score axes')
    scores=np.zeros(x.shape[1:],'f4')
    for order in orders:scores[order]=sum(np.float32(w)*q for w,q in zip(weights[order],x[:,order]))
    return scores.clip(0.,1.)
