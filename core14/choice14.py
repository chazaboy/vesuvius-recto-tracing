"""Training-free calculation of evidence for a second layer order.
Use for proposal ranking only. A skipped view is never a negative control.
"""
import numpy as np
NAMES=('v3','v4','argus','bhand')
def priority(s,v):
    if s.shape!=(2,*v.shape)or v.dtype!=bool or not v.any():raise ValueError('No aligned measurements')
    # Spatial support from one or more independent readers, without using any ink labels.
    a=s[:,v]
    x=a**4
    mass=x.mean(1)+.0001
    high=np.quantile(a,.97,axis=1)
    peak=np.quantile(a,.995,axis=1)
    score=mass**.25+.5*high+.25*peak
    k=int(np.argmax(score))
    return k,float(score[k]/max(.02,score[1-k])),float(high[k])
def choose(first,v,mode='default'):
    if mode=='both':return [0,1]
    k,ratio,peak=priority(first,v)
    if mode=='top':return [k]
    if mode=='default':return [k]if ratio>=1.5 and peak>=.35 else[0,1]
    if mode=='strict':return [k]if ratio>=2.5 and peak>=.5 else[0,1]
    raise ValueError('Unknown choice policy')
def score(allprob,available):
    if available.shape!=allprob.shape[:2]or not np.all(available[0]):raise ValueError('Start with both orders')
    s=(allprob*available[...,None,None]).sum(0)/available.sum(0)[:,None,None].astype('f4')
    return s
def replay(p,v,mode='default',start=(0,),readers=(0,1,2,3)):
    seen=np.zeros((4,2),bool)
    seen[list(start),:]=True
    if not v.any():return p[0]*0,0,[]
    orders=choose(p[list(start)].mean(0),v,mode)
    seen[np.ix_(list(readers),orders)]=True
    s=score(p,seen)
    return s,int(seen.sum()),orders
