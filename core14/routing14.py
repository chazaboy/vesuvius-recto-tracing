"""Select an ordered reader budget per material, then evaluate extra directions on demand.
No in-session labels or volume identifiers are inputs. Scores from skipped directions do not certify ink.
"""
import numpy as np
from choice14 import choose,score,NAMES
def schedule(seconds,windows,cost=.026):
    if not np.isfinite(seconds)or seconds<=0 or windows<1 or cost<=0:raise ValueError('Invalid resource budget')
    # Reserve 14ms per window for reading, normalizing, storing and checking the result.
    room=seconds/windows-.014
    count=int(np.clip(np.floor(room/(2*cost)),1,4))
    return {1:('v3',),2:('v3','argus'),3:('v3','argus','bhand'),4:NAMES}[count]
def combine(views,mask,run,readers=NAMES,policy='default'):
    if not readers or readers[0]!='v3' or len(set(readers))!=len(readers)or set(readers)-set(NAMES):raise ValueError('Require a unique reader list starting with V3')
    if mask.dtype!=bool or mask.shape!=(384,384):raise ValueError('Expected registered 384 x 384 inputs')
    sampled=np.zeros((4,2),bool)
    values=np.zeros((4,2,384,384),'f4')
    if not mask.any():return values[0],sampled
    if views.shape!=(17,384,384)or not np.isfinite(views).all():raise ValueError('Bad normalized input')
    def use(name,orders):
        ix=NAMES.index(name)
        b=run(name,[views if k==0 else views[::-1]for k in orders])
        if b.shape!=(len(orders),384,384)or not np.isfinite(b).all()or b.min()<0. or b.max()>1.:raise ValueError('Incorrect reader response')
        sampled[ix,orders]=True
        values[ix,orders]=b
    use('v3',[0,1])
    plan=choose(values[0],mask,policy)if len(readers)>1 else [0,1]
    for key in readers[1:]:use(key,plan)
    answer=score(values,sampled)
    answer[:,~mask]=0.
    return answer,sampled
