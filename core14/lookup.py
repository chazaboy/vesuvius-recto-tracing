"""Calibrate direction-preserving weights on previously judged windows per material.
Only the strongest one of two opposite layer orders is ever used for ranking.
"""
import numpy as np
GRID=(0.,1/3,2/3,1.)
def scores(center,side,weight):
    if weight not in GRID:raise ValueError('Unknown orientation weight')
    return center*(1.-weight)+side*weight
def calibrate(c,t,gt,order,select):
    if c.shape!=t.shape or c.shape!=(2,len(gt)):raise ValueError('Unsupported calibration shape')
    if len(gt)<50000 or int(gt.sum())<1000:return dict(weight=2/3,trial=[],source='uncalibrated')
    cap=int((~gt).sum())//100
    hits=[]
    for w in GRID:
        b=scores(c,t,w).max(0)
        hits.append(int(gt[select(b,~gt,order,cap)].sum()))
    # Keep the cheaper center if its measured recall is within two percent of the best.
    i=int(np.argmax(hits))
    if hits[0]>=.98*hits[i]:i=0
    return dict(weight=GRID[i],trial=hits,source='prior windows',positives=int(gt.sum()),negatives=int((~gt).sum()),budget=cap)

def policy(table,material,seconds=5,windows=1):
    if windows<=0 or seconds<=0:raise ValueError('Positive time and work required')
    row=table.get(material,{})
    w=row.get('weight',2/3)
    # Capacity estimated on development windows. Never change midway through a sheet.
    if seconds/windows<.22:w=0.
    return w
