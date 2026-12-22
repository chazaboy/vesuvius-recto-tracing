"""Uncertainty from resampling physical objects. Repeated rays are never independent units."""
from pathlib import Path
import json,argparse
import numpy as np
def interval(pairs,seed=20261222,draws=10000):
    """Each row contains n, number right with the proposal, number right with the comparator."""
    counts=np.asarray(pairs,dtype='i8')
    if counts.ndim!=2 or counts.shape[1]!=3 or len(counts)<2 or (counts[:,0]<=0).any():raise ValueError('Unmeasured object')
    if (counts<0).any()or(counts[:,1:]>counts[:,0:1]).any():raise ValueError('Counts exceed opportunities')
    rng=np.random.default_rng(seed)
    numerator=counts[:,1]-counts[:,2]
    def rate(a):return 100.*(a[...,1]-a[...,2])/a[...,0]
    total=counts.sum(0)
    dropped=rate(total-counts)
    samples=counts[rng.integers(len(counts),size=(draws,len(counts)))].sum(1)
    return dict(objects=len(counts),percentage_points=float(rate(total)),wins=int((numerator>0).sum()),
        losses=int((numerator<0).sum()),ci=np.percentile(rate(samples),[2.5,97.5]).tolist(),
        exclude_one=[float(dropped.min()),float(dropped.max())])
def exchanged(r):
    result={}
    for d,s in r['paired']['switched'].items():
        rows={k:t['paired']['switched'][d]for k,t in r['scans'].items()}
        group=result[d]={}
        for arm in s['methods']:
            if arm in ('RC14','Plane','Zero'):continue
            group[arm]={}
            for mode in ('all','common'):
                a={}
                for key,t in rows.items():
                    q=t['methods'][arm][mode]
                    denominator=t['total']if mode=='all'else t['shared']
                    a.setdefault(key[:9],[]).append([denominator,t['methods']['RC14'][mode]['both'],q['both']])
                composite=[np.sum(a[k],axis=0)for k in sorted(a)]
                group[arm][mode]=interval(composite)
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ledger',type=Path,default=Path(__file__).resolve().parents[1]/'study.json')
    z=json.loads(p.parse_args().ledger.read_bytes())
    for band,methods in exchanged(z['exchange']).items():
        for k,s in methods.items():print(band,k,s)
if __name__=='__main__':main()
