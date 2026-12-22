"""Reopen a completed inspect_one example and add both corrected reference charts.

Never use these post-scoring overlays as tracing inputs. The two charts can
describe a turn, a nearby fold, an overlapping estimate or a poorly traced region.
"""
from pathlib import Path
import sys,argparse
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import inspect_one as sample
from inspect_one import np,read,sha,io14,require,compare14,CASES

def one(a,case):
    base=a.example/case if a.case=='all'else a.example
    spec,guide,ct=sample.inputs(a,case)
    marker=read(base/'predicted.json')
    org=np.asarray(guide['origin'])
    require(marker['input_sha']==io14.digest(ct) and marker['site']==spec['id']and
       marker['slot']==guide['line'] and marker['marks']==sha(base/'guide.json')and
       read(base/'guide.json')['marks']==guide['marks'],'Different guide or CT')
    paths=[base/'proposed.tifxyz',base/'input.tifxyz']
    for f,k in zip(paths,['after','before'],strict=True):
        grid,_,_,reg=io14.read_mesh(f)
        require(io14.digest(grid)==marker[k]and reg['volume']==spec['scan'][:14],'Mesh or CT registration changed')
    sample.refs(a,spec,guide)
    ids=[spec['key'],read(D/'replication_second.json')[str(spec['id'])]['name']]
    names=['RC14','v5 · widened'if marker['source']=='Wide'else 'Earlier solver','A · supplied sheet','B · near chart']
    for name in ids:
        path=a.root/'surfaces'/name
        grid,v,delta,meta=io14.read_mesh(path)
        require(meta['uuid']==name and meta['scan']==spec['scan']and meta['scroll']==spec['roll']
                and meta['voxel_size_um']==spec['pitch']and delta==2.,'Reference for a different scan')
        paths.append(path)
    # The same prediction-only point used in the original example, without re-centering from A/B.
    xyz=read(base/'review/review.json')['xyz']
    out=a.out/case if a.case=='all'else a.out
    res=compare14.build((ct,org,None),paths,names,xyz,out,spec['scan'][:14],size=256,
                  slices=33,interval=2,um=spec['pitch'],unregistered=True)
    meta=read(out/'comparison.json')
    require(meta['focus']==xyz and meta['volume']==spec['scan'][:14],'Changed position')
    require(sha(out/'index.html')==res['html'],'View hash')
    counts=meta['slices'][meta['initial']]['segments']
    print(case,spec['roll'],len(meta['slices']),counts,flush=True)
def main():
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument('--case',choices=['all']+CASES,default='typical')
    for n in ['root','example','out']:c.add_argument('--'+n,type=Path,required=True)
    a=c.parse_args();a.fetch=False
    for k in CASES if a.case=='all'else [a.case]:one(a,k)
if __name__=='__main__':main()
