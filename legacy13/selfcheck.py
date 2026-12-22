"""Offline CPU smoke checks. No CT scans, models or network required."""
from pathlib import Path
import sys,uuid,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import rc13tool as tool
from baseline12 import views
from fast12 import fast_views
from inkrefresh.io import load_mesh

def check(root):
    y,x=np.indices((25,25))
    grid=np.stack((80+20*x,80+20*y,np.full_like(y,120)),axis=2).astype('f4')
    grid[11:14,11:14]=-1
    old=root/'sample.tifxyz'
    tool.write_mesh(old,grid,old,{})
    a=np.zeros((62,160,160),'u1')
    a[29:32]=255
    np.save(root/'field.npy',a)
    patch=root/'components.npz'
    counts=tool.propose(old,root/'field.npy',(0,0,0),patch)
    assert counts['new_vertices']==9,counts
    candidate=root/'review.tifxyz'
    tool.apply_one(old,patch,12,12,candidate)
    assert np.max(np.abs(tool.source(candidate)[0][11:14,11:14,2]-120))<1.e-3
    for args in [(old,patch,0,0,root/'reject.tifxyz'),(candidate,patch,12,12,root/'stale.tifxyz')]:
        try:tool.apply_one(*args)
        except ValueError:pass
        else:raise AssertionError('unsafe proposal')
    restored=root/'restored.tifxyz'
    tool.revert(candidate,restored)
    assert np.array_equal(load_mesh(restored)[0],grid)
    rng=np.random.default_rng(81203)
    for depth in [21,25]:
        vol=rng.integers(0,256,(depth,64,64),dtype='u1')
        for method in ['D3o','D6','D6_v2']:
            slow=views(vol,method)
            quick=fast_views(vol,method)
            assert len(slow)==len(quick)
            assert all(np.array_equal(a,b) for a,b in zip(slow,quick))
    print('OK: shape, approval, stale rejection, rollback, depth equivalence')
if __name__=='__main__':
    home=Path(__file__).resolve().parent
    temp=home/('rc13-smoke-'+uuid.uuid4().hex)
    temp.mkdir()
    try:check(temp)
    finally:
        if temp.resolve()==home/temp.name:shutil.rmtree(temp)
