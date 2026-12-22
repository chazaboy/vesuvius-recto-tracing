"""Apply the original four-start assay to the sealed second-panel schedule."""
from pathlib import Path
import sys,hashlib,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import focus_sites as fs,remote_check as base,remote_wide as wide,remote_grade as ev
from remote_check import read,save,check,sha,np,torch
from remote_grade import local,sup
def requested(a,wide=False):
    path=D/('focus_wide_blocks.json'if wide else'focus_blocks.json')
    m=read(path)
    opts,rows=fs.plan(a.root,wide)
    chosen={t['name']:{k:t[k]for k in ('role','clock','uid','arm','order','yx')}for t in opts['todo']}
    check(m['sites']==chosen and set(m['blocks'])==set(chosen)and m['selection']==sha(Path(fs.__file__)),
           'Registered sites changed')
    for t in opts['todo']:
        r=rows[t['uid']]
        blocks=m['blocks'][t['name']]
        check(t['region']['blocks']==sorted(blocks),'Different support')
        for key,sig in blocks.items():
            if key in r['blocks']:check(r['blocks'][key]==sig,'Changed volume')
    opts.update(index=sha(path),device=a.device,files={p.name:sha(p)for p in [Path(z.__file__)for z in
        (base,base.rc,base.rc.front14,base.guides14,base.march14,base.remote_plan,fs,ev)]+
        [Path(__file__),D.parent/'core14/native-guide/guide-16000.npz']})
    return opts,rows,m['blocks']
# The storage directory and the name of the reference arm depend on the clock.

def original(a,row,t,q):
    loc=a.root/t['clock']/row['roll']
    y,x=t['yx']
    off=np.mgrid[-8:9,-8:9].reshape(2,-1).T
    roi=np.ravel_multi_index(tuple((off+[y,x]).T),(384,384))
    base,_=sup.render_now(row,a.root)
    base['p']+=base['offset']
    base['warn']=np.zeros_like(base['v'])
    check(base['v'].ravel()[roi].all()and np.linalg.norm(q-base['p'].reshape(-1,3)[roi],axis=1).max()<.002,
         'Anchor transform changed')
    del base['ct']
    def selected(arm):
        path=loc/arm/(str(t['uid'])+'.npz')
        doc=read(path.with_suffix('.json'))
        check(hashlib.sha256(base['pixels'].tobytes()).hexdigest()==doc['raw'] and sha(path)==doc['sha'],'Different control')
        return path
    with np.load(selected('RC14'if t['clock']=='joint'else'rc14'))as z:reference=z['fields']
    with np.load(selected(t['arm']))as z:
        at=z['at']
        good=np.isin(roi,at)
        idx=np.searchsorted(at,roi[good])
        check(np.array_equal(at[idx],roi[good]),'Different original position')
        earlier=local.direction(z['fields']).reshape(2,-1)[:,roi]&good
        for j in (0,1):
            # The early check kept a 1-D list of core indices, not a full image.
            sparse=z[f'f{j}']
            check(sparse.shape==(5,2,len(at)),'Unregistered early predictions')
            yes=local.direction(sparse[...,None])[:,:,0][:,idx]&z[f'good{j}'][idx]
            earlier[:,good]&=yes
        check(int(earlier.any(0).sum())==t['stable'],'Support at selected site changed')
    return base,roi,earlier,reference
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('data','run','grade','wide-data','wide-run','wide-grade'))
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'))
    p.add_argument('--fetch',action='store_true')
    for key in ('root','weights','ink864'):p.add_argument('--'+key,type=Path,required=key=='root')
    a=p.parse_args()
    check(__debug__,'Run without -O')
    a.remote=a.root/'focus'
    a.out=a.root/('focus_wide'if a.phase.startswith('wide-')else'focus')
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    # Reuse exactly the original four estimators and evaluation. The loader, selection
    # and manifest naming are local to this standalone process and restored on exit.
    prior=base.requested,ev.original,wide.selection
    try:
        base.requested,ev.original,wide.selection=requested,original,fs.wider
        {'data':base.prep,'wide-data':base.prep,'run':base.run,'grade':ev.grade,
            'wide-run':wide.run,'wide-grade':wide.grade}[a.phase](a)
    finally:base.requested,ev.original,wide.selection=prior
if __name__=='__main__':main()
