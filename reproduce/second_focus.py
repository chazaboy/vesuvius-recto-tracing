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
    if getattr(a,'recto',False):
        import bent14,curved14,recto_action
        opts.update(recto=True,half=False,first=sha(a.root/'focus'/'seal.json'))
        opts['files'].update({p.name:sha(p) for p in [Path(z.__file__)for z in
                            (bent14,curved14,recto_action,recto_action.net)]+[recto_action.MODEL,D/'RETRACE.md']})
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
    p.add_argument('--recto',action='store_true',help='Retain positions, replace the two-stage solver with the frozen full-precision recto model')
    for key in ('root','weights','ink864'):p.add_argument('--'+key,type=Path,required=key=='root')
    a=p.parse_args()
    check(__debug__,'Run without -O')
    a.remote=a.root/('focus_recto' if a.recto else 'focus')
    a.out=a.root/(a.remote.name+('_wide' if a.phase.startswith('wide-') else ''))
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
        if a.recto and a.phase=='run'and (a.remote/'seal.json').is_file():
            old=a.root/'focus'
            def positions(folder):
                proof=read(folder/'seal.json')
                result={}
                for key,stamp in proof['files'].items():
                    f=folder/(key+'.json')
                    check(sha(f)==stamp,'Different seal')
                    file=folder/key/'review.json'
                    check(sha(file)==read(f)['files']['review.json'],'Changed positions')
                    t=read(file)
                    result[key]=[t['source'],t['target'],[{k:v.get(k)for k in ('index','axis','sign','ij','marks','distance')}for v in t['views']]]
                return result
            chosen=positions(a.remote)
            check(positions(old)==chosen and len(chosen)==18,'Guide drift')
            save(a.remote/'registration.json',dict(before=sha(old/'seal.json'),after=sha(a.remote/'seal.json'),
                   targets=len(chosen),guides=sum(len(v[-1])for v in chosen.values())))
    finally:base.requested,ev.original,wide.selection=prior
if __name__=='__main__':main()
