"""Advance four independently seeded surfaces around the selected first-look candidates.

Do not fetch any new observations until the local read is frozen. This procedure
uses only the primary chart. It does not use the surfaces reserved for grading.
"""
from pathlib import Path
import sys,time,argparse,os
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import rc14
import recheck14 as rc, guides14,march14
import remote_plan,active_read
from atlas_access import catalog,block,check,sha,read,save,np
from survey_support import getcube,torch
from concurrent.futures import ThreadPoolExecutor

def requested(a,wide=False):
    path=D/('pan_blocks.json'if wide else'remote_blocks.json')
    m=read(path)
    groups=catalog()['sites']
    rows={r['id']:r for items in groups.values()for r in items}
    opts=remote_plan.choices(a.active,groups,active_read.ARMS)
    if wide:
        opts['todo']=[o for o in opts['todo']if o['name'] in m['sites']]
    chosen={t['name']:{k:t[k]for k in ('uid','role','arm','yx','order')}for t in opts['todo']}
    check(m['sites']==chosen and set(m['blocks'])==set(chosen),'Local selection differs. Inspect changes before comparing.')
    for t in opts['todo']:
        name=t['name']
        row=rows[t['uid']]
        region=remote_plan.nearby(a.root,row,t,wide)
        check(region['blocks']==sorted(m['blocks'][name]),'Guide support changed')
        t.update(region=region)
        for b,d in m['blocks'][name].items():
            if b in row['blocks']:check(row['blocks'][b]==d,'Mismatched block used in prior experiment')
    opts.update(index=sha(path),device=a.device,
        files={p.name:sha(p)for p in [Path(z.__file__)for z in [rc,rc.front14,rc.relax,guides14,march14,remote_plan]]+
               [Path(__file__),D.parent/'core14/native-guide/guide-16000.npz']})
    return opts,rows,m['blocks']
def scanned(row,values):
    valid={k:v for k,v in values.items()if v}
    check(len(valid)>0,'No blocks in expanded region')
    return dict(row,blocks=valid)
def prep(a):
    plan,rows,blocks=requested(a,a.phase=='wide-data')
    for t in plan['todo']:
        r=scanned(rows[t['uid']],blocks[t['name']])
        with ThreadPoolExecutor(max_workers=4)as pool:
            def verify(k):
                block(a.root,r,k,a.fetch)
            list(pool.map(verify,r['blocks']))
        print(t['name'],len(r['blocks']),flush=True)

def digest_table(p):
    return {f.relative_to(p).as_posix():sha(f)for f in p.rglob('*')if f.is_file()}
@torch.inference_mode()
def run(a):
    plan,rows,blocks=requested(a)
    save(a.out/'lock.json',plan)
    records={}
    for t in plan['todo']:
        if (a.out/'pause').exists():return
        name=t['name']
        row=rows[t['uid']]
        dest=a.out/name
        receipt=a.out/(name+'.json')
        if not dest.exists():
            tick=time.perf_counter()
            ct,v,origin=getcube(scanned(row,blocks[name]),a.root)
            data=ct,origin,v
            src=a.root/'surfaces'/row['key']
            yx=np.array(t['region']['yx'])
            rc.recheck(data,src,yx,dest,a.device,row['pitch'],half_extents=(192,192),arc=True,adaptive=True,
                       recto=getattr(a,'recto',False))
            del data,ct
            seconds=time.perf_counter()-tick
        else:seconds=read(receipt)['seconds']if receipt.exists()else None
        doc=read(dest/'review.json')
        check(np.linalg.norm(np.array(doc['target'])-t['xyz'])<.002,'Registration changed')
        check(len(doc['views'])<=4 and doc['planned']==len(doc['views']),'Changed number of views')
        save(receipt,dict(files=digest_table(dest),seconds=seconds))
        records[name]=sha(receipt)
        print(name,doc['completed'],[v.get('registered',v.get('reason'))for v in doc['views']],round(seconds or 0,2),flush=True)
    save(a.out/'seal.json',dict(plan=sha(a.out/'lock.json'),files=records))

def validated(a):
    plan,rows,blocks=requested(a)
    seal=read(a.out/'seal.json')
    check(seal['plan']==sha(a.out/'lock.json')and read(a.out/'lock.json')==plan,'Different geometry or code')
    for t in plan['todo']:
        name=t['name']
        path=a.out/(name+'.json')
        check(sha(path)==seal['files'][name]and read(path)['files']==digest_table(a.out/name),'Surface changed')
    return plan,rows,blocks
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('data','run','grade','wide-data'))
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'))
    for key in ('root','active','out','weights','ink864'):
        p.add_argument('--'+key,type=Path,required=key in ('root','active','out'))
    a=p.parse_args()
    check(__debug__,'Use Python without -O')
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if a.phase.endswith('data'):return prep(a)
    if a.phase=='run':return run(a)
    import remote_grade
    remote_grade.grade(a)
if __name__=='__main__':main()
