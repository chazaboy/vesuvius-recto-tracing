"""Inspect positions passing the alternate four-start check. Exploratory, outside the primary clocks."""
from pathlib import Path
import argparse,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import second_focus as assay,map_context as common
from second_focus import read,sha,save,check,fs,wide,ev,torch,np,base
from scipy import ndimage as nd
def earlier(root):
    folder=root/'focus_recto'
    loc=folder/'evidence/summary.json'
    rows=read(loc)
    check(sha(folder/'seal.json')==rows['plan']['seal'],'Changed recto solve')
    check(len(rows['rows'])==18 and len({r['tag']['name']for r in rows['rows']})==18,'Incomplete controls')
    return rows['rows']
def selection(records):
    skip=set(read(D/'focus_wide_blocks.json')['sites'])
    eligible=[v for v in records if v['complete']['allchecks'] and v['tag']['name']not in skip]
    order=lambda r:(-r['complete']['largest'],-r['complete']['allchecks'],r['tag']['name'])
    done=set();take=set()
    for item in sorted(eligible,key=order):
        k=item['tag']['roll']
        if k in done:continue
        done.add(k)
        take.add(item['tag']['name'])
        if len(take)==3:break
    return take
def plan(root,wide=True):
    check(wide,'Only additional wider views')
    choices=earlier(root)
    todo,rows=fs.plan(root)
    targets=selection(choices)
    check([v['tag']['name']for v in choices]==[v['name']for v in todo['todo']],'Fixed assignments')
    todo.update(todo=[s for s in todo['todo']if s['name']in targets],evidence=sha(root/'focus_recto/evidence/summary.json'))
    for t in todo['todo']:
        t['region']=fs.p.nearby(root,rows[t['uid']],t,True)
        check(len(t['region']['blocks'])<=1100,'Unplanned acquisition')
    return todo,rows
def component(mask,chosen):
    labels,k=nd.label(mask,np.ones((3,3),'u1'))
    lab=np.unique(labels[chosen]);lab=lab[lab!=0]
    check(len(lab),'Empty retained component')
    idx=lab[np.argmax(np.bincount(labels.ravel())[lab])]
    region=labels==idx
    y,x=np.nonzero(region)
    measure=nd.distance_transform_edt(np.pad(region,1))[1:-1,1:-1]
    local=measure[chosen&region]
    check(len(local)>0,'No context')
    return dict(pixels=int(len(x)),span=[int(np.ptp(y))+1,int(np.ptp(x))+1],
        major=int(len(lab)),max_diameter=float(measure.max()*2),local_min_diameter=float(local.min()*2))
def inspect(root):
    records=earlier(root);result={}
    for row in records:
        if not row['complete']['allchecks']:continue
        t=row['tag'];name=t['name'];o=t['order'];data=root/'focus_recto/evidence'/name
        views=[]
        fields=[]
        for j in range(-1,4):
            p=data/f'view-{j}.npz'
            check(sha(p)==row['files'][p.name],'View changed')
            with np.load(p,allow_pickle=False)as z:
                ok=z['passed'][:,o].all(0)&z['short'][o]&z['clean']
                views.append((ok,z['q'],z['distance']))
                f=z['scores']
                check(f.shape==(4,5,2,384,384),'Expected saved raw evidence')
                safe=z['interior']&~z['warning']&z['known'].all(0)
                joint=safe&((f[:,:4,o]>=128)&(f[:,:4,1-o]<128)).all((0,1))&(f[:,4,o]<128).all(0)
                fields.append((safe,joint))
        hit=np.logical_and.reduce([r[0]for r in views])
        check(hit.sum()==row['complete']['allchecks'],'Count changed')
        per=[]
        for (ok,q,dist),(safe,joint)in zip(views,fields,strict=True):
            chosen=np.zeros_like(safe)
            chosen.ravel()[q[hit]]=True
            check((joint|~chosen).all(),'Local votes changed')
            r=component(joint,chosen)
            labels=nd.label(joint,np.ones((3,3),'u1'))[0]
            a=labels[chosen]
            touched=np.unique(a)
            main=touched[np.argmax(np.bincount(labels.ravel())[touched])]
            r.update(unique=int(chosen.sum()),support=int(safe.sum()),total=int(joint.sum()),
                     edge=bool((nd.binary_dilation(labels==main)&~safe).any()),
                     distance=np.percentile(dist[hit],[5,50,95]).tolist())
            per.append(r)
        worst=np.max([r[2]for r in views],axis=0)
        result[name]=dict(pass4=int(hit.sum()),pass2=int((hit&(worst<=2)).sum()),by=per)
        print(name,result[name]['pass4'],result[name]['pass2'],[r['unique']for r in per],per[0],flush=True)
    (root/'referrals').mkdir(exist_ok=True)
    save(root/'referrals/review.json',dict(result=result,protocol=sha(D/'REFERRAL.md'),
         script=sha(Path(__file__)),inputs=sha(root/'focus_recto/evidence/summary.json')))
def prepare(a):
    import bent14,curved14,recto_action
    plan0,rows=plan(a.root)
    manifest=D/'referral_blocks.json'
    idx=read(manifest);records=earlier(a.root)
    check(idx['selection']==sha(Path(__file__))and set(idx['sites'])==set(idx['blocks'])==selection(records),'Changed referral list')
    for t in plan0['todo']:
        name=t['name'];row=rows[t['uid']]
        check(t['region']['blocks']==sorted(idx['blocks'][name]),'Coverage changed')
        for b,s in idx['blocks'][name].items():
            if b in row['blocks']:check(s==row['blocks'][b],'Different CT source')
        check(idx['sites'][name]=={q:t[q] for q in idx['sites'][name]},'Altered target')
    plan0.update(device=a.device,recto=True,half=False,index=sha(manifest),parent=sha(a.root/'focus_recto/seal.json'),
        code={p.name:sha(p)for p in [Path(v.__file__)for v in [fs,base,ev,wide,assay,common,wide.pan,wide.sparse14,
                bent14,curved14,recto_action,recto_action.net]]+[recto_action.MODEL,Path(__file__),D/'REFERRAL.md']})
    return plan0,rows,idx['blocks'],{r['tag']['name']:r for r in records}
def mapped(a):
    folder=a.out;out=a.root/'common_referral'
    seal=read(folder/'seal.json');doc=read(folder/'evidence/summary.json')
    check(seal['config']==sha(folder/'lock.json')and doc['config']['geometry']==sha(folder/'seal.json'),'Recheck changed')
    todo=read(folder/'lock.json')['todo']
    records={r['name']:r for r in doc['rows']}
    check(selection(earlier(a.root))==set(records)=={r['name']for r in todo},'Referral mismatch')
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    for t in todo:
        r=common.case(a.root,folder,t,records[t['name']],seal,out)
        results.append(r)
        print(r['tag'],r['support'],r.get('center'),r.get('same',{}).get('all_four'),flush=True)
    save(out/'summary.json',dict(geometry=sha(folder/'seal.json'),predictions=sha(folder/'evidence/summary.json'),
             code=sha(Path(__file__)),protocol=sha(D/'REFERRAL.md'),studies=results))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['inspect','run','grade','map','data'])
    p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    p.add_argument('--fetch',action='store_true')
    for k in ['root','ink864','weights']:p.add_argument('--'+k,type=Path,required=k=='root')
    a=p.parse_args()
    a.remote=a.root/'focus_recto';a.out=a.root/'focus_referral_wide';a.recto=True
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    if a.phase=='inspect':return inspect(a.root)
    if a.phase=='map':return mapped(a)
    before=wide.prepare,base.requested
    try:
        wide.prepare=prepare
        base.requested=lambda opts,_:prepare(opts)[:3]
        {'run':wide.run,'grade':wide.grade,'data':base.prep}[a.phase](a)
    finally:wide.prepare,base.requested=before
if __name__=='__main__':main()
