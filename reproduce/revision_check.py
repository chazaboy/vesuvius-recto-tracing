"""Place seven whole-strip proposals per roll, ignoring both grading meshes until sealing."""
from pathlib import Path
import time,sys,argparse
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import paired_surfaces as pair,revise14 as edit
from paired_surfaces import torch,np,w,require,lock,sha,read
clock=time.perf_counter
MODEL=pair.BASE/'core14/direct-6400.npz'
def config(a):
    files=[Path(__file__),Path(pair.__file__),D/'pair_grade.py',D/'revision_grade.py',MODEL,
       *[Path(v.__file__)for v in (edit,edit.axiswide14,edit.fixed14,edit.guidenet,edit.review14)],
        MODEL.parent/'rapid14.py']
    return dict(inputs=sha(a.inputs),primary=sha(a.primary/'sealed.json'),direct=sha(a.direct/'sealed.json'),
       torch=str(torch.__version__),device=a.device,per_roll=7,programs={p.name:sha(p)for p in files})
def sealed(a,k):
    source=read(a.primary/'sealed.json')
    aux=read(a.direct/'sealed.json')
    originals={}
    for key in pair.ARMS+['direct']:
        d=a.primary/k/key if key!='direct'else a.direct/k
        tm=d/'timing.json'
        s=source['traces'][k+'/'+key]if key!='direct'else aux['traces'][k]
        require(sha(tm)==s,'Unsealed geometry')
        originals[key]={(q['id'],q['trace']):(d/(str(q['id'])+'-'+str(q['trace'])+'.npy'),q)for q in read(tm)}
        require(len(originals[key])==36,'Missing geometry')
    return originals
def loaded(inputs,key,i,j):
    p,q=inputs[key][i,j]
    require(sha(p)==q['hash'],'Changed depth before ranking')
    return np.load(p,allow_pickle=False)
def verified(a,k):
    d=a.out/k
    r=read(d/'ranking.json')
    for method,t in r['rows'].items():
        require(len(t['items'])==36 and len(t['selected'])==7 and len(set(t['selected']))==7,'Proposal budget')
        require(t['selected']==sorted(range(36),key=lambda i:(-t['items'][i]['score'],i))[:7],'Ranking mismatch')
        for j,v in enumerate(t['items']):
            p=d/(method+'-'+str(j)+'.npz')
            require(sha(p)==v['digest'],'Proposal changed')
    return r
def one(a,rows,k,model):
    temp=a.out/('.'+k+'-'+str(time.time_ns()))
    temp.mkdir()
    start=clock()
    source=sealed(a,k)
    logs={m:[]for m in pair.ARMS}
    shared=clock()-start
    costs=dict.fromkeys(pair.ARMS,0.)
    for row in rows:
        tick=clock()
        ct=pair.cut(a.root,row)
        origin=np.array(row['origin'])
        shared+=clock()-tick
        i=row['id']
        for j,line in enumerate(row['marks']):
            tick=clock()
            result=edit.decode(ct,np.array(line)-origin,model,True)
            if a.device=='cuda':torch.cuda.synchronize()
            b,n,h,p=result
            require(np.array_equal(h,loaded(source,'direct',i,j),equal_nan=True),'Different direct model')
            shared+=clock()-tick
            for key in np.roll(pair.ARMS,i+j).tolist():
                tick=clock()
                original=loaded(source,key,i,j)
                mesh,valid=edit.measured(b,n,original,ct.shape,origin)
                new,old_depth,new_depth,rec=edit.proposal(ct,origin,result,mesh,valid)
                path=temp/(key+'-'+str(len(logs[key]))+'.npz')
                with path.open('xb')as f:np.savez(f,before=mesh,after=new,measured=valid)
                with np.load(path,allow_pickle=False)as z:
                    require(np.array_equal(z['before'],mesh)and np.array_equal(z['after'],new)and
                            np.array_equal(z['measured'],valid),'Changed readback')
                logs[key].append(dict(id=i,trace=j,digest=sha(path),**rec))
                costs[key]+=clock()-tick
    out={}
    for key,lines in logs.items():
        t=clock()
        selection=sorted(range(36),key=lambda i:(-lines[i]['score'],i))[:7]
        f=temp/(key+'.json')
        lock(f,dict(items=lines,selected=selection))
        require(read(f)==dict(items=lines,selected=selection),'Selection changed')
        s=costs[key]+clock()-t
        out[key]=dict(items=lines,selected=selection,seconds=shared+s,own=s,
             previous=max(q['t']for path,q in source[key].values()))
    lock(temp/'ranking.json',dict(rows=out,common=shared,total=clock()-start))
    temp.rename(a.out/k)
@torch.inference_mode()
def run(a,doc):
    cfg=config(a)
    lock(a.out/'config.json',cfg)
    model=edit.guidenet.load(MODEL,a.device)
    k=w.META['groups']['original31'][0]
    edit.decode(w.reader(a,k,'volume'),w.inputs(a,k)[0][1],model,True)
    if a.device=='cuda':torch.cuda.synchronize()
    data={}
    for k in pair.KEYS:
        if (a.out/'pause').exists():return
        if not (a.out/k).exists():one(a,doc[k],k,model)
        z=verified(a,k);data[k]=sha(a.out/k/'ranking.json')
        print(k,len(z['rows']),round(z['common'],3),round(z['total'],3),flush=True)
    require(cfg==config(a),'Configuration changed')
    lock(a.out/'sealed.json',dict(config=sha(a.out/'config.json'),files=data))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['run','grade'])
    for key in ('inputs','root','primary','out','direct','scroll-trace','cubes','references'):
        p.add_argument('--'+key,type=Path,required=key!='references')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a=p.parse_args();a.secondary=None;a.fetch=False
    require(__debug__,'Run Python without -O')
    w.setup(a)
    doc=pair.release_inputs(a.root,read(a.inputs))
    if a.phase=='run':run(a,doc)
    else:
        import revision_grade
        revision_grade.grade(a,doc)
