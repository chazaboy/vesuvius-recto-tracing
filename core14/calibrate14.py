"""Choose an ink proposal policy on separately marked material. Never overwrite a policy."""
from pathlib import Path
import hashlib,time
import numpy as np
from io14 import ensure,sha,save,read,commit,outdir,digest
from ink14 import measured,engines,checkpoints,NAMES,schedule
MENU={'four':tuple((k,0)for k in NAMES),
      'pair':(('v3',0),('argus',0)),
      **{k:((k,0),) for k in NAMES},
      **{k+'-depth':tuple((k,d)for d in (0,-2,2))for k in ('v3','argus')}}
VIEWS=('either','ascending','descending')
VERSION='paired-21-v1'
def identity(ct,v):
    return hashlib.sha256(np.ascontiguousarray(ct).tobytes()+np.ascontiguousarray(v).tobytes()).hexdigest()
def variable(ct,v,model,at):
    ensure(at in (0,-2,2),'Unsupported depth shift')
    if at==0:a=measured(ct,v)
    else:
        from mask_normalize import normalize
        a=normalize(np.where(v[None],np.maximum(ct[2+at:19+at],1),np.uint8(0)))if v.any()else None
    if a is None:return np.zeros((2,384,384),'f4')
    z=model.run([a,a[::-1]])
    ensure(z.dtype==np.float32 and z.shape==(2,384,384)and np.isfinite(z).all()and z.min()>=0 and z.max()<=1,'Bad paired output')
    z[:,~v]=0.
    return z
def rankmap(s,view):
    ensure(view in VIEWS and s.shape[0]==2,'Bad acquisition order')
    return s.max(0)if view=='either'else s[VIEWS.index(view)-1]
def mix(values,name):
    z=values[MENU[name][0]].copy()
    for k in MENU[name][1:]:z+=values[k]
    return z/np.float32(len(MENU[name]))
def quality(z,t):
    # Group equal scores for AP. Interpolate within a tie at the fixed FP count.
    p=int(t.sum());n=len(t)-p
    ensure(n>0 and p>0,'Each calibration group must have positive and negative examples')
    rows=np.argsort(-z,kind='stable')
    ends=np.flatnonzero(np.r_[z[rows[:-1]]!=z[rows[1:]],True])
    tp=np.cumsum(t[rows],dtype=np.int64)[ends];fp=ends+1-tp
    ap=float(np.dot(np.diff(np.r_[0,tp]),tp/(ends+1)))/p
    cap=n//100
    at=np.searchsorted(fp,cap,side='right')
    low=int(tp[at-1])if at else 0
    covered=int(fp[at-1])if at else 0
    r=(low+(int(tp[at])-low)*(cap-covered)/(int(fp[at])-covered))/p
    return float(ap),float(r)
def pick(entries,nets):
    """entries yields (group, stack, support, ink, judged). Test regions must be disjoint."""
    groups={};used=set()
    keys=tuple(dict.fromkeys(g for a in MENU.values()for g in a))
    for group,ct,v,y,known in entries:
        ensure(len(used)<64 and isinstance(group,str)and group,'Choose 2 to 64 independently marked tiles and name their groups')
        ensure(ct.shape==(21,384,384)and ct.dtype==np.uint8 and
               all(z.dtype==bool and z.shape==(384,384)for z in (v,y,known)),'Bad calibration stack or boolean mask')
        ensure(not np.any(y&~known),'Ink outside supervision')
        mask=known&v
        ensure(mask.any(),'Empty supervision in a calibration tile')
        sig=identity(ct,v)
        ensure(sig not in used,'Calibration input is repeated')
        used.add(sig)
        values={k:variable(ct,v,nets[k[0]],k[1])[:,mask]for k in keys}
        groups.setdefault(group,[]).append((y[mask],values))
    ensure(len(groups)>=2,'Use at least two independent calibration groups')
    table={(k,o):[]for k in MENU for o in VIEWS}
    for records in groups.values():
        y=np.concatenate([r[0]for r in records])
        proj={k:np.concatenate([r[1][k]for r in records],1)for k in keys}
        for name in MENU:
            score=mix(proj,name)
            for order in VIEWS:
                ap,r=quality(rankmap(score,order),y)
                table[name,order].append(dict(ap=ap,recall=r))
    ranking=[dict(name=k,order=o,passes=len(MENU[k]),groups=g,
                  utility=float(np.mean([(p['ap']+p['recall'])*.5 for p in g])))for (k,o),g in table.items()]
    ranking.sort(key=lambda r:(-r['utility'],r['passes']))
    return dict(version=VERSION,groups=len(groups),tiles=len(used),calibration=sorted(used),ranking=ranking,
                paired_batches=len(used)*len(keys),note='Calibrated proposal scores. Use the same data orientation. Keep test locations and scans separate.')
def select(doc,seconds,count):
    allowed=len(schedule(seconds,max(1,count)))
    ensure(doc['version']==VERSION,'Bad policy version')
    for q in doc['ranking']:
        name=q['name'];view=q['order']
        ensure(name in MENU and view in VIEWS and q['passes']==len(MENU[name]),'Unsupported policy entry')
        if q['passes']<=allowed:return name,view
    raise ValueError('No applicable policy')
def apply(ct,v,nets,choice,doc):
    ensure(identity(ct,v)not in doc['calibration'],'Refusing to rank a calibration tile as a new measurement')
    name,order=choice
    values={k:variable(ct,v,nets[k[0]],k[1])for k in MENU[name]}
    pair=mix(values,name)
    return pair,rankmap(pair,order)
def calibration(items,weights,out,device):
    paths=checkpoints(weights,NAMES)
    nets=engines(paths,device,True)
    def generate():
        for f in items:
            with np.load(f,allow_pickle=False)as z:
                yield z['group'].item(),z['ct'],z['valid'],z['ink'],z['judged']
    root=outdir(out)
    start=time.perf_counter()
    doc=pick(generate(),nets)
    doc.update(weight_hashes={k:sha(p)for k,p in paths.items()})
    save(root/'policy.json',doc)
    ensure(doc==read(root/'policy.json'),'Policy readback')
    commit(root,out)
    return dict(tiles=doc['tiles'],best=doc['ranking'][0],seconds=time.perf_counter()-start,sha=sha(out/'policy.json'))
def run(docpath,files,weights,out,device,seconds):
    doc=read(docpath)
    paths=checkpoints(weights,NAMES)
    ensure({k:sha(p)for k,p in paths.items()}==doc['weight_hashes'],'Checkpoints differ from calibration')
    name,order=choice=select(doc,seconds,len(files))
    nets=engines({k:paths[k]for k,d in MENU[name]},device,True)
    root=outdir(out)
    entries=[]
    start=time.perf_counter()
    for j,f in enumerate(files):
        with np.load(f,allow_pickle=False)as z:
            ct,v=z['ct'],z['valid']
        measured(ct,v)
        scores,priority=apply(ct,v,nets,choice,doc)
        p=root/f'{j:04}.npz'
        np.savez(p,scores=scores,priority=priority,valid=v)
        with np.load(p,allow_pickle=False)as z:
            ensure(np.array_equal(z['priority'],priority)and np.array_equal(z['scores'],scores),'Map verification failed')
        entries.append(dict(file=p.name,sha=sha(p),source=sha(f),completed=time.perf_counter()-start,valid=int(v.sum())))
    info=dict(plan=MENU[name],order=order,policy=sha(docpath),budget=seconds,elapsed=time.perf_counter()-start,entries=entries)
    save(root/'index.json',info)
    commit(root,out)
    return {k:v for k,v in info.items()if k!='entries'}
