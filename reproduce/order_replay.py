"""Verify both CT orders and the automatic choice on a frozen IR panel. No training."""
from pathlib import Path
import sys,os,json,hashlib,time,re,argparse
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent),str(D)]
import numpy as np
from PIL import Image
def ensure(flag,why):
    if not flag:raise ValueError(why)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def asset(doc,k,cache,name,network):
    rec=doc['groups'][k];base=cache/k/'assets'
    if not (name=='origin_label.png'or re.fullmatch(r'0\.\d+\.\d+',name)):raise ValueError('Invalid member')
    size,signature=rec['assets'][name]
    path=base/name
    if not path.is_file()and network:
        import requests
        assert doc['url']=='https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/resolve/e5db4e3708dcc9d2377953e48ec13173981775a6/'
        prefix='labels/'if name=='origin_label.png'else'layers.zarr/'
        url=doc['url']+rec['source']+'/'+prefix+name
        ensure(0<size<=2100000,'Unexpected member length')
        with requests.get(url,stream=True,headers={'Accept-Encoding':'identity'},timeout=(12,60))as r:
            r.raise_for_status();raw=r.raw.read(size+1,decode_content=True)
        ensure(len(raw)==size and hashlib.sha256(raw).hexdigest()==signature,'Public input mismatch')
        base.mkdir(exist_ok=True,parents=True)
        with path.open('xb')as f:f.write(raw)
    ensure(path.is_file()and path.stat().st_size==size and sha(path)==signature,'Missing or changed '+str(path))
    return path
def patch(path,r,known):
    import imagecodecs
    y,x=r['yx']
    ct=np.zeros((21,384,384),'u1')
    for name in r['tiles']:
        if name not in known:continue
        p=path/name
        assert sha(p)==known[name]
        _,j,i=map(int,name.split('.'))
        a=np.frombuffer(imagecodecs.blosc_decode(p.read_bytes(),numthreads=1),'u1').reshape(21,256,256)
        l,h=max(y,j*256),min(y+384,j*256+256)
        u,w=max(x,i*256),min(x+384,i*256+256)
        ct[:,l-y:h-y,u-x:w-x]=a[:,l-j*256:h-j*256,u-i*256:w-i*256]
    return ct,ct[2:19].any(0)
def quality(z,t):
    # Group equal scores for AP. Interpolate within a tie at the fixed FP count.
    p=int(t.sum());n=len(t)-p
    ensure(n>0 and p>0,'Each calibration group must have positive and negative examples')
    rows=np.argsort(-z,kind='stable')
    ends=np.flatnonzero(np.r_[z[rows[:-1]]!=z[rows[1:]],True])
    tp=np.cumsum(t[rows],dtype=np.int64)[ends];fp=ends+1-tp
    ap=float(np.dot(np.diff(np.r_[0,tp]),tp/(ends+1)))/p
    return float(ap)
def scatter(x):
    q=x.astype('u8')+np.uint64(0x9E3779B97F4A7C15)
    q=(q^(q>>30))*np.uint64(0xBF58476D1CE4E5B9)
    q=(q^(q>>27))*np.uint64(0x94D049BB133111EB)
    return q^(q>>31)
def stats(y,score,which,turn,allowed=None):
    if allowed is None:allowed=np.ones(len(y),bool)
    assert y.dtype==bool and allowed.dtype==bool and len(y)==len(score)==len(allowed)
    assert np.isfinite(score).all() and score.min()>=0 and score.max()<=1
    n=int(y.sum());background=len(y)-n;cap=background//100
    neg=allowed&~y;take=allowed.copy()
    if neg.sum()>cap:
        cutoff=np.partition(score[neg],len(score[neg])-1-cap)[len(score[neg])-1-cap]
        take=(score>cutoff)&allowed
        left=cap-int((take&neg).sum())
        edge=score==cutoff
        index=np.flatnonzero(edge&neg)
        gate=np.partition(scatter(index),left)[left]
        at=np.flatnonzero(edge&allowed)
        take[at]=scatter(at)<gate
    fixed=(score>=.5)&allowed
    per=np.bincount(which[neg&take],minlength=int(which.max())+1)
    true=int((take&y).sum());fp=int((take&neg).sum())
    assert fp==min(int(neg.sum()),cap)
    ap=None
    if n and background and y[allowed].any()and neg.any():
        ap=quality(score[allowed],y[allowed])*int(y[allowed].sum())/n
    d=dict(positive=n,background=background,limit=cap,tp=true,fp=fp,ap=ap,
           recall=true/max(n,1),worst=int(per.max()),tp50=int((y&fixed).sum()),fp50=int((neg&fixed).sum()),
           covered=int(allowed.sum()),units=[])
    for t in np.unique(turn):
        b=turn==t
        d['units'].append(dict(tp=int((take&b&y).sum()),fp=int((take&neg&b).sum()),positive=int((b&y).sum()),negative=int((b&~y).sum())))
    return d

def materialize(doc,k,opts,folder):
    rec=doc['groups'][k]
    for name in rec['assets']:
        if name!='origin_label.png':asset(doc,k,opts.root,name,opts.fetch)
    location=opts.root/k/'assets'
    digest=[]
    for r in rec['rows']:
        ct,v=patch(location,r,rec['assets_hash'])
        ensure(hashlib.sha256(ct.tobytes()).hexdigest()==r['digest']and int(v.sum())==r['measured'],'Wrong CT geometry, support or depth')
        digest.append(r['digest'])
        if folder is not None:
            with (folder/(r['uid']+'.npz')).open('xb')as f:np.savez(f,ct=ct,valid=v)
    print(k,'verified',len(digest),'depth stacks,',sum(bool(r['measured'])for r in rec['rows']),'with support',flush=True)
def infer(rows,folder,weights,device,flip):
    import rc14
    import torch,orient14
    from ink14 import inference,engines,checkpoints,NAMES
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    keys=[r['uid']for r in rows]
    masks=lambda k:folder/(k+'.npz')
    with torch.inference_mode():
        nets=engines(checkpoints(weights,NAMES),device,True)
        result={}
        for method in (['four','orient','flip'] if flip else ['four','orient']):
            dest=folder/method;dest.mkdir()
            def load(k):
                with np.load(masks(k),allow_pickle=False)as z:
                    return z['ct'][::-1]if method=='flip'else z['ct'],z['valid']
            def mask(k):
                with np.load(masks(k),allow_pickle=False)as z:return z['valid']
            def write(k,s,v,used,av):
                q=dest/(k+'.npy')
                ensure(np.isfinite(s).all() and not s[:,~v].any(),'Unsupported prediction')
                with q.open('xb')as f:np.save(f,s)
                ensure(np.array_equal(s,np.load(q,allow_pickle=False)),'Write failed')
                return dict(sha=sha(q))
            start=time.perf_counter()
            if method=='four':
                for k in keys:
                    x,v=load(k);s,m=inference(x,v,nets,NAMES,'both')
                    write(k,s,v,m,m.any(0))
                info=dict(orders=[0,1],seconds=time.perf_counter()-start)
            else:info=orient14.chart(keys,load,mask,nets,write,start=start)
            result[method]=dict(orders=info['orders'],seconds=info['seconds'])
            (dest/'receipt.json').write_text(json.dumps(info,indent=1),encoding='utf8')
            print(method,result[method],flush=True)
    return result
def evaluate(doc,k,opts,path):
    # Reference labels are opened only after the last predicted map is on disk.
    p=asset(doc,k,opts.root,'origin_label.png',opts.fetch)
    rec=doc['groups'][k]
    with Image.open(p)as im:gt=np.asarray(im)
    ensure(list(gt.shape)==rec['shape'],'Wrong label dimensions')
    methods=['four','orient']+(['flip']if opts.flip else [])
    orders={m:read(path/m/'receipt.json').get('orders',[0,1])for m in methods}
    entries={m:[]for m in methods};bands=[];indices=[];labels=[];diff=0;rev=0
    for j,r in enumerate(rec['rows']):
        y,x=r['yx']
        true=gt[y:y+384,x:x+384]
        with np.load(path/(r['uid']+'.npz'),allow_pickle=False)as v:valid=v['valid']
        mask=(true<=1)&valid
        bands.append(np.full(mask.sum(),r['band'],'u1'));indices.append(np.full(mask.sum(),j,'u1'));labels.append(true[mask]==1)
        a={m:np.load(path/m/(r['uid']+'.npy'),allow_pickle=False)for m in methods}
        for m in methods:
            ensure(a[m].shape==(2,384,384)and not a[m][:,~valid].any()and np.isfinite(a[m]).all(),'Invalid prediction')
            entries[m].append(a[m][:,mask].max(0))
        q=orders['orient']
        diff+=int(np.count_nonzero(a['four'][q]!=a['orient'][q]))
        if 'flip'in methods:rev+=int(np.count_nonzero(a['flip'][::-1]!=a['orient']))
    y,t,b=map(np.concatenate,(labels,indices,bands))
    result=dict(choice=orders,differing_scores=diff,reversed_differences=rev if opts.flip else None,
        comparison={m:stats(y,np.concatenate(v),t,b)for m,v in entries.items()})
    for m,q in result['comparison'].items():print(m,'tp',q['tp'],'fp',q['fp'],'AP',round(q['ap'],5),'worst',q['worst'])
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',choices=['P2','F2'])
    p.add_argument('--root',required=True,type=Path,help='Local data cache')
    p.add_argument('--fetch',action='store_true',help='Fetch missing fixed public sources; never downloads Reader weights')
    p.add_argument('--out',type=Path,help='Create a fresh folder for inputs, scores and report')
    p.add_argument('--weights',type=Path,help='Directory or JSON paths for the four pinned weights')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--flip',action='store_true',help='Also reverse every test stack and check numeric stability')
    p.add_argument('--grade',type=Path,help='Re-score saved runs in this existing folder')
    a=p.parse_args()
    doc=read(D/'order_inputs.json');k=a.case
    r=doc['groups'][k]
    r['assets_hash']={n:v[1]for n,v in r['assets'].items()}
    if a.grade:
        ensure(not a.weights and not a.out,'Choose grading or fresh inference')
        for row in r['rows']:
            with np.load(a.grade/(row['uid']+'.npz'),allow_pickle=False)as f:
                ensure(hashlib.sha256(f['ct'].tobytes()).hexdigest()==row['digest']and np.array_equal(f['valid'],f['ct'][2:19].any(0)),'Changed source')
        print(json.dumps(evaluate(doc,k,a,a.grade)['choice']))
        return
    if a.weights and not a.out:p.error('--out required with --weights')
    if a.out:a.out.mkdir(parents=True,exist_ok=False)
    materialize(doc,k,a,a.out)
    if a.weights:
        timings=infer(r['rows'],a.out,a.weights,a.device,a.flip)
        result=evaluate(doc,k,a,a.out)
        result['times']=timings
        (a.out/'scores.json').write_text(json.dumps(result,indent=1,allow_nan=False),encoding='utf8')
    else:asset(doc,k,a.root,'origin_label.png',a.fetch)
if __name__=='__main__':main()
