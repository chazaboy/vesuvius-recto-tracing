"""Walk the 20 development charts. No A/B score or test volume is loaded here."""
from pathlib import Path
from collections import defaultdict
import sys,time
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import recto_data as room
import recto_fit as ft
from recto_data import np,read,save,sha,check,fixed14,pair_grade as pa
from recto_fit import net,torch
RULES=('interval','peak','mean')

def summary(b,n,h,label):
    y=pa.classify(label,np.full_like(label,np.nan),h)
    output={}
    distance=np.abs(h-label)
    for band,d in (('full',0),('outer',12)):
        # Same exclusions as pair_grade.score. The one-chart diagnostic
        # here cannot reject a B hit independently of its error from A.
        bank=(abs(np.arange(65)-32)[:,None]>d)&np.isfinite(label)
        ok=bank&(distance<=4)
        tail=bank&(~np.isfinite(h)|(distance>8))
        f=pa.strip(b,n,h,bank,y,d)
        output[band]=dict(num=int(bank.sum()),hit=int(ok.sum()),tail=int(tail.sum()),
             hit2=int((bank&(distance<=2)).sum()),missing=int((bank&~np.isfinite(h)).sum()),
             count=1,strictA=f['strict95'],intact=f['intact'],cells=f['cells'])
    return output

def objective(s):
    vals=[]
    for v in s.values():
        vals.append((v['hit']-1.5*v['tail'])/max(v['num'],1)+.08*v['intact']/max(v['cells'],1))
    return float(np.mean(vals))

def summarize(items):
    keys=sorted(set(q['roll']for q in items))
    by={k:pa.add([q['stats']for q in items if q['roll']==k]) for k in keys}
    values={k:objective(v)for k,v in by.items()}
    scores=list(values.values())
    return dict(stats=pa.add(list(by.values())),by=by,value=values,rank=float(.75*np.mean(scores)+.25*min(scores)))

def charts(a,local,aux):
    for r in room.manifest():
        if r['group']!='development':continue
        ct,_,_=room.load(a.root,r,False,local)
        z=room.consume(a.out,r)
        field=torch.from_numpy(ft.field_record(a,r))[None].to('cuda')if aux else None
        lines=[]
        for j,rail in enumerate(z['rail']):
            b,n=fixed14.plane(ct,rail)
            width=b.shape[1]
            check(int(z['width'][j])==width and np.allclose(z['normal'][j],n,rtol=0.,atol=1.e-6)
                  and np.allclose(z['guide'][j,:width],b[32],rtol=0.,atol=1.e-5),'Changed training geometry')
            lines.append((int(z['index'][j]),rail,b,n,z['height'][j,:,:width].astype('f8')))
        yield r,ct,field,lines

def pack(byname):
    return {name:summarize(data)for name,data in byname.items()}
def show(result):
    for arm,q in sorted(result.items(),key=lambda t:-t[1]['rank']):
        f=q['stats']['full'];o=q['stats']['outer']
        print(arm,round(q['rank'],5),*[round(v,4)for v in q['value'].values()],
                f['hit'],f['tail'],f['strictA'],o['hit'],o['tail'],o['strictA'],flush=True)

@torch.inference_mode()
def study(a,local=None):
    ft.initialize()
    folder=a.out/(a.kind+('-probe'if a.probe else''))
    extra=a.kind=='joint'
    paths={t:folder/f'recto-{t}.npz'for t in ((16,)if a.probe else ft.STEPS)}
    nets={t:net.load(p,'cuda')for t,p in paths.items()}
    steps=ft.STEPS if not a.probe else (16,)
    device='cuda'
    methods=net.MODES if extra else ('ct',)
    items=defaultdict(list);times=defaultdict(float)
    cfg=read(folder/'config.json')
    check(cfg['tensors']==sha(Path(net.__file__)) and cfg['label']==sha(a.out/'frames/sealed.json')and
          cfg['fit']==sha(Path(ft.__file__)),'Source or sample hash changed')
    if not extra and not a.probe:
        import guidenet
        main=D.parent/'core14'
        baseline=[guidenet.load(main/name,'cuda')for name in ['plain31/guide-16000.npz','wide-5200.npz']]
    nlines=0
    for r,ct,field,lines in charts(a,local,extra):
        vol=torch.from_numpy(ct)[None].to(device)
        site=defaultdict(list)
        for j,rail,b,n,label in lines:
            plane,axis,marks=net.assemble(b,n,rail,device)
            if not extra:
                site['plane'].append(summary(b,n,np.zeros_like(label),label))
                if not a.probe:
                    h=fixed14.propose(ct,b,n,rail,*baseline)[0]
                    site['primary'].append(summary(b,n,h,label))
            for t in steps:
                for m in methods:
                    prefix=f'{a.kind}-{t}-{m}'
                    torch.cuda.synchronize()
                    tic=time.perf_counter()
                    p=net.posterior(vol,plane,axis,marks,nets[t],m,field,views=4)
                    torch.cuda.synchronize()
                    times[prefix]+=time.perf_counter()-tic
                    for rule in RULES:
                        depth,_=net.decode(p,rule)
                        h=depth[0].cpu().numpy()
                        h[32,marks[0].bool().cpu().numpy()]=0
                        site[prefix+'-'+rule].append(summary(b,n,h,label))
            nlines+=1
        for name,seq in site.items():
            items[name].append(dict(key=r['key'],roll=r['roll'],stats=pa.add(seq)))
        print(r['key'],nlines,round(sum(times.values()),3),flush=True)
        if a.probe:break
    result=pack(items)
    save(folder/'development.json',dict(n=nlines,program=sha(Path(__file__)),fit=sha(folder/'config.json'),
         weights={str(k):sha(p)for k,p in paths.items()},ranking=result,charts=dict(items)))
    print('GPU posterior seconds, no CT/fields',dict(times),flush=True)
    show(result)

def evaluate(folder):
    combined={}
    for k in ['ct','joint']:
        data=read(folder/k/'development.json')
        check(data['program']==sha(Path(__file__)),'Analysis changed')
        check(len(next(iter(data['charts'].values())))==20,'Expected one record per development site')
        for name,results in data['charts'].items():
            check(summarize(results)==data['ranking'][name],'Summary changed')
            combined[name]=data['ranking'][name]
    show(combined)
    def sortkey(s):
        kind,t,m,rule=s.split('-')
        return (-round(combined[s]['rank'],4),int(t),RULES.index(rule),kind!='ct',net.MODES.index(m))
    ranking=sorted((s for s in combined if s.count('-')==3),key=sortkey)
    plain=next(s for s in ranking if s.startswith('ct-'))
    portable=next(s for s in ranking if '-ct-'in s)
    assisted=next(s for s in ranking if '-ct-'not in s)
    a=combined[assisted];b=combined[portable]
    eligible=(a['rank']-b['rank']>=.01 and sum(a['value'][k]>=b['value'][k]for k in a['value'])>=2)
    print(dict(plain=plain,portable=portable,assisted=assisted,eligible=eligible),flush=True)
    return combined,plain,portable,assisted,eligible

@torch.inference_mode()
def check_inputs(a,local=None):
    ft.initialize()
    r,ct,field,lines=next(charts(a,local,a.kind=='joint'))
    _,rail,b,n,label=lines[0]
    plane,axis,marks=net.assemble(b,n,rail,'cuda')
    v=torch.from_numpy(ct)[None].to('cuda')
    mode='direction'if field is not None else'ct'
    x,ok=net.features(v,plane,axis,marks,mode,field)
    check(tuple(x.shape)==(1,16,65,b.shape[1],73)and tuple(ok.shape)==(1,65,b.shape[1],65),'Dimensions')
    check(torch.isfinite(x).all().item(),'Input contamination')
    check(np.all(ok[0].cpu().numpy().any(-1)[np.isfinite(label)]),'Out of bounds labels')
    if field is not None:
        density,_=net.features(v,plane,axis,marks,'density',field)
        check(torch.equal(x[:,:11],density[:,:11])and not torch.any(density[:,11:]).item(),'Presence ablation')
    flipx,mask=net.features(v,plane.flip(1),-axis,marks,mode,field)
    flipx=flipx.flip((2,4))
    flipx[:,[1,13,15]]*=-1
    err=(x-flipx).abs().amax((0,2,3,4)).cpu().numpy()
    print(r['key'],x.shape,'max difference after paired flip',err,flush=True)
    check(torch.equal(mask.flip((1,3)),ok)and err.max()<.001,'Reflection changed the features')
    return err
