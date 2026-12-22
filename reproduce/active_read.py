"""Common 60-second first-look trials. Starts with source geometry and compressed raw CT.
Read grade only after all trial records are sealed. All charts and negative controls are retained.
"""
import sys,time,argparse
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import paired_surfaces as pair
from paired_surfaces import np,torch,w,sha,read,lock,require
import survey_support as support,survey_local as local,atlas_access as source
ARMS=['rc11','rc12','rc13','rc14','D6_v2','D3o','v5']
clock=time.perf_counter
def cfg(a):
    src=[Path(__file__),*[D/(s+'.py')for s in ['atlas_access','wide_replay','paired_surfaces','survey_support','survey_local',
          'read_hook','sixreader','fiveviews','seam_choice','ct_contrast']],D/'atlas_sites.json']
    base=pair.BASE
    src+=[base/'core14'/f for f in ['sheet.py','rectify.py','guidenet.py','tracking.py','native-guide/guide-16000.npz','faster.py']]
    src+=[base/'legacy13'/f for f in ['reader/frozen_reader.py','reader/trial_reader.py','mask_normalize.py','read_hook13.py',
          'demand13.py','upstream/fast12.py','inkrefresh/regions.py','inkrefresh/core.py']]
    return dict(arms=ARMS,objects=pair.KEYS,budget=60,reader=sha(a.reader),device=a.device,torch=str(torch.__version__),
       programs={p.name:sha(p)for p in src},v5=w.META['upstream_sha'],relay=w.SOURCES)
def validated(p,rows):
    table=read(p/'timing.json')
    require(len(table)==len(rows)and np.min(np.diff([0.]+[rec['t']for rec in table]))>0,'Clock error')
    result=[]
    for r,q in zip(rows,table):
        i=q['id']
        doc=p/(str(i)+'.json')
        require(i==r['id']and sha(doc)==q['hash'],'Changed record')
        v=read(doc)
        require(v['key']==r['key']and v['id']==i and v['roll']==r['roll']and v['arm']==p.name,'Chart mismatch')
        require(sha(doc.with_suffix('.npz'))==v['sha'],'Predictions changed')
        result.append(dict(v,t=q['t']))
    return result
def sync(a):
    if a.device=='cuda':torch.cuda.synchronize()
@torch.inference_mode()
def run(a,charts):
    require(a.cubes and a.reader and a.relay and a.scroll_trace,'Provide --cubes --reader --relay --scroll-trace')
    identity=cfg(a)
    if a.phase=='run':lock(a.out/'config.json',identity)
    tick=clock()
    w.setup(a)
    models,reader,controls=support.setup(a)
    x=np.random.default_rng(441).integers(1,230,(25,384,384),dtype='u1')
    for arm in ARMS:local.predict(arm,reader,x,np.ones((384,384),bool),2/3)
    sync(a)
    print('Warmup',round(clock()-tick,2),controls,flush=True)
    if a.phase=='test':
        # Exercise inference away from all 54 scheduled ATLAS sites.
        ct=w.reader(a,w.META['groups']['original31'][0],'volume')
        marks=w.inputs(a,w.META['groups']['original31'][0])[0][1]
        for arm in ARMS:
            data=local.trace(arm,ct,marks,models)
            print('trial',arm,data.shape,int(np.isfinite(data).all(-1).sum()),flush=True)
        return
    receipts={}
    for index,k in enumerate(pair.KEYS):
        rows=charts[k]
        for arm in np.roll(ARMS,2*index+3).tolist():
            if (a.out/'pause').exists():return
            loc=a.out/k/arm
            if not loc.exists():
                tmp=loc.with_name('.'+arm+'-'+str(time.time_ns()))
                tmp.mkdir(parents=True)
                sync(a)
                start=clock()
                times=[]
                for r in rows:
                    doc,h=local.verify(r,arm,models,reader,tmp/(str(r['id'])+'.npz'),a.root,2/3)
                    sync(a)
                    times.append(dict(id=r['id'],hash=h,t=clock()-start))
                lock(tmp/'timing.json',times)
                tmp.rename(loc)
                print(k,arm,len(rows),round(times[-1]['t'],2),flush=True)
            validated(loc,rows)
            receipts[k+'/'+arm]=sha(loc/'timing.json')
    require(identity==cfg(a),'Changed code')
    lock(a.out/'sealed.json',dict(trials=receipts,config=sha(a.out/'config.json'),controls=controls))
SUM=('valid','inside','high','strict','focus','tried','both','far','both_supported','same','opposite','recovered','calls')
def stats(rows):
    points=[t for v in rows for t in v['points']]
    return dict(sites=len(rows),starts=len(points),strict_starts=sum(p['group']=='strict'for p in points),
           negative=sum(p['group']=='low'for p in points),negative_same=sum(p['same']for p in points if p['group']=='low'),
           nonempty=sum(p['same']>0 for p in points),sites_with_support=sum(q['same']>0 for q in rows),
           peak=max([q['big']for q in rows],default=0),**{key:sum(v[key]for v in rows)for key in SUM})
def grade(a,charts):
    seal=read(a.out/'sealed.json')
    require(seal['config']==sha(a.out/'config.json')and cfg(a)==read(a.out/'config.json'),'Configuration mismatch')
    results={};raw={};seen={};matched={}
    for k in pair.KEYS:
        group={}
        for arm in ARMS:
            folder=a.out/k/arm
            require(sha(folder/'timing.json')==seal['trials'][k+'/'+arm],'Clock receipt')
            rows=group[arm]=validated(folder,charts[k])
            for v in rows:
                require(seen.setdefault(v['id'],v['raw'])==v['raw'],'Different rendered CT')
                require(v['same']<=v['tried']and v['same']<=v['both']<=v['focus'],'Coverage')
        raw[k]=group
        def records(arm):
            return {(r['id'],q['y'],q['x']):q for r in group[arm]for q in r['points']}
        fixed=records('rc14')
        require(set(fixed)==set(records('v5')),'v5 control must have identical centers')
        for arm in ARMS:
            repeat=records(arm)
            common=set(fixed)&set(repeat)
            matched.setdefault(arm,{})[k]=dict(shared=len(common),stable=[sum(t[i]['same']for i in common)for t in (repeat,fixed)],
                         both=[sum(t[i]['both']for i in common)for t in (repeat,fixed)],
                         far=[sum(t[i]['far']for i in common)for t in (repeat,fixed)])
    for part,keys in {**{k:[k]for k in pair.KEYS},'targets':pair.KEYS[:7],'comparison':pair.KEYS[7:],
            'native864':[k for k in pair.KEYS[:7]if charts[k][0]['pitch']==8.64],
            'native936':[k for k in pair.KEYS[:7]if charts[k][0]['pitch']!=8.64]}.items():
        out=results[part]={}
        for arm in ARMS:
            rows=[r for k in keys for r in raw[k][arm]]
            out[arm]=dict(seconds=sum(raw[k][arm][-1]['t']for k in keys),
                    ontime=stats([v for v in rows if v['t']<=60.]),full=stats(rows))
        if part in ('targets','comparison'):
            print(part,[(m,f['ontime']['sites'],f['ontime']['same'],f['full']['same'],f['full']['peak'])for m,f in out.items()],flush=True)
    lock(a.out/'summary.json',dict(seal=sha(a.out/'sealed.json'),results=results,paired=matched))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('test','run','grade'))
    for k in ('root','out','scroll-trace','cubes','relay','reader'):p.add_argument('--'+k,type=Path,required=k in ('root','out','reader'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    a.secondary=None;a.fetch=False
    require(__debug__,'Use Python without -O')
    charts=source.catalog()['sites']
    if a.phase=='grade':grade(a,charts)
    else:run(a,charts)
if __name__=='__main__':main()
