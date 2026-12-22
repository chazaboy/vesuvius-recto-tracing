"""Join locked positive-control predictions to their source labels. Never credit a new reading."""
from pathlib import Path
import sys,collections,argparse,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from PIL import Image
import sign_geometry as geo,sign_trial as trial,sign_access as src
from sign_trial import np,local,ensure,commit,sha,read
from scipy import ndimage as nd
from pair_grade import add
CLASS=['ink','blank','taught_ink','taught_blank','uncertain']
def load_labels(root,d,labels):
    import duckdb
    attributes={}
    with duckdb.connect(':memory:',config={'threads':1,'autoinstall_known_extensions':'false',
         'allow_unsigned_extensions':'false'})as con:
        con.execute('SET enable_progress_bar=false')
        con.execute('SET preserve_insertion_order=true')
        for i,row in d['canvases'].items():
            f=root/'store'/row['letters']
            ensure(sha(f)==row['letters_sha'],'Source changed')
            attributes[i]=con.execute('select certainty, box_origin, prize_3d from read_parquet(?)',[str(f)]).fetchall()
    ensure(src.fingerprint(attributes)==labels['fields_sha'],'Row order changed')
    return attributes
def raster(root,files):
    masks={}
    for name,record in files.items():
        path=root/'store'/record['path']
        ensure(path.resolve().is_relative_to(root.resolve())and sha(path)==record['sha'],'Unpinned ink raster')
        with Image.open(path)as im:
            ensure(im.mode==record['mode']and [im.height,im.width]==record['shape'],'Different dimensions')
            value=np.asarray(im.convert('L'))>0
            masks[name]=value
    ink=masks['ink.png'];vouch=masks['vouched.png']
    assumed=masks.get('assumed.png',np.zeros_like(ink))
    ti=masks.get('taught_ink_points.png',np.zeros_like(ink))
    tn=masks.get('taught_blank_points.png',np.zeros_like(ink))
    raw=dict(ink=int(ink.sum()),vouched=int(vouch.sum()),out=int((ink&~vouch).sum()),
           ink_and_assumed=int((ink&assumed).sum()),taught_both=int((ti&tn).sum()),
           taught_ink_available='taught_ink_points.png'in masks,taught_blank_available='taught_blank_points.png'in masks)
    return dict(ink=ink&vouch,blank=vouch&~ink&~assumed,taught_ink=ti&~tn,taught_blank=tn&~ti,uncertain=assumed),raw
def subset(r,masks):
    y,x=r['yx']
    y0,x0,y1,x1=r['box']
    roi=np.s_[y0:y1,x0:x1]
    yy,xx=np.mgrid[-192:192,-192:192]
    yy+=y;xx+=x
    ok=(yy>=y0)&(yy<y1)&(xx>=x0)&(xx<x1)
    data={}
    for key,mask in masks.items():
        a=np.zeros_like(ok)
        a[ok]=mask[yy[ok],xx[ok]]
        data[key]=(int(mask[roi].sum()),a)
    return ok,data
def summarize(valid,out,measures):
    results={}
    for k,(n,a)in out.items():
        record=results[k]=dict(all=n,has_label=int(n>0),window=int(a.sum()),on_grid=int((a&valid).sum()))
        for tag,m in measures.items():
            z=a&m
            npos=int(z.sum())
            record[tag]=npos
            record[tag+'_cases']=int(npos>0)
            if tag in ('raw','strict','attempt','kept','rescue'):
                record[tag+'_16']=int(npos>=16 and local.big(z)>=16)
    return results
def arrays(folder,uid,seal):
    receipt,stamp=trial.recover(folder,uid)
    ensure(seal[uid]==stamp,'Result changed')
    data={}
    if 'prediction'in receipt:
        with np.load(folder/'predictions.npz',allow_pickle=False)as pack:data=dict(pack)
    return receipt,data
def evaluate(root,r,targets,inside_box,afiles,pfiles):
    uid=r['uid']
    shape=(384,384)
    valid=np.zeros(shape,bool);inside=valid.copy()
    strict=np.zeros((2,*shape),bool);raw=valid.copy()
    sites=[];pdat={};adat={}
    status='excluded';active='excluded'
    if uid in pfiles:
        ctl,pdat=arrays(root/'pilot'/uid,uid,pfiles)
        test,adat=arrays(root/'active'/uid,uid,afiles)
        status=ctl['status'];active=test['status']
        if pdat:
            valid=pdat['valid'];inside=pdat['inside']
            ensure(np.array_equal(pdat['within'],inside_box)and not (inside&~(valid&inside_box)).any(),'Other box')
            fields=pdat['fields']
            raw=(fields[0].max(0)>=128)&inside
            sites,strict,_=local.targets(fields,inside,2/3)
            ensure(sites==ctl['points']and not (strict&~raw).any(),'Priorities changed')
    primary=inside&strict.any(0)
    masks=dict(inside=inside,raw=raw,strict=primary)
    counts=summarize(valid,targets,masks)
    core=np.zeros(shape,bool);low=core.copy()
    for t in sites:
        y,x=t['y'],t['x']
        sl=np.s_[y-8:y+9,x-8:x+9]
        ensure(not core[sl].any(),'Repeated sign targets')
        core[sl]=True
        if t['group']=='low':low[sl]=True
    core&=inside;low&=inside
    positions=np.flatnonzero(core)
    if len(positions):ensure(np.array_equal(positions,adat['at']),'Changed local support')
    arms={}
    for k in trial.READS:
        keep=np.zeros(shape,bool);both=keep.copy();far=keep.copy();two=keep.copy();opposite=keep.copy()
        if len(positions):
            votes=[];eligible=[];coverage=[];different=[]
            for j in (0,1):
                prefix=k+str(j)+'_'
                good=adat[prefix+'good']
                changed=adat[prefix+'changed'];dist=adat[prefix+'dist']
                support=adat[prefix+'covered'];moved=adat[prefix+'far']
                ensure((~good|(support&changed&(abs(dist)<=4.0001))).all(),'Unverified change')
                v=local.direction(adat[prefix+'fields'][...,None])[:,:,0]&good
                votes.append(v);eligible.append(good)
                coverage.append(support);different.append(moved)
            prior=strict.reshape(2,-1)[:,positions]
            keep.ravel()[positions]=(votes[0]&votes[1]&prior).any(0)
            opposite.ravel()[positions]=((votes[0][::-1]|votes[1][::-1])&prior).any(0)
            two.ravel()[positions]=(votes[0]&votes[1]).any(0)
            both.ravel()[positions]=eligible[0]&eligible[1]
            far.ravel()[positions]=different[0]|different[1]
        ensure(not ((keep&~both)|(both&far)|(keep&opposite)).any(),'Incompatible acceptance')
        m=dict(targeted=core,attempt=core&primary,covered=both,over8=far,registered=both&primary,
               kept=keep,opposite=opposite,lost_geometry=primary&core&~both,
               lost_reader=primary&both&~keep,rescue=two&~primary,low_rescue=low&two&~primary,
               low_kept=low&keep)
        ensure(np.array_equal(m['attempt'],keep|m['lost_geometry']|m['lost_reader']),'Unassigned loss')
        cnt=summarize(valid,targets,m)
        arms[k]=dict(counts=cnt,**{tag:int(q.sum())for tag,q in m.items()})
    return dict(reading=status,active=active,sites=len(sites),strict_sites=sum(t['group']=='strict'for t in sites),
       controls=sum(t['group']=='low'for t in sites),base=counts,arms=arms)
def grouped(records):
    out=dict(sites=len(records))
    if not records:return out
    out['reference']=add([r['base']for r in records])
    out['methods']=add([r['arms']for r in records])
    out['seeds']=sum(r['sites']for r in records)
    out['controls']=sum(r['controls']for r in records)
    out['status']=dict(collections.Counter(r['reading']for r in records))
    out['active']=dict(collections.Counter(r['active']for r in records))
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    root=p.parse_args().root
    d,sites=src.plan(root)
    checks={t:geo.phase(root,t)for t in ('pilot','trace','active')}
    ensure(all(set(rows)==set(d['selected'])for rows in checks.values()),'Partial predictions')
    source=D/'sign_labels.json'
    refs=read(source)
    ensure(refs['sources']==sha(D/'sign_sources.json')and d['sha']==refs['revision'],'Wrong catalogue')
    attributes=load_labels(root,d,refs)
    rows=[];m=None;i=None;classification={}
    for r in sites:
        t=str(r['canvas'])
        if i!=t:
            i=t
            m,classification[i]=raster(root,refs['blobs'][i])
        box,y=subset(r,m)
        counts=evaluate(root,r,y,box,checks['active'],checks['pilot'])
        certainty,origin,allowed=attributes[t][r['index']]
        rows.append(dict(trial.index(r),representative=r['representative'],certainty=certainty,
            origin=origin,eligible_3d=bool(allowed),**counts))
    report=geo.groups(rows,grouped)
    pooled=[r for r in rows if r['representative']==r['uid']]
    for k in ('certainty','origin'):
        report[k]={val:grouped([r for r in pooled if r[k]==val])for val in sorted({v[k]for v in pooled})}
    dst=root/'ink_scores'
    commit(dst/'records.json',rows)
    commit(dst/'totals.json',dict(report,seals={k:sha(root/k/'sealed.json')for k in checks},
          labels=sha(source),rows=sha(dst/'records.json'),source=sha(Path(__file__)),raster=classification))
    for k,r in {**report['roll'],**report['groups']}.items():
        if not r['sites']:continue
        b=r['reference']['ink']
        print(k,r['sites'],*[b[n]for n in ('has_label','all','inside','raw','strict','strict_cases','strict_16')],flush=True)
        for m in trial.READS:
            s=r['methods'][m]['counts']
            print(' ',m,*[s['ink'][n]for n in ('attempt','registered','kept','kept_cases','kept_16','rescue')],s['blank']['kept'])
if __name__=='__main__':main()
