"""Real CT and measured guides for the published-location controls. No ink labels in prediction."""
from pathlib import Path
import sys,argparse,time,hashlib,itertools
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import sign_access as access
from sign_access import g,np,sha,read,ensure,commit,fingerprint
import joint_clock as joint,io14
from joint_clock import base,w,experiment,local,lookup,recto,sync,torch
METHODS=['Zero','Plane','Native','Wide','Relay','First','RC14']
READS=['Native','Near','Wide','Relay','RC14']
def fit_plane(b,n,rail):
    """Predict where a plane estimated only from the four clicks intersects each shared ray."""
    center=rail.mean(0)
    _,scale,v=np.linalg.svd(rail-center,full_matrices=False)
    d=v[-1]@n
    if scale[1]<1.e-5 or abs(d)<.5:return np.zeros(b.shape[:2]),False
    h=((center-b)@v[-1])/d
    return np.clip(h,-64.,64.),True
def serialize(group):
    return [[[None if u is None else u.tolist()for u in pair]for pair in both]for both in group]
def pilot(scene,net):
    y,st,pts,paths,calls,stamps=lookup.pilot(scene,net)
    return dict(points=pts,calls=calls,paths=serialize(paths),stamps=stamps),y
def store(folder,packet,fields):
    tmp=io14.outdir(folder)
    if fields:
        file=tmp/'predictions.npz'
        with file.open('xb')as f:np.savez(f,**fields)
        with np.load(file,allow_pickle=False)as z:
            ensure(set(z.files)==set(fields),'Prediction keys')
            for name,x in fields.items():ensure(np.array_equal(z[name],x,equal_nan=True),'Array readback')
        packet['prediction']=sha(file)
    commit(tmp/'reading.json',packet)
    io14.commit(tmp,folder)
def recover(folder,uid):
    file=folder/'reading.json'
    m=read(file)
    ensure(m['uid']==uid,'Site mismatch')
    if 'prediction'in m:ensure(m['prediction']==sha(folder/'predictions.npz'),'Bad predictions')
    return m,sha(file)
def index(r):return dict(uid=r['uid'],roll=r['roll'],canvas=r['canvas'])
def screen(r,s,vol,reader):
    scene=access.render(vol,s,r)
    row=index(r)
    if scene is None:return dict(row,status='unavailable'),{}
    if not scene['inside'].any():return dict(row,status='no interior'),{}
    stats,fields=pilot(scene,reader)
    packet=dict(row,status='measured',valid=int(scene['v'].sum()),inside=int(scene['inside'].sum()),
          within=int(scene['within'].sum()),**stats)
    return packet,dict(fields=fields,inside=scene['inside'],valid=scene['v'],within=scene['within'])
def traces(r,vol,sys):
    row=index(r)
    if not r['core']or r['origin']is None:return dict(row,status='unregistered'),{}
    org=np.array(r['origin'])
    ct=vol.cube(r['roll'],org)
    if ct is None:return dict(row,status='unavailable'),{}
    out={};records=[]
    for j,points in enumerate(r['lines']):
        if not points:
            records.append(dict(j=j,status='missing guide'));continue
        x=np.array(points)-org
        try:b,n=recto.fixed14.plane(ct,x)
        except ValueError as ex:
            records.append(dict(j=j,status=str(ex)));continue
        b0,n0=w.sg.seed_grid(ct,x,64,2)
        ensure(np.array_equal(b,b0)and np.array_equal(n,n0),'Off frame')
        plane,ok=fit_plane(b,n,x)
        out['b%d'%j]=b;out['n%d'%j]=n
        record=dict(j=j,status='traced',plane=bool(ok),width=b.shape[1],marks=points)
        for k in METHODS:
            if k=='Zero':h=np.zeros_like(plane)
            elif k=='Plane':h=plane
            else:h=experiment.solve(sys,k,ct,x)
            starts=b[20:-20]if k=='Native'else b
            ensure(h.shape==starts.shape[:2],'Returned a different width')
            out[k+str(j)]=h
        records.append(record)
    return dict(row,status='processed',lines=records,input=io14.digest(ct)),out
def build(vol,sys,k,m,rail,offset):
    if rail is None:return None,dict(status='missing guide')
    rail=np.asarray(rail)
    org=lookup.center(rail)
    ct=vol.cube(k,org)
    if ct is None:return None,dict(status='missing CT')
    x=rail-org
    try:b,n=recto.fixed14.plane(ct,x)
    except ValueError as e:return None,dict(status='bad marks',reason=str(e))
    h=experiment.solve(sys,joint.geometry(m),ct,x)
    b,h=joint.extent(m,b,h)
    grid=b+h[...,None]*n
    grid[~((grid>=0.)&(grid<=255.)).all(2)]=np.nan
    return grid+org-offset,dict(status='computed',origin=org.tolist(),nodes=int(np.isfinite(grid).all(-1).sum()),
           marks=rail.tolist(),depth=io14.digest(h),input=io14.digest(ct))
def change(vol,sys,scene,k,m,axis,points,paths):
    # Same 33 by 33 intersections and 17 by 17 acceptance as joint_clock.
    masks={name:np.zeros_like(scene['v'])for name in ('covered','far','good','changed','core')}
    payload=scene['pixels'].copy()
    dist=np.full(scene['v'].shape,np.nan,'f4')
    logs=[]
    y,x=np.mgrid[-16:17,-16:17]
    for pt,lines in zip(points,paths,strict=True):
        at=(pt['y']+y,pt['x']+x)
        masks['core'][at]=(abs(y)<=8)&(abs(x)<=8)
        grid,log=build(vol,sys,k,m,lines[axis],scene['offset'])
        logs.append(log)
        if grid is None:continue
        q,n=scene['p'][at],scene['n'][at]
        d,nr=local.cross(grid,q.reshape(-1,3),n.reshape(-1,3))
        d=d.reshape(y.shape);nr=nr.reshape(n.shape)
        mapped=np.isfinite(d)&scene['v'][at]
        good=mapped&(abs(d)<=4.)&((nr*n).sum(-1)>=.7)
        src=q[good]+d[good,None]*n[good]
        nn=nr[good]
        if not local.has_corners(src[:,None]+np.arange(-12,13)[None,:,None]*nn[:,None],scene['measured']):
            log['status']='missing render';continue
        masks['covered'][at]=mapped
        masks['far'][at]=mapped&(abs(d)>8.)
        dist[at]=d
        if not good.any():
            log['status']='unregistered';continue
        dst=(at[0][good],at[1][good])
        render=np.maximum(local.layers(scene['ct'],src,nn),1)
        masks['changed'][dst]=(render[4:21]!=payload[(slice(4,21),*dst)]).any(0)
        payload[(slice(None),*dst)]=render
        masks['good'][dst]=True
        log.update(mid=bool(good[16,16]),count=int(good.sum()))
    masks['core']&=scene['inside']
    masks['good']&=masks['changed']&masks['core']
    return payload,dict(masks,dist=dist),logs
def expand(vol,r,scene,paths):
    # Reuse licensed CT in the departure cubes for sampling corrected positions.
    # Add only adjacent chunks within one block of the previous local envelope.
    names=set(r['render'])
    old=np.stack([access.coords(t)for t in names])
    lo,hi=old.min(0)-1,old.max(0)+1
    for pairs in paths:
        for pair in pairs:
            for line in pair:
                if line is None:continue
                for key in g.core(lookup.center(np.array(line))):
                    if not vol.has(r['roll'],[key]):continue
                    p=access.coords(key)
                    if ((p>=lo)&(p<=hi)).all():names.add(key)
    if len(names)>len(old):
        lower=np.stack([access.coords(t)for t in names]).min(0)
        upper=np.stack([access.coords(t)for t in names]).max(0)
        if np.prod(upper-lower+1)>512:return
        ct,off,measured=vol.volume(r['roll'],sorted(names))
        scene['p']=scene['p']+(scene['offset']-off)
        scene.update(ct=ct,offset=off,measured=measured)
def recheck(r,s,vol,sys,reader,root,pin,arms):
    uid=r['uid'];fld=root/'pilot'/uid
    row=index(r)
    main,key=recover(fld,uid)
    ensure(key==pin,'Unsealed pilot')
    if main['status']!='measured'or not main['points']:return dict(row,status='no targets'),{}
    scene=access.render(vol,s,r)
    ensure(main['stamps']['ct']==hashlib.sha256(scene['pixels'].tobytes()).hexdigest(),'Changed pilot')
    expand(vol,r,scene,main['paths'])
    payload={};record={}
    for m in arms:
        paths=main['paths'][int(m in joint.SHORT)]
        record[m]=[]
        for axis in (0,1):
            data,masks,events=change(vol,sys,scene,r['roll'],m,axis,main['points'],paths)
            at=np.flatnonzero(masks['core']).astype('i4')
            ensure(np.array_equal(payload.setdefault('at',at),at),'Different area')
            if masks['good'].any():fields,calls=local.predict('rc14',reader,data,scene['v'],2/3)
            else:fields=np.zeros((5,2,384,384),'u1');calls=0
            tag=m+str(axis)+'_'
            for key,val in masks.items():payload[tag+key]=val.ravel()[at]
            payload[tag+'fields']=fields.reshape(5,2,-1)[:,:,at]
            record[m].append(dict(events=events,calls=calls))
    return dict(row,status='checked',arms=record),payload
def initialize(a):
    if a.phase=='pilot':return None,lookup.reader(a)
    w.setup(a)
    common,err=w.install(a)
    sys=dict(common=common,RC14=recto.load(a.device))
    return sys,lookup.reader(a)if a.phase=='active'else None
@torch.inference_mode()
def driver(a):
    if a.phase=='compose':
        access.compose(a.root)
        return
    d,sites=access.plan(a.root)
    a.out=a.root/(a.phase+('-probe'if a.probe else''))
    pin=sha(D/'sign_sources.json')
    seed=dict(pin=pin,phase=a.phase,device=a.device,probe=a.probe,settings=METHODS if a.phase=='trace'else READS,
                 source={p.name:sha(p)for p in [Path(__file__),Path(g.__file__),Path(access.__file__),
                 Path(local.__file__),Path(lookup.__file__),Path(joint.__file__),Path(experiment.__file__),
                 Path(recto.__file__),recto.MODEL,Path(recto.net.__file__)]})
    more={}
    pilots=None
    if a.phase=='active':
        ext=read(D/'sign_extra.json')
        ensure(ext['source']==pin,'Changed anchors')
        more=ext['block_sha']
        pilots=read(a.root/'pilot'/'sealed.json')
        ensure(pilots['pin']==pin and set(pilots['rows'])==set(d['selected']),'Incomplete pilot')
        for uid,h in pilots['rows'].items():
            main,key=recover(a.root/'pilot'/uid,uid)
            ensure(h==key and main.get('stamps')==ext['anchors'][uid],'Changed anchor selection')
        seed.update(extra=sha(D/'sign_extra.json'),pilot=sha(a.root/'pilot'/'sealed.json'))
    if a.phase!='trace':seed['reader']=sha(a.reader)
    if a.phase!='pilot':seed.update(v5=w.META['upstream_sha'],relay=w.SOURCES)
    commit(a.out/'protocol.json',seed)
    vol=access.Local(a.root,d,a.cache,more)
    sys,reader=initialize(a)
    tick=time.monotonic();key=-1;s=None
    rows={}
    for r in sites:
        if (a.out/'pause').exists():return
        uid=r['uid']
        if uid not in d['selected']:continue
        i=r['canvas']
        if a.probe and any(t.startswith(str(i)+'-')for t in rows):continue
        out=a.out/uid
        if not out.exists():
            if a.phase!='trace'and i!=key:s=access.ref(a.root,d,i);key=i
            if a.phase=='pilot':record,fields=screen(r,s,vol,reader)
            elif a.phase=='active':record,fields=recheck(r,s,vol,sys,reader,a.root,pilots['rows'][uid],READS)
            else:record,fields=traces(r,vol,sys)
            store(out,record,fields)
        entry,rows[uid]=recover(out,uid)
        if len(rows)%5==0 or a.probe or len(rows)==1:
            print(a.phase,uid,len(rows),len(vol.seen),round(time.monotonic()-tick,1),flush=True)
    if not a.probe:ensure(set(rows)==set(d['selected']),'Coverage mismatch')
    commit(a.out/'sealed.json',dict(pin=pin,protocol=sha(a.out/'protocol.json'),rows=rows))
    print('Sealed',a.phase,len(rows),flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('compose','pilot','trace','active'))
    for k in ('root','reader','cache','scroll-trace','relay','cubes'):
        p.add_argument('--'+k,type=Path,required=k=='root')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    a.fetch=False;a.secondary=None
    ensure(__debug__,'No -O')
    driver(a)
if __name__=='__main__':main()
