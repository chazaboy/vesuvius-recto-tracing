"""Strict triangle intersections with a pair of independently stored recto surfaces."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage as nd
from PIL import Image

def check(v,msg):
    if not v:raise ValueError(msg)

def digest(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def triangles(present,g):
    a,b,c,d=g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]
    mask=present[:-1,:-1]&present[:-1,1:]&present[1:,1:]&present[1:,:-1]
    for u,v in ((a,b),(b,c),(c,d),(d,a)):
        mask&=np.linalg.norm(u-v,axis=2)<=4
    one=np.stack([v[mask]for v in [a,b,c]],1)
    two=np.stack([v[mask]for v in [a,c,d]],1)
    def ok(t):
        return np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1.e-6
    both=ok(one)&ok(two)
    return np.concatenate((one[both],two[both]),0)
def surface(root,doc,r):
    name=doc['name']
    assert name.startswith(r['roll']+'-x')and Path(name).name==name
    p=root/'surfaces'/name
    check(set(doc['hashes'])=={'meta.json','mask.tif','x.tif','y.tif','z.tif'},'Wrong reference components')
    check(all(digest(p/t)==h for t,h in doc['hashes'].items()),'Changed reference geometry')
    meta=json.loads((p/'meta.json').read_bytes())
    check(meta['surface_side']=='recto' and meta['scroll']==r['roll']and meta['grid_step_vx']==2 and meta['uuid']==name,'Scan metadata')
    z=np.stack([np.array(Image.open(p/(t+'.tif')))for t in 'xyz'],-1)
    v=np.asarray(Image.open(p/'mask.tif'))>0
    check(np.array_equal(v,(z>0).all(-1))and z.dtype=='f4','Inconsistent TIFXYZ support')
    return triangles(v,z.astype('f8')-r['origin']),meta['scan']
def intersect(faces,b,n,shape=(256,256,256)):
    """Intersect parallel rays with triangles projected into the ray plane.
    Use a 2D spatial index for a conservative set, then exact barycentric weights.
    """
    orig=b.reshape(-1,3)
    def missing():
        return np.full(b.shape[:-1],np.nan),np.zeros_like(b),np.zeros(b.shape[:-1],bool)
    if not len(faces):return missing()
    ax=np.eye(3)[np.argmin(abs(n))]
    s=np.cross(ax,n);s/=np.linalg.norm(s)
    t=np.cross(n,s)
    frame=np.stack((s,t),1)
    uv=orig@frame
    # Cheap conservative clipping to the chart's projected UV and depth extent.
    # The far vertex of an intact cell can be up to two edges away.
    limlo=uv.min(0)-8.01;limhi=uv.max(0)+8.01
    inside=((faces[:,0]@frame>=limlo)&(faces[:,0]@frame<=limhi)).all(1)
    faces=faces[inside]
    if not len(faces):return missing()
    mid=faces.mean(1)
    radius=np.max(np.linalg.norm(faces-mid[:,None],axis=-1))
    batches=cKDTree(mid@frame).query_ball_point(uv,radius+1.e-4)
    lens=np.fromiter(map(len,batches),int,len(batches))
    if lens.sum()==0:return missing()
    row=np.repeat(np.arange(len(uv)),lens);index=np.concatenate(batches).astype(int)
    pol=faces[index];a=pol[:,1]-pol[:,0];c=pol[:,2]-pol[:,0]
    d=orig[row]-pol[:,0]
    dot=lambda p,q:np.einsum('ij,ij->i',p,q)
    cross=np.cross(n,c);back=np.cross(d,a)
    det=dot(a,cross)
    usable=abs(det)>1.e-9
    denom=np.where(usable,det,1.)
    x=dot(d,cross)/denom;y=(back@n)/denom;z=dot(c,back)/denom
    loc=orig[row]+z[:,None]*n
    hit=usable&(x>=-1.e-6)&(y>=-1.e-6)&(x+y<=1.000001)&(abs(z)<=64.)
    hit&=((loc>=0.)&(loc<=np.asarray(shape[::-1])-1.)).all(1)
    idx=row[hit];depth=z[hit]
    lower=np.full(len(uv),np.inf);upper=np.full(len(uv),-np.inf)
    np.minimum.at(lower,idx,depth);np.maximum.at(upper,idx,depth)
    tri=np.cross(a[hit],c[hit])
    tri/=np.linalg.norm(tri,axis=1)[:,None]
    tri*=np.sign(tri@n)[:,None]
    normals=np.zeros_like(orig)
    np.add.at(normals,idx,tri)
    normals/=np.maximum(1.e-12,np.linalg.norm(normals,axis=1))[:,None]
    multiple=(upper-lower)>.04
    keep=np.isfinite(lower)&~multiple&((normals@n)>=.5)
    offset=np.full(len(uv),np.nan);offset[keep]=.5*(lower[keep]+upper[keep])
    return offset.reshape(b.shape[:-1]),normals.reshape(b.shape),multiple.reshape(b.shape[:-1])
def classify(a,b,h,limit=4.):
    return np.select([~np.isfinite(h),abs(h-a)<=limit,abs(h-b)<=limit],[3,0,1],default=2).astype('u1')
def squares(a):
    return a[:-1,:-1]&a[:-1,1:]&a[1:,:-1]&a[1:,1:]
def strip(b,n,h,valid,codes,dist):
    g=b+h[...,None]*n
    a,b1,c,d=g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]
    keep=squares(valid)
    solid=squares(valid&(codes==0))
    for x,y in [(a,b1),(b1,c),(c,d),(d,a)]:
        solid&=np.linalg.norm(x-y,axis=2)<=4.
    solid&=np.sum(np.cross(b1-a,c-a)*np.cross(c-a,d-a),-1)>0.
    sides=0;measured=0
    half=len(h)//2
    for key in [slice(0,half-dist-1),slice(half+dist+1,None)]:
        use=keep[key]
        if not use.size:continue
        measured+=int(4*int(use.sum())>=3*use.size)
        lab,m=nd.label(solid[key])
        if m==0:continue
        spanning=np.intersect1d(lab[0],lab[-1])
        size=np.bincount(lab.ravel())[spanning[spanning>0]]
        sides+=int(len(size)>0 and 5*int(size.max())>=4*int(use.sum()))
    eligible=int(keep.sum())
    count=int(solid.sum())
    right=int((valid&(codes==0)).sum())
    total=int(valid.sum())
    good=measured==2 and sides==2 and 10*count>=9*eligible and not np.any((codes==1)&valid)
    return dict(cells=eligible,intact=count,spans=sides,assessed_sides=measured,
              **{'strict'+str(limit):int(good and 100*right>=limit*total) for limit in (90,95,99)})
def score(q,b,axis,pair,geom,done,shape=(256,)*3):
    target,na,ma=intersect(pair[0],b,axis,shape)
    other,nb,mb=intersect(pair[1],b,axis,shape)
    delta=abs(other-target)
    sep=(np.abs(np.sum(na*nb,-1))>=.7)&(delta>=12)&(delta<=56)
    other[~sep]=np.nan
    common=np.logical_and.reduce([np.isfinite(h)for h in geom.values()])
    rows=np.abs(np.arange(len(b))-len(b)//2)[:,None]
    answer={}
    for label,dist in [('outer',12),('full',0)]:
        bank=(rows>dist)&np.isfinite(target)
        block=dict(possible=int(np.sum(rows>dist)*b.shape[1]),target=int(bank.sum()),dual=int((bank&sep).sum()),
                   multi=int(((ma|mb)&(rows>dist)).sum()),shared=int((bank&common).sum()),shared_dual=int((bank&common&sep).sum()))
        counters={}
        post=classify(target,other,geom['RC14'])
        for arm,h in geom.items():
            y=classify(target,other,h)
            active=int(done[arm])
            use=bank&sep
            flags=dict(target=int((bank&(y==0)).sum()),hit2=int((bank&(abs(h-target)<=2)).sum()),
                       other=int((bank&(y==1)).sum()),missing=int((bank&(y==3)).sum()),
                       dual_target=int((use&(y==0)).sum()),dual_missing=int((use&(y==3)).sum()),
                       shared_target=int((bank&common&(y==0)).sum()),shared_other=int((bank&common&(y==1)).sum()),
                       shared_dual_target=int((use&common&(y==0)).sum()),traces=1,
                       wrong_traces=int(np.any(bank&(y==1))),ontime=active,attempted60=active*block['target'])
            flags.update(strip(b,axis,h,bank,y,dist))
            for key in ['target','other','missing','dual_target','intact']:flags[key+'60']=active*flags[key]
            flags['strict95_60']=active*flags['strict95']
            matrix=np.bincount(y[use]*4+post[use],minlength=16)
            for j,val in enumerate(matrix):flags['move'+str(j//4)+str(j%4)]=int(val)
            counters[arm]=flags
        for arm,flags in counters.items():
            for key in ('strict95','strict95_60','wrong_traces'):
                a,c=flags[key],counters['RC14'][key]
                flags[key+'_gain']=int(c and not a)
                flags[key+'_loss']=int(a and not c)
        answer[label]=dict(population=block,results=counters)
    return answer
def add(parts):
    if type(parts[0])==dict:return {k:add([p[k]for p in parts])for k in parts[0]}
    return sum(parts)
def compare(part):
    rolls=[v['stats']for v in part]
    rng=np.random.default_rng(24152)
    pulls=rng.integers(0,len(rolls),(5000,len(rolls)))
    outputs={}
    for band,levels in add(rolls).items():
        stats=levels['results'];info={}
        for arm in stats:
            info[arm]={}
            for field in ['target','target60','dual_target','other','shared_target','shared_other','wrong_traces','intact','strict95','strict95_60','all_six']:
                s=np.array([t[band]['results']['RC14'][field]-t[band]['results'][arm][field]for t in rolls])
                v=s.sum()
                info[arm][field]=dict(delta=int(v),wins=int((s>0).sum()),losses=int((s<0).sum()),
                 without_one=[int(v-s.max()),int(v-s.min())],ci=np.percentile(s[pulls].sum(1),[2.5,97.5]).tolist())
        outputs[band]={**levels,'paired':info}
    return outputs
def grade(a,doc,p):
    read=p.read
    details=read(a.references)
    seal=read(a.out/'sealed.json')
    check(details['predictions']==digest(a.out/'sealed.json')and seal['config']==digest(a.out/'config.json')and p.config(a)==read(a.out/'config.json'),'Changed or incomplete inputs')
    check(set(seal['traces'])=={k+'/'+m for k in p.KEYS for m in p.ARMS},'Unmatched prediction arms')
    objects=[]
    for k in p.KEYS:
        logs={};dur={}
        for m in p.ARMS:
            ledger=a.out/k/m/'timing.json'
            check(digest(ledger)==seal['traces'][k+'/'+m],'Changed event ledger')
            entries=read(ledger)
            check(len(entries)==36,'Missing attempts')
            logs[m]={(v['id'],v['trace']):v for v in entries}
            dur[m]=entries[-1]['t']
        records=[]
        for r in doc[k]:
            ct=p.cut(a.root,r)
            uid=r['id'];item=details['sites'][str(uid)]
            (first,s1),(second,s2)=[surface(a.root,item[key],r)for key in ['a','b']]
            check(s1==s2,'Cross-scan reference')
            group=[]
            for j,r0 in enumerate(r['marks']):
                rail=np.array(r0)-r['origin']
                b,n=p.w.sg.seed_grid(ct,rail,64,2)
                ref,axis=p.fixed14.plane(ct,rail)
                check(np.array_equal(ref,b)and np.array_equal(n,axis),'Register changed')
                heights={};cutoffs={}
                for m in p.ARMS:
                    f=a.out/k/m/(str(uid)+'-'+str(j)+'.npy')
                    data=logs[m][(uid,j)]
                    check(digest(f)==data['hash'],'Edited depth matrix')
                    h=np.load(f,allow_pickle=False)
                    check(h.shape==b.shape[:2],'Depth dimensions')
                    keep=((b+h[...,None]*n>=0)&(b+h[...,None]*n<=255)).all(-1)
                    heights[m]=np.where(keep,h,np.nan)
                    cutoffs[m]=data['t']<=60
                group.append(score(j,b,n,(first,second),heights,cutoffs))
            stats=add(group)
            for band in stats.values():
                for result in band['results'].values():
                    result['all_six']=int(result['strict95']==6)
                    result['all_six60']=int(result['strict95_60']==6)
            records.append(dict(site=uid,stats=stats))
        total=add([q['stats']for q in records])
        objects.append(dict(roll=k,sites=records,stats=total,time=dur))
        print(k,total['outer']['population'],[(m,r['target'],r['other'],r['ontime'])for m,r in total['outer']['results'].items()],flush=True)
    summaries={'open':compare(objects[:7]),'comparison':compare(objects[7:]),'all':compare(objects)}
    p.lock(a.out/'scores.json',dict(charts=objects,groups=summaries,source=details['predictions'],references=digest(a.references),script=digest(Path(__file__))))
def tests():
    points=np.arange(4.,65.,2)
    i,j=np.meshgrid(points,points,indexing='ij')
    base=np.stack([i,j,i*0+91.],-1)
    axis=np.array([0.,0.,1.])
    panel=base.copy();panel[...,2]+=((i+j)*.1)
    mask=np.ones(i.shape,bool)
    a=triangles(mask,panel)
    offset,normal,m=intersect(a,base,axis)
    check(np.allclose(offset,(i+j)*.1)and not m.any(),'Tilted plane or triangle seams')
    check((normal@axis>.98).all(),'Normal')
    b=triangles(mask,panel+15*axis)
    h,r,v=intersect(np.concatenate([a,b]),base,axis)
    check(v.all()and np.isnan(h).all(),'Multiple sheets on target mesh')
    sec=panel+15*axis;sec[12:16,12:16]=-1
    cut=triangles((sec>=0).all(-1),sec)
    y,_,_=intersect(cut,base,axis)
    check(np.isnan(y[13,13])and np.isfinite(y[21,21]),'Hole')
    x=score(0,base,axis,[a,b],dict(RC14=offset,v5=offset+15),dict(RC14=True,v5=False))['full']
    k=x['population']['dual'];check(k==i.size-len(points),'Corresponding rays')
    d=x['results']['v5']
    check(d['other']==d['move10']==k and d['other60']==0,'Known layer switch')
    check(d['strict95']==0 and d['strict95_gain']==1 and x['results']['RC14']['strict95_60']==1,'Whole strip')
    damage=offset.copy();damage[2]=np.nan
    sheet=score(0,base,axis,[a,b],dict(RC14=damage),dict(RC14=True))['full']['results']['RC14']
    check(sheet['spans']==1 and sheet['strict90']==0 and sheet['intact']<sheet['cells'],'Broken path')
    jump=offset.copy();jump[4::2]+=3.95
    torn=score(0,base,axis,[a,b],dict(RC14=jump),dict(RC14=True))['full']['results']['RC14']
    check(torn['target']==k and torn['strict95']==0,'Geometric seam despite target hits')
    x=score(0,base,axis,[a,a],dict(RC14=offset),dict(RC14=True))
    check(x['outer']['population']['dual']==0,'Duplicated reference')
    print('Triangle registration, contact scoring and time checks passed')
if __name__=='__main__':tests()
