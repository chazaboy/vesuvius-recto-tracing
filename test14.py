"""Offline regression suite. Only synthetic geometry and locally generated voxels are used."""
from pathlib import Path
import sys,json,uuid,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rc14
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from io14 import read,write_mesh,read_mesh,digest,ct_input,save,sha,check_points,physical
from inspect14 import section,sample
import screen14,ordered14,collar14,route14

def check(ok,msg='Regression check failed'):
    if not ok:raise AssertionError(msg)

def reject(fn,phrase=None):
    try:fn()
    except (ValueError,OSError,ArithmeticError)as e:
        if phrase:check(phrase.lower() in str(e).lower(),str(e))
        return
    raise AssertionError('Expected refusal')

def cli(*args):
    return rc14.main(rc14.parser().parse_args([str(x)for x in args]))

def graph_tests(d):
    # Independent linear X/Y/Z ramp, nonzero origin, missing tiles and a discontinuous block boundary.
    grid=np.indices((128,128,128),dtype='i4')
    rows=[]
    for k in (0,1,3):
        p=d/f'block{k}.raw'
        ((3*grid[0]+7*grid[1]+grid[2]+128*k)%251).astype('u1').tofile(p)
        rows.append(dict(file=p.name,zyx=[3,2,11+k],sha256=sha(p)))
    f=d/'blocks.json';save(f,dict(format='uint8-zyx-128',blocks=rows))
    m=ct_input(f);sp=ct_input(f,cache_mib=4)
    ensure_origin=(1408,256,384)
    check(np.array_equal(m[1],ensure_origin)and np.array_equal(m[1],sp[1]))
    check(np.array_equal(m[2],sp[2])and int(sp[2].sum())==3)
    coords=np.random.default_rng(314).uniform(0,1,(3,304))*np.array([127,127,511])[:,None]
    coords[:,:6]=[[3]*6,[2]*6,[126,127.3,248,255.9,381,432.55]]
    a=sp[0].samples(coords);b=nd.map_coordinates(m[0],coords,order=1,prefilter=False,output='f8')
    check(np.max(abs(a-b))<1.e-9,'Bad sparse interpolation')
    for q in [m,sp]:
        clean,valid=sample(q,coords[:,None].transpose(1,2,0)[...,::-1]+m[1],np.ones((1,304),bool))
        check(valid[0,:6].tolist()==[True,True,True,False,False,True])
        reject(lambda:check_points([[1408+256,310,415]],q),'Missing CT')
    check(np.array_equal(sp[0][19,40:55,122:157],m[0][19,40:55,122:157]))
    check(sp[0].verify()['used']==3)
    f1=d/'dup.json';save(f1,dict(format='uint8-zyx-128',blocks=rows+[rows[0]]))
    for mode in (None,4):reject(lambda:ct_input(f1,cache_mib=mode),'duplicate')
    with (d/rows[0]['file']).open('r+b')as f1:f1.write(b'Y')
    reject(lambda:sp[0].verify(),'changed')
    reject(lambda:ct_input(f),'digest')

def surface_tests(d):
    # Tilted vertical sheet, UV growing in X and Z. Normals point toward negative Y.
    i,j=np.mgrid[0:13,0:13]
    origin=np.array([480,700,900])
    local=np.stack([j*20+27,73+(i-6)*2,24+i*20],-1)
    ideal=(local+origin).astype('f4');broken=ideal.copy()
    broken[4:9,4:9]=-1;v=broken[:,:,0]>=0
    src=d/'source.tifxyz';dst=d/'filled.tifxyz';back=d/'original.tifxyz';again=d/'again.tifxyz'
    registration=dict(volume='test01',coordinates=dict(volume_uuid='test01',scale_factor=1.))
    write_mesh(src,broken,20.,{},um=9.366,source_meta=registration)
    p=d/'render.npz'
    ct=np.broadcast_to(np.arange(144,dtype='u1')[None,:,None],(296,144,296)).copy()
    for z in range(len(ct)):ct[z]=np.clip(135+95*np.cos((ct[z].astype(float)-73-(z-144)*.1)*.48),0,255)
    np.savez(p,ct=ct,origin=origin)
    reject(lambda:ct_input(p,origin=[1,2,3]),'differ')
    reject(lambda:physical({'voxel_size_um':9.366},8.64),'disagree')
    check(len(section(ideal,1044.5))==24)
    patch=cli('fill','--mesh',src,'--out',dst,'--rule','geometry','--yx',6,6,'--device','cpu')
    ans=read_mesh(dst)[0]
    check(patch['count']==25 and np.array_equal(ans[v],ideal[v])and np.max(abs(ans-ideal))<.01)
    cli('undo','--mesh',dst,'--out',back)
    cli('redo','--mesh',back,'--out',again)
    check(np.array_equal(read_mesh(back)[0],broken)and np.array_equal(read_mesh(again)[0],ans))
    for folder in [dst,back,again]:
        meta=read_mesh(folder)[3]
        check(all(meta[k]==q for k,q in registration.items())and meta['uuid']==folder.stem)
    altered=read(again/'meta.json')
    altered['volume']='changed'
    (again/'meta.json').write_text(json.dumps(altered),encoding='utf-8')
    reject(lambda:cli('undo','--mesh',again,'--out',d/'wrong-volume'),'metadata changed')
    check(digest(read_mesh(src)[0])==digest(broken))
    reject(lambda:cli('redo','--mesh',dst,'--out',d/'wrong.tifxyz'),'revision')
    reject(lambda:cli('undo','--mesh',dst,'--out',back),'unused')
    m=cli('restore','--mesh',src,'--out',d/'repaired','--ct',p,'--yx',6,6,'--device','cpu')
    check(m['inferred']==25 and m['interior']>40000)
    with np.load(d/'repaired/window.npz')as q:
        check(q['ct'].shape==(21,384,384)and q['valid'][192,192])
        check(np.allclose(q['xyz'][192,192],ideal[6,6],atol=.01))
        check(q['normal'][192,192,1]<-.97)
    with (dst/'change.npz').open('ab')as f:f.write(b'changed receipt')
    reject(lambda:cli('undo','--mesh',dst,'--out',d/'corrupt'),'changed')
    missing=(d/'edge.tifxyz');edge=broken.copy();edge[:5,5]=-1
    write_mesh(missing,edge,20.,{})
    reject(lambda:cli('fill','--mesh',missing,'--out',d/'noedge','--rule','geometry','--yx',6,6),'exterior')
    Image.fromarray(v.astype('u1')*255).save(missing/'mask.tif')
    reject(lambda:read_mesh(missing),'disagree')
    # An independent check using the included CT-only four-mark model at nonzero origin.
    marks=ideal[6,5]+np.arange(4)[:,None]*[16.,0.,0.]
    save(d/'guide.json',marks.tolist())
    q=cli('trace','--ct',p,'--out',d/'proposal.tifxyz','--mode','patch','--marks',d/'guide.json','--device','cpu')
    arr=read_mesh(d/'proposal.tifxyz')[0]
    check(np.allclose(arr[len(arr)//2,::8],marks,atol=.05))
    check(q['positions']>0 and (d/'proposal.tifxyz/xy-overlay.png').is_file())
    q=cli('trace','--ct',p,'--out',d/'wide.tifxyz','--mode','wide','--marks',d/'guide.json','--device','cpu')
    arr=read_mesh(d/'wide.tifxyz')[0]
    check(arr.shape==(65,25,3)and np.allclose(arr[32,::8],marks,atol=.05))
    check(q['positions']>0 and (d/'wide.tifxyz/xy-overlay.png').is_file())
    r=cli('review','--ct',p,'--mesh',d/'wide.tifxyz','--out',d/'wide-review','--marks',d/'guide.json','--device','cpu')
    check(r['score']>=0 and np.array_equal(r['xyz'],arr[tuple(r['yx'])]))
    check(read(d/'wide-review/review-points.json')['collections']['1']['points']['1']['p']==r['xyz'])
    args=['--ct',p,'--mode','recto','--marks',d/'guide.json','--device','cpu','--threads',1]
    import io14 as io
    collection=dict(vc_pointcollections_json_version='1',collections={
        '1':dict(name='rail',points={str(20-i):{'p':row.tolist()}for i,row in enumerate(marks[::-1])}),
        '2':dict(name='other',points={})})
    save(d/'registered-marks.json',collection)
    check(cli('trace',*args,'--marks',d/'registered-marks.json','--collection','rail','--volume','registered','--out',d/'recto.tifxyz')['positions']>0)
    verify=read_mesh(d/'recto.tifxyz')[3]
    check(verify['volume']==verify['coordinates']['volume_uuid']=='registered'and io._legacy_meta.get()is None)
    reject(lambda:cli('trace',*args,'--collection','missing','--volume','another','--out',d/'wrong-marks'),'only with VC3D')
    check(io._legacy_meta.get()is None)
    proposal=read_mesh(d/'recto.tifxyz')[0]
    check(np.allclose(proposal[32,::8],marks,atol=.004))
    cli('review',*args,'--mesh',d/'wide.tifxyz','--out',d/'recto-review')
    import mesh_change14
    from PIL import Image as FlagImage
    live=(arr>=0).all(-1)
    seed=np.zeros_like(live)
    seed[tuple(np.argwhere(live)[::17].T)]=True
    FlagImage.fromarray(seed.astype('u1')*255).save(d/'wide.tifxyz/check.png')
    changed=cli('revise',*args,'--mesh',d/'wide.tifxyz','--out',d/'recto-change')
    check(changed['review']==read(d/'recto-review/rc14.json')['review'])
    check(changed['review']['eligible']and (d/'recto-change/priority.png').exists())
    adj=read_mesh(d/'recto-change')[0]
    check(np.array_equal(arr[...,0]>=0,adj[...,0]>=0))
    cli('undo','--mesh',d/'recto-change','--out',d/'recto-prior')
    cli('redo','--mesh',d/'recto-prior','--out',d/'recto-repeat')
    check(np.array_equal(read_mesh(d/'recto-prior')[0],arr)and np.array_equal(read_mesh(d/'recto-repeat')[0],adj))
    check(changed['review_version']==1 and changed['source_warnings']==int(seed.sum()))
    kept=mesh_change14.mask(d/'recto-change',live)
    check(not (seed&~kept).any()and np.array_equal(kept,mesh_change14.mask(d/'recto-repeat',live)))
    check(np.array_equal(seed,mesh_change14.mask(d/'recto-prior',live))and np.array_equal(seed,mesh_change14.mask(d/'wide.tifxyz',live)))
    from scatter_action import points
    sel=points(d/'recto-review/review-points.json')
    check(np.array_equal(sel[0],changed['review']['xyz']))
    save(d/'collections.json',dict(vc_pointcollections_json_version='1',collections={
        '4':dict(name='alpha',points={'10':dict(p=[3,2,1]),'2':dict(p=[6,4,5])}),
        '3':dict(name='beta',points={'6':dict(p=[12,13,14])})}))
    check(np.array_equal(points(d/'collections.json','alpha'),[[6,4,5],[3,2,1]]))
    reject(lambda:points(d/'collections.json'),'exactly one')
    (d/'clicks.csv').write_text('Z,Y,X\n5,4,6\n1,2,3\n')
    check(np.array_equal(points(d/'clicks.csv'),points(d/'collections.json','4')))
    reject(lambda:points(d/'clicks.csv','alpha'),'only with VC3D')
    off=marks.copy();off[:,0]+=1;save(d/'wrong-rail.json',off.tolist())
    reject(lambda:cli('review','--ct',p,'--mesh',d/'wide.tifxyz','--out',d/'badchart',
                      '--marks',d/'wrong-rail.json','--device','cpu'),'rays')
    reject(lambda:cli('trace','--ct',p,'--out',d/'badwide','--mode','wide','--half-width',96,
                      '--marks',d/'guide.json','--device','cpu'),'half-width')

def ink_tests():
    x=np.random.default_rng(151).integers(0,256,(17,384,418),dtype='u1')[:,:,:384]
    for a in [x,x%3,np.maximum(254,x),x*0]:
        check(np.array_equal(ordered14.lookup(a),ordered14.lookup(np.ascontiguousarray(a),packed=True)))
    check(len(ordered14.registration(576,577))==6)
    reject(lambda:ordered14.registration(384,384,[[0,0],[0,0]]))
    check(len(ordered14.plan(15,337))==1 and len(ordered14.plan(60,337))==4)
    v=np.ones((384,384),bool);v[:5]=False
    t=x.astype('f4')/255.;t[0]=.03;t[-1]=.79;t[-1,11:19,3:17]=.8
    def run(k,items):return np.stack([r[0]for r in items])
    for cut in [.5,.8,.9]:
        rows=[(t,v),(None,v&False)]
        partial,calls=screen14.screen(rows,run,cut)
        full,slow=screen14.screen(rows,run,cut,always=True)
        for a,b in zip(partial,full):
            for s in ('index','probability'):check(np.array_equal(a[s],b[s]),'Early-exit error')
        check(calls<=slow and (cut!=.9 or calls<slow))
    check(int(len(screen14.screen([(t,v)],run,.8)[0][0]['index']))==8*14)
    # Verify native integer and half-pixel conventions against a linear ramp.
    for step,shift in [(4,0.),(20,.5)]:
        uv=np.arange(0,401,step)
        g=np.stack(np.meshgrid(uv+1,uv+4),-1).astype('f4')
        g=np.concatenate([g,np.full((*g.shape[:2],1),18,'f4')],2)
        xyz,n,ok=collar14.attach(g,step,shift)
        check(ok.all()and np.allclose(xyz[192,192],[201+shift,204+shift,18.]))
        ct=np.broadcast_to(np.arange(36,dtype='u1')[:,None,None],(36,416,416))
        planes,sampled=collar14.planes((ct,np.zeros(3),None),xyz,n,ok,0.,-1)
        check(sampled.all()and np.array_equal(planes[:,192,192],np.arange(28,7,-1)))

def track_tests(d):
    z=np.arange(32,65,8)
    line=np.column_stack([np.full(800,40),100+2*np.arange(800)])
    raw=np.vstack([line[:1],np.diff(line,axis=0)])
    np.savez(d/'slab.npz',z=z,counts=np.ones(5,int),keys=np.arange(5),lengths=np.full(5,len(line)),yx=np.tile(raw,(5,1)))
    save(d/'tips.json',[[[124,40,48],[140,40,48]],[[788,40,48],[804,40,48]],[[0,0,48],[1,0,48]]])
    summary=cli('walk','--out',d/'walk','--marks',d/'tips.json','--sections',d/'slab.npz','--observed')
    with np.load(d/'walk/walk.npz')as z:
        check(z['eligible'].tolist()==[True,True,False]and z['keep'].tolist()==[True,False])
        check(np.allclose(z['xyz'][:,0],[[140,40,48],[804,40,48]]))
        check(np.allclose(z['xyz'][:,-1],[[1164,40,48],[1828,40,48]]))
    check(summary['kept_original']==1 and summary['requested']==3)
    save(d/'other.json',[[124,40,48],[140,40,40]])
    reject(lambda:cli('walk','--out',d/'no','--marks',d/'other.json','--sections',d/'slab.npz'),'middle section')

def pilot_tests():
    import ink14,orient14
    check(orient14.vote([[1.,.3]]*3+[[0.,.2]])==(0,))
    check(orient14.vote([[1.,1.]]*4)==(0,1))
    check(orient14.vote([[0.,0.]]*4)==(0,1))
    check(orient14.vote([[1.,.2]]*2+[[0.,.3]]*2)==(0,1))
    check(orient14.vote([[1.,.1]]*3)==(0,1))
    rng=np.random.default_rng(132)
    data=rng.integers(1,241,(21,384,384),dtype='u1')
    data[18]=60
    mask=np.ones((384,384),bool)
    mask[:,0]=False
    empty=np.zeros_like(mask)
    class Reader:
        def __init__(self,index):self.i=index
        def run(self,values):
            return np.stack([np.clip(a[0]*.05+(.45+.031*self.i),0.,1.)for a in values]).astype('f4')
    nets={n:Reader(i)for i,n in enumerate(ink14.NAMES)}
    ref,_=ink14.inference(data,mask,nets,ink14.NAMES,'both')
    import automatic14 as auto
    check(auto.decide(np.zeros((2,12)))['orders']==[0,1],'Exact tie')
    check(auto.decide(np.empty((2,0)))['orders']==[0,1],'Empty chart')
    d=np.linspace(0,1,77)
    check(auto.decide(np.array([d*.95,d]))['orders']==[1],'One order')
    check(auto.decide(np.array([d*.94+.06,d]))['orders']==[0,1],'Conflict')
    pair=np.array([[d*.25,d,d*.3],[d*.25,d*.3,d]])
    check(auto.offsets(pair)[0]==[1,2]and auto.offsets(pair[:,[0,2,1]])[0]==[2,1],'Signed shifts')
    check(auto.offsets(np.zeros_like(pair))[0]==[0,0],'Depth tie')
    # Opposite gradients at the center, aligned but weaker off-center.
    # Each Reader prefers the center, the joint criterion still opens.
    both_center=np.array([[d,d*.75,d*.25],[1-d,d*.75,d*.25]])
    selected,gate=auto.offsets(both_center)
    check(gate['enabled']and selected==[0,0],'Joint gate independent of selected offsets')
    check(np.allclose(auto.combine(d,both_center,selected,True),d*.5+.25),'Joint score')
    check(np.array_equal(auto.combine(d,both_center,selected,False),d),'Closed gate')
    for central_only in (False,True):
        outputs=[]
        for rev in (False,True):
            def take(k):return (data[::-1]if rev else data),mask if k==0 else empty
            def write(k,s,v,m,av):
                check(not s[~av].any()and not s[:,~v].any(),'Invented score')
                if k==0:
                    check(av.any()and m.all(),'Central observations')
                    outputs.append(s[::-1]if rev else s)
                else:check(not av.any()and not m.any(),'Unmeasured tile')
                return {}
            r=auto.chart([0,1],take,nets,write,central_only=central_only)
            check(r['measured']==1 and r['forward_examples']==(8 if central_only else 8+4*len(r['orders'])),'Compute counts')
        check(np.allclose(*outputs,atol=1.e-6),'End-to-end reversal')
    for rev in (False,True):
        for count,solo in [(9,False),(8,True),(3,False)]:
            def valid(j):return empty if j==1 else mask
            def load(j):return (data[::-1]if rev else data),valid(j)
            def write(j,s,v,m,av):
                check(not s[:,~v].any() and not s[~av].any())
                if j==1:check(not m.any()and not av.any())
                else:
                    goal=[1,1]if count==3 else [not rev,rev]
                    check(av.tolist()==goal)
                    if not solo:
                        check(np.array_equal(s[av],(ref[::-1]if rev else ref)[av]))
                    else:
                        buf=ink14.measured(*load(j))
                        want=nets['argus'].run([buf,buf[::-1]])
                        check(np.array_equal(s[av][:,v],want[av][:,v]))
                return int(m.sum())
            r=orient14.chart(list(range(count)),load,valid,nets,write,solo)
            check(r['abstained']==(count==3)and len(r['views'])==count)
            check(sum(v['receipt']for v in r['views'])==r['forward_examples'])
def guide_tests():
    import guides14 as g
    from scipy.spatial.distance import cdist
    ct=np.broadcast_to(np.arange(128,dtype='u1')[:,None,None],(128,384,384))
    rows,cols=np.indices((161,161),dtype='f4')
    mesh=np.stack((32+cols*2,32+rows*2,rows*0+64),axis=2)
    valid=np.ones(mesh.shape[:2],bool)
    target=mesh[80,80]
    data=ct,np.zeros(3),None
    result=g.choose(mesh,valid,(80,80),target,data)
    check(len(result)==4,'Expected four separated lines on a planar source')
    used=[]
    for r in result:
        marked=g.points(np.array(r['ij']),mesh,valid.astype('f4'))[0]
        check(len(marked)==r['count'] and len(marked)>=6)
        check(g.clear(marked,data) and np.linalg.norm(marked-target,axis=1).min()>=72)
        if used:check(cdist(marked,np.concatenate(used)).min()>=5)
        used.append(marked)
    blind=np.zeros((1,3,3),bool)
    check(not g.clear(used[0],(ct,np.zeros(3),blind)),'Seed through absent CT')
    damaged=valid.astype('f4')
    damaged[45,46]=0.
    check(g.points(np.array([[45.25,46.25]]),mesh,damaged)is None,'Fractional hole bypassed')
    y,x=np.indices((177,57),dtype=float)
    first=np.stack([x*2,y*2,50+x*0],axis=-1)
    first[:36]=np.nan
    cut=g.transverse(first,24)
    check(len(cut)>=12 and np.isfinite(cut).all() and np.allclose(np.diff(cut[:,1]),16))
    first[88]=np.nan
    reject(lambda:g.transverse(first,24),'No continuous')
def profile_tests():
    import normalpath14 as g
    i,j=np.indices((129,41),dtype=float)
    grid=np.stack((j*2+52,i*2+48,np.full_like(i,75)),axis=2)
    target=np.where(i<56,-4.,5.)
    values=-(g.LEVELS-target[...,None])**2
    motion=g.route(values,np.ones_like(values,bool))
    check(np.all(motion[56:81]==0) and np.min(motion[:20])< -3 and np.max(motion[-20:])>4)
    grid[8,2]=np.nan
    ok=np.ones((129,41,49),bool)
    result,scale=g.apply(grid,motion,ok)
    check(scale>0 and np.array_equal(np.isfinite(grid),np.isfinite(result))and np.array_equal(result[56:81],grid[56:81]))
    result,scale=g.apply(grid,motion,~ok)
    check(scale==0 and np.array_equal(result,grid,equal_nan=True),'Correction through unmeasured depth')
    reject(lambda:g.apply(grid,np.full_like(i,np.nan),ok),'Bad displacement')
def transfer_tests():
    import transfer14,ink14
    rng=np.random.default_rng(998)
    ct=rng.integers(10,231,(21,384,384),dtype='u1')
    ct[18]=65
    mask=np.ones((384,384),bool);mask[12]=False
    class Dummy:
        def run(self,b):
            return np.stack([np.clip(.5+.12*z[0],0,1) for z in b]).astype('f4')
    nets={k:Dummy()for k in transfer14.SIGNED}
    pilots={k:Dummy()for k in ['v3','argus']}
    def valid(i):return mask if i else np.zeros_like(mask)
    for flip in [False,True]:
        def load(i):return (ct[::-1]if flip else ct),valid(i)
        for n in [4,6]:
            def write(i,s,v,m,av):
                check(not s[:,~v].any()and not s[~av].any())
                if i==0:check(not m.any() and not av.any())
                else:
                    check(av.tolist()==([True,True]if n==4 else[not flip,flip]))
                    b=ink14.measured(*load(i))
                    wanted=Dummy().run([b,b[::-1]])
                    check(np.allclose(s[av][:,v],wanted[av][:,v],rtol=1.e-5,atol=1.e-6),'Bad mirror reduction')
                return int(m.sum())
            rec=transfer14.chart(list(range(n)),load,valid,nets,write,pilots)
            check(len(rec['views'])==n and rec['abstained']==(n==4))
            check(4*sum(t['receipt']for t in rec['views'])+4*len(rec['pilots'])==rec['forward_examples'])
def flat_tests():
    import flat14,torch
    class Net:
        mode='fp32'
        device=torch.device('cpu')
        def __init__(self):self.net=self
        def _logits(self,z):return (.5+.08*z[:,0]).clamp(0,1)
    rng=np.random.default_rng(831)
    valid=np.ones((384,384),bool)
    raw=rng.integers(32,224,(21,384,384),'u1')
    raw[:,:150,:150]=0;valid[:150,:150]=False
    for mode in ['flat','global','measured']:
        nets={'one':Net()}
        s,n=flat14.predict(nets,raw,valid,policy=mode)
        t,m=flat14.predict(nets,raw[::-1],valid,order=(0,),policy=mode,mirror=False)
        check(n==8*m==192 and not s[:,~valid].any()and not t[1].any())
        check(np.allclose(s[1],t[0],atol=1.e-6),'Flat order check failed')
        if mode=='global':
            q=flat14.measured_only(raw[2:-2])
            check(np.allclose(s[0,valid],np.clip(.5+.08*q[0,valid],0,1),atol=1.e-6),'Stitch calibration')
    for z in (np.zeros((17,128,128),'u1'),np.ones((17,128,128),'u1')*221):
        check(not flat14.robust(z).any(),'Constant-patch safeguard')
    a,b=flat14.predict(nets,raw,valid&False)
    check(b==0 and not a.any(),'Missing window was inferred')
    reject(lambda:flat14.predict(nets,raw,valid,order=(2,)),'order')
def recto_tests():
    import torch,recto14 as r,fixed14
    torch.set_num_threads(1)
    # Channels are in XYZ, native volume storage is ZYX.
    z,y,x=np.mgrid[0:13,0:14,0:15]
    vol=torch.as_tensor(x+3*y+8*z,dtype=torch.uint8)[None]
    q=torch.tensor([[[[[8.5,5.,6.25],[-.001,0.,1.],[14.,13.,12.]]]]])
    s,ok=r.sample(vol,q)
    check(np.allclose(s.ravel().numpy(),[73.5,0.,149.])and ok.ravel().tolist()==[True,False,True],'XYZ registration')
    e=torch.tensor([.25,.25,0.,.25,0.,0.])[None,:,None,None,None]
    a=r.axes(e,torch.eye(3)[None])
    check(torch.allclose(a.flatten(),torch.tensor([.5,.25,.25,.5,0.,0.])),'Dyad projection')
    m=torch.diag(torch.tensor([-1.,1.,1.]))[None]
    check(torch.allclose(r.axes(e,m).flatten(),torch.tensor([.5,.25,.25,-.5,0.,0.])),'Off-diagonal projection')
    p=torch.zeros(1,1,3,65);p[0,0,0,24]=.65;p[0,0,0,42]=.35;p[0,0,1,32]=1.
    for rule in ('peak','interval','mean'):
        values,conf=r.decode(p,rule)
        check(np.isclose(float(values[0,0,0]),-3.4 if rule=='mean'else -16.),'Separated posterior modes')
        check(float(values[0,0,1])==0. and float(conf[0,0,1])==1. and torch.isnan(values[0,0,2]),'Invalid depth')
    # The profile derivative and the cross-terms of the tensor must reverse
    # sign in a reflected frame. Verify on actual nonconstant image samples.
    arr=np.broadcast_to(((np.arange(160)*13)%241+1).astype('u1')[:,None,None],(160,160,160)).copy()
    points=np.array([[50.,80.,80.],[66.,80.,80.],[82.,80.,80.],[98.,80.,80.]])
    grid,axis=fixed14.plane(arr,points)
    plane,n,marks=r.assemble(grid,axis,points,'cpu')
    v=torch.from_numpy(arr)[None]
    X,valid=r.features(v,plane,n,marks)
    Y,other=r.features(v,plane.flip(1),-n,marks)
    Y=Y.flip((2,4));Y[:,1]*=-1
    check(X.shape==(1,16,65,25,73)and valid.shape==(1,65,25,65)and valid.all() and other.all(),'Registered sampling')
    check((X-Y).abs().max().item()<.0005 and not X[:,10:].any(),'Flip parity')
    reject(lambda:r.features(v,plane,n,marks,'direction'),'SD2')
    with torch.no_grad():
        logits=r.Recto().eval()(X)
        check(logits.shape==valid.shape and torch.isfinite(logits).all(),'Recto output shape')
def family_tests():
    import family14 as f
    rng=np.random.default_rng(912)
    u=rng.random((3,2,1024),'f4')
    u[:,1]*=.12
    coef=[.1,-.2,.3,-.4,.5,-.6,.7]
    a=f.choose(u,coef);b=f.choose(u[:,::-1],coef)
    check(a['orders']==[0]and b['orders']==[1]and a['weights']==b['weights'][::-1])
    s=f.fuse(u,a)
    check(np.array_equal(s,f.fuse(u[:,::-1],b)[::-1])and not s[1].any())
    t=np.broadcast_to(u[:,:1],u.shape)
    equal=f.choose(t,[0.]*7)
    check(equal['orders']==[0,1]and np.allclose(f.fuse(t,equal),t.mean(0)))
    z=np.zeros((3,2,0),'f4')
    check(f.choose(z,coef)['orders']==[0,1]and not f.fuse(z,f.choose(z,coef)).size)
    reject(lambda:f.choose(u,[0.]*6),'coefficients')
def queue_tests(d):
    import queue14 as batch, fixed14
    p=d/'line-check';p.mkdir()
    ct=np.broadcast_to(((np.arange(160)*7)%119+40).astype('u1')[None,:,None],(160,160,160)).copy()
    line=np.array([[50.,80.,80.],[66.,80.,80.],[82.,80.,80.],[98.,80.,80.]])
    base,n=fixed14.plane(ct,line)
    origin=np.array([4096,1120,2200])
    np.savez(p/'raw.npz',ct=ct,origin=origin)
    save(p/'guide.json',(line+origin).tolist())
    strips=[]
    for i in range(2):
        chart=np.asarray(base+origin,'f4')
        chart[:12]+=n*(10+9*i)
        chart[:2,:2]=-1.
        dst=p/f'{i}.tifxyz'
        write_mesh(dst,chart,2.,{},um=7.91,source_meta=dict(volume='demo'))
        strips.append(dict(label=f'<guide> {i}',mesh=dst.name,ct='raw.npz',marks='guide.json'))
    save(p/'bad.json',dict(volume='demo',strips=[strips[0]]*2))
    reject(lambda:batch.plan(p/'bad.json'),'distinct')
    save(p/'list.json',dict(volume='demo',strips=strips))
    q=p/'review'
    before=[digest(read_mesh(p/r['mesh'])[0])for r in strips]
    args=['queue','--list',p/'list.json','--device','cpu','--threads','1','--out',q]
    reject(lambda:cli(*args,'--limit',3),'limit')
    cli(*args,'--limit',1)
    ranked=read(q/'ranking.json')
    selected=ranked['selected'][0]
    check(ranked['ranking']==batch.ordering(ranked['items'])and selected==ranked['ranking'][0])
    check(read(q/'review-points.json')['collections']['1']['points']['1']['p']==ranked['items'][selected]['review']['xyz'])
    check('&lt;guide&gt;'in (q/'index.html').read_text('utf8') and (q/'001/xy-overlay.png').is_file())
    check(before==[digest(read_mesh(p/r['mesh'])[0])for r in strips])
    reject(lambda:cli(*args,'--limit',1),'unused')
    reject(lambda:batch.score(p/'list.json','other',strips[0],None),'volume')
    check(batch.ordering([dict(review=dict(score=s))for s in [1.,9.,9.,0.]])==[1,2,0,3])
def revisit_tests():
    import revisit14 as r
    origin=np.array([910,1120,2307])
    ct=np.broadcast_to(np.arange(256,dtype='u1')[:,None,None],(256,)*3)
    good=np.ones((2,)*3,bool);data=(ct,origin,good)
    y,x=np.mgrid[-55:56,-55:56]
    grid=(np.stack([128+2*x,128+2*y,128+0*x],-1)+origin).astype('f4')
    view=r.render(data,grid,np.ones(grid.shape[:2],bool),None)
    check(np.array_equal(view['pixels'][:,192,192],np.arange(116,141)))
    rails=r.src.rails(view,dict(y=192,x=192))
    check(all(q is not None for q in rails)and np.isclose(np.linalg.norm(rails[0]-rails[1],axis=1).min(),88.))
    check(r.check_overlap(data,origin,ct)==256**3)
    check(r.native_box(data,origin) is not None and r.native_box(data,origin-1)is None)
    bad=ct.copy();bad[22,40,90]=0
    reject(lambda:r.check_overlap(data,origin,bad),'disagrees')
    good[0,0,0]=False
    check(r.native_box(data,origin)is None)
    test=origin+np.array([[126,127,127],[134,123,126],[3,3,3],[254,254,254]])
    check(r.valid_boxes(data,test,test+2).tolist()==[False,True,False,False])
    check(not r.render(data,grid,np.ones(grid.shape[:2],bool),None)['v'][192,192])
    fields=np.zeros((5,2,384,384),'u1')
    fields[:4,0,192,192]=188
    pts,strict,_=r.src.targets(fields,view['inside'],2/3)
    check(strict.sum()==1 and pts[0]['group']=='strict')
    fields[4,0,192,192]=131
    check(not r.src.direction(fields).any())
    # Distinct hits of the same normal through a fold must be rejected.
    q=np.array([[5.,5.,85.]])
    n=np.array([[0.,0.,1.]])
    g=np.array([[[0.,0.,88.],[10.,0.,88.]],[[0.,10.,88.],[10.,10.,88.]]])
    d,v=r.src.cross(g,q,n)
    check(d[0]==3. and np.array_equal(v,n))
    fold=np.concatenate([g,np.full_like(g[:1],np.nan),g+n*3])
    check(np.isnan(r.src.cross(fold,q,n)[0][0]))
def compare_tests(d):
    from io import BytesIO
    import base64
    x,y,z=np.asarray([421,1602,8013])
    origin=np.array([x,y,z])
    ct=np.broadcast_to(np.arange(128,dtype='u1')[:,None,None],(128,128,256)).copy()
    cover=np.array([[[True,False]]])
    f=d/'review-ct.npz'
    np.savez(f,ct=ct,origin=origin,support=cover)
    i,j=np.indices((63,90))
    xyz=np.stack([2*j+16,2*i+4,i-31+63.25],-1)+origin
    xyz[25:28,45:48]=-1
    p=xyz[31,48]
    base=d/'forward-chart'
    alternate=d/'swapped-chart'
    unreg=d/'unknown-chart'
    flag=np.zeros_like(i,dtype=bool);flag[31,48]=True
    write_mesh(base,xyz,2.,{},flags=flag,source_meta={'volume':'unit'},um=7.91)
    write_mesh(alternate,xyz.transpose((1,0,2)),2.,{},source_meta={'coordinates':{'volume_uuid':'unit'}},um=7.91)
    write_mesh(unreg,xyz,2.,{})
    args=['compare','--ct',f,'--device','cpu','--xyz',*p,'--size',96,'--slices',3,'--interval',5]
    out=d/'review-page'
    title='A & </script> <em>'
    result=cli(*args,'--meshes',base,alternate,'--volume','unit','--names',title,'B','--out',out)
    body=(out/'index.html').read_text('utf8')
    check(result['html']==sha(out/'index.html')and title not in body and result['z']==[z+58,z+63,z+68])
    payload=json.loads(body.split('id="source">')[1].split('</script>')[0])
    check(len(payload['cards'])==2 and payload['cards'][0]['info']['name']==title)
    first=payload['cards'][0]
    pos=np.frombuffer(base64.b64decode(first['coords']),dtype='<f4').reshape(96,96,3)
    check(np.array_equal(pos[48,48],p)and np.isnan(pos[48,74]).all()and np.isnan(pos[38,44]).all())
    check(first['info']['warnings']>0)
    def raster(uri):return np.asarray(Image.open(BytesIO(base64.b64decode(uri.split(',')[1]))))
    a,b=[raster(c['images'][2])for c in payload['cards']]
    check(np.array_equal(a,b.transpose(1,0,2)))
    s=payload['planes'][1]
    check(s['info']['origin']==[x+64,y+18]and all(s['info']['segments']))
    check(s['info']['measured']==96*64 and np.array_equal(raster(s['img'])[10,82],[30,48,62]))
    check(all(np.allclose(np.array(lines)[:,[1,3]],48.,atol=.0001)for lines in s['edges']))
    reject(lambda:cli(*args,'--meshes',base,'--volume','other','--allow-unregistered','--out',d/'bad-vol'),'conflicting')
    reject(lambda:cli(*args,'--meshes',unreg,'--volume','unit','--out',d/'missing-id'),'missing')
    reject(lambda:cli(*args,'--meshes',base,'--um',8.51,'--volume','unit','--out',d/'bad-voxel'),'disagree')
    reject(lambda:cli(*args,'--meshes',base,'--slices',4,'--volume','unit','--out',d/'wrong-n'),'size')
    q=cli(*args,'--meshes',unreg,'--allow-unregistered','--volume','unit','--out',d/'manual-id')
    check(q['unregistered']==['unknown-chart'])
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path)
    args=a.parse_args()
    out=(args.out or Path.cwd()/('rc14-check-'+uuid.uuid4().hex[:10])).resolve()
    out.mkdir(parents=True,exist_ok=False)
    for test in [graph_tests,surface_tests,track_tests,queue_tests,compare_tests]:
        test(out);print('OK',test.__name__)
    ink_tests();print('OK ink and native sampling')
    pilot_tests();print('OK orientation, abstention, unavailable views and swapped orders')
    guide_tests();print('OK guide spacing, standoff, support, transverse breaks')
    profile_tests();print('OK bounded path, mark retention and unmeasured depth')
    transfer_tests();print('OK mirrored evaluation, order reversal and missing support')
    flat_tests();print('OK 128-pixel overlap, masked support, tile reversal, empty windows')
    recto_tests();print('OK recto depth, orientation, axis projection, missing observations and CT registration')
    family_tests();print('OK chart selection, missing data, order equivariance and equal mixture')
    revisit_tests();print('OK remote starts, supplementary overlap, same-voxel evidence and folds')
    print('Synthetic checks passed.',out)
if __name__=='__main__':main()
