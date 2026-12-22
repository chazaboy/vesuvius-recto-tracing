"""Analytic regressions for the two-chart swap, depth errors and letter registration."""
import sys,hashlib,zlib,tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import sign_access as access,sign_grid as g
import guide_score as score
from sign_trial import np,fit_plane,ensure
from types import SimpleNamespace
from PIL import Image
def planes():
    y,x=np.mgrid[64:193:2,104:153:2].astype(float)
    b=np.stack((x,y,x*0.+100),-1)
    n=np.array([0.,0.,1.])
    h=np.zeros_like(x);gap=h+22.
    u=np.array([[104,128,100],[120,129,103],[136,127,103],[152,128,106.]])
    u[:,-1]=100.+(u[:,0]-104.)/8+u[:,1]-128
    p,ok=fit_plane(b,n,u)
    ensure(ok and np.max(abs(p[20:-20]-((x-104)/8+y-128)[20:-20]))<1.e-6,'Plane solve')
    ensure(not fit_plane(b,n,b[32,::8])[1],'Indeterminate plane')
    f=score.entry(b,n,dict(Zero=h,Plane=h,RC14=h,Wide=gap,Native=h[20:-20]))
    correct=score.bands(b,n,(h,gap),f)
    ensure(correct['full']['methods']['RC14']['strict95']==1,'Continuity')
    ensure(correct['central']['methods']['Native']['target']==24*25,'Native band')
    ensure(correct['outer']['methods']['Wide']['other']==40*25,'Outer band')
    for label in ('full','central'):
        q=score.switch(b,n,(h,gap),f,b+n*22,n,score.entry(b+n*22,n,
            dict(Zero=h,Plane=h,RC14=h,Wide=-gap,Native=-gap[20:-20])),label)
        m=q['methods']
        ensure(q['shared']==q['total'] and m['RC14']['all']['both']==q['shared']and
               m['Native'if label=='central'else'Zero']['all']['always_a'if label=='central'else'both']==q['shared']
               and m['Wide']['common']['reversed']==q['shared'],'Physical coordinate exchange')
    z=h.copy();z[:,2:4]=np.nan
    share=score.bands(b,n,(h,gap),score.entry(b,n,dict(RC14=z,Wide=gap)))
    ensure(share['full']['population']['shared']==64*23,'Missing estimates')
def grid(root):
    y,x=np.mgrid[:64,:68].astype(float)
    xyz=np.stack((2*x+7,2*y+3,101+.1*x-.2*y),-1).astype('f4')
    xyz[20,21]=-1.
    for k,name in enumerate('xyz'):Image.fromarray(xyz[...,k]).save(root/(name+'.tif'))
    access.commit(root/'meta.json',dict(scale=[.5,.5]))
    names=['x.tif','y.tif','z.tif','meta.json']
    doc=dict(grid=list(y.shape),shape=[128,136],files={n:g.sha(root/n)for n in names})
    s=g.surface(root,doc)
    r=g.audit(s)
    ensure(r['normal']<1.e-8 and r['max_abs']<1.e-8,'Chart orientation or origin')
    yx=np.asarray([[68.,34.],[68.5,33.5],[40.,42.],[40.25,42.5],[126.,135.],[-.01,20.]])
    p,n,valid=g.lift(s,yx)
    ensure(valid.tolist()==[True,True,False,False,False,False],'Invalid corners')
    ensure(np.allclose(p[1],[40.5,71.5,101+1.675-6.85])and n[1,-1]>.98,'Transposed axes')
    samples=np.stack([np.ones(3),np.full(3,127.),np.full(3,129.)])
    keys=g.blocks(samples,np.array([[0,0,0],[0,0,1.],[1.,0,0]]))
    ensure({'0/0/0','1/1/1','1/1/0','0/0/1'}<=keys,'Missing boundary corners')
def chunks(root):
    row='PHerc0999'
    idx={};pointers={}
    for z,y,x in np.ndindex(2,2,2):
        name=f'{row}/{z}/{y}/{x}'
        b=bytes([64*z+8*y+x])*128**3
        idx[name]=hashlib.sha256(b).hexdigest()
        p=root/(name.replace('/','-')+'.z')
        p.write_bytes(zlib.compress(b,1))
        pointers[name]=dict(path=p.name,fmt='z')
    access.commit(root/'list.json',pointers)
    data=dict(block_sha=idx,scans={row:dict(shape=[256]*3)})
    local=access.Local(root,data,root/'list.json')
    a=local.cube(row,[0,0,0])
    ensure(a.shape==(256,)*3 and int(a[128,1,128])==65 and int(a[1,128,1])==8,'Wrong chunk order')
    ensure(local.cube(row,[1,0,0])is None,'Invalid edge')
    t=next(iter(pointers))
    (root/pointers[t]['path']).write_bytes(zlib.compress(bytes([17])*128**3))
    try:access.Local(root,data,root/'list.json').block(t)
    except ValueError:pass
    else:raise AssertionError('Unverified local CT')
if __name__=='__main__':
    planes()
    with tempfile.TemporaryDirectory()as td:
        grid(Path(td));chunks(Path(td))
    print('PASS sign coordinates, holes, CT integrity, guide planes, swapped identities and missing rays')
