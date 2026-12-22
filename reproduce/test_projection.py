"""Analytic tests for changing UV, missing points, review flags and undo/redo."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent),str(D.parent/'core14'),str(D.parent/'legacy13'),str(D)]
import numpy as np
from PIL import Image
import rc14,project14 as project,mesh_change14 as change,crossed14 as crossing,io14
from io14 import ensure
def denied(fn,why):
    try:fn()
    except ValueError as exc:
        ensure(why in str(exc),'Unexpected error '+str(exc))
    else:raise AssertionError(why)
def fields():
    y,x=np.indices((97,97))
    g=np.stack((x*2+32,y*2+32,np.full_like(y,125)),axis=-1).astype('f4')
    v=np.ones(y.shape,bool)
    w=np.zeros_like(v)
    w[:6]=True
    marks=g[48,36:61:8].copy()
    # A different lattice, shifted a half voxel, with its rows and columns swapped.
    z,b=np.indices((91,95))
    sag=12.*np.exp(-((z-18)**2+(b-44)**2)/135.)
    sag[sag<.1]=0.
    old=np.stack((b*2+34.5,z*2+38.5,125.+sag),axis=-1).transpose(1,0,2).astype('f4')
    old[19:22,9:14]=-1.
    return old,(old>=0.).all(-1),g,v,w,marks
def analytic():
    old,v,g,live,risk,marks=fields()
    side=g[:,48]
    line=crossing.take(g,0,12)
    ensure(line.shape==(12,3)and np.array_equal(line,side[4:93:8]),'Opposing first guide')
    r,detail=crossing.extend(marks,g[48,4:93:8][::-1])
    ensure(len(r)==12 and np.array_equal(r[4:8],marks),'Return orientation')
    r,detail=crossing.extend(marks,g[48,4:93:8]+[0.,0.,9.])
    ensure(len(r)==4 and detail['reason']=='return mismatch','Large second offset')
    updated,flag,report,naive=project.proposals(old,v,g,live,risk,marks)
    ensure(report['changes']>50 and report['new_bad_cells']==0 and
           np.array_equal(updated[~v],old[~v])and (old[44,18,2]-updated[44,18,2])>8.,'Moved or missing positions')
    keep,_,stats=change.project_roi(old,v,g,live,risk,marks)
    ensure(np.array_equal(updated,keep),'ROI mismatch')
    keep,_,info=change.project_roi(old,v,g,live,np.ones_like(live),marks)
    ensure(info['changes']==0 and np.array_equal(keep,old),'Untrusted target')
    keep,_,info=change.project_roi(old,v,g,live,risk,marks+[0.,0.,27.])
    ensure(info['changes']==0 and np.array_equal(keep,old),'Non-overlapping clicks')
    a,r=project.faces(g,live,risk)
    p=np.array([[122.25,112.,130.]])
    axis,d,h,flag=project.project(p,np.concatenate([a,a+[0.,0.,14.]]),np.tile(r,2))
    ensure(not h.any()and flag.all(),'Fold or duplicate intersection')
def roundtrip(d):
    old,v,g,live,risk,marks=fields()
    z=np.arange(256,dtype=float)
    band=np.rint(190*np.exp(-.5*((z-125)/2.75)**2)+25).astype('u1')
    ct=np.broadcast_to(band[:,None,None],(256,)*3)
    obs=(ct,np.zeros(3,'i8'),None)
    checked,_,entry=change.project_roi(old,v,g,live,risk,marks,obs)
    ensure(entry['changes']>15 and entry['checked_ct'],'Supported correction rejected')
    flat=(np.zeros_like(ct),obs[1],None)
    ensure(change.project_roi(old,v,g,live,risk,marks,flat)[2]['changes']==0,'Flat CT accepted')
    missing=(ct,obs[1],np.zeros((2,2,2),bool))
    ensure(change.project_roi(old,v,g,live,risk,marks,missing)[2]['changes']==0,'Missing CT accepted')
    source=d/'old';target=d/'new';out=d/'edit'
    meta=dict(volume='example',coordinates=dict(volume_uuid='example',scale_factor=1.))
    warn=np.zeros_like(v);warn[5:10,82]=True
    io14.write_mesh(source,old,2.,dict(command='test'),um=8.64,flags=warn,source_meta=meta)
    io14.write_mesh(target,g,2.,dict(command='grow',clicks=marks.tolist(),review_mask=io14.digest(risk)),um=8.64,flags=risk,source_meta=meta)
    data=(ct,np.zeros(3,'i8'),None)
    args=SimpleNamespace(mesh=source,proposal=target,out=out,um=None)
    change.run(data,args)
    new=io14.read_mesh(out)[0];new_flags=change.mask(out,v)
    ensure((new_flags&warn).sum()==warn.sum()and new_flags.sum()>warn.sum(),'Source warning disappeared')
    for name,redo,xyz,w in [('undo',False,old,warn),('redo',True,new,new_flags),('undo2',False,old,warn)]:
        f=d/name
        change.reverse(out,f,redo)
        a,b,t,m=io14.read_mesh(f)
        ensure(np.array_equal(a,xyz)and np.array_equal(b,v)and np.array_equal(w,change.mask(f,v))and
               t==2 and change.identity(m)=='example','Lost metadata, XYZ or warnings')
        out=f
    Image.fromarray(np.zeros_like(warn,dtype='u1')).save(out/'check.png')
    denied(lambda:change.reverse(out,d/'bad',True),'mask changed')
    Image.fromarray(np.zeros_like(risk,dtype='u1')).save(target/'check.png')
    denied(lambda:change.run(data,args),'Replacement warnings changed')
def tests():
    analytic()
    with TemporaryDirectory()as folder:roundtrip(Path(folder))
    print('PASS reparameterization, shifted UV, folds, absent cells, reversed guides, flags, undo, redo and tampering')
if __name__=='__main__':tests()
