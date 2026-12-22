"""Surface reconstruction from separate marks in a local native-resolution volume."""
from pathlib import Path
from time import perf_counter
from itertools import product
import csv,sys
import numpy as np
from io14 import ensure,outdir,commit,read,save,sha,check_points,digest,read_mesh
from inspect14 import snapshot
def points(file,choice=None):
    """Absolute level-zero XYZ only. A VC3D collection is one input surface."""
    file=Path(file)
    if file.suffix.lower()=='.csv':
        with file.open('r',encoding='utf-8-sig',newline='')as stream:
            reader=csv.reader(stream)
            keys=[s.strip().lower()for s in next(reader,[])]
            ensure(all(keys.count(k)==1 for k in 'xyz'),'Require unique X,Y,Z column names')
            data=[]
            for line in reader:
                if not line:continue
                ensure(len(line)==len(keys),'Inconsistent CSV columns')
                data.append([float(line[keys.index(k)])for k in 'xyz'])
    else:data=read(file)
    if isinstance(data,dict)and 'collections'in data:
        ensure(data.get('vc_pointcollections_json_version')=='1'and isinstance(data['collections'],dict),'Need VC3D point collections version 1')
        groups=[r for k,r in data['collections'].items()if isinstance(r,dict)and
                (choice is None or choice in (k,r.get('name'),r.get('uuid')))]
        ensure(len(groups)==1,'Use --collection to select exactly one point collection by ID, name or UUID')
        items=groups[0].get('points')
        ensure(isinstance(items,dict)and all(k.isascii()and k.isdigit()for k in items),'Expected numeric point IDs')
        ensure(all(isinstance(t,dict)and 'p'in t for t in items.values()),'Incomplete point record')
        data=[items[k]['p']for k in sorted(items,key=int)]
    else:
        ensure(choice is None,'Use --collection only with VC3D point collections')
        if isinstance(data,dict):data=data['marks']
    a=np.asarray(data)
    ensure(a.dtype.kind in 'iuf'and a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=256,
           'Supply 1 to 256 absolute XYZ points on one sheet')
    ensure(np.isfinite(a).all()and np.min(a)>=0 and len(np.unique(a,axis=0))==len(a),'Missing, negative or repeated marks')
    return a.astype(float)

def blocks(mods,data,marks,margin):
    volume,origin,mask=data
    ensure(16<=margin<=512 and min(volume.shape)>=256,'Use at least a 256-cube with a 16 to 512 voxel margin')
    here=check_points(marks,data,margin=12)
    start,num=mods.ink_tie.cover(np.asarray(volume.shape[::-1]),here,margin)
    size=(num-1)*192+256
    ensure(num.prod()<=40 and max(size)<=1536,'Work on a smaller region with up to 40 tiles and at most 1536 voxels per axis')
    cubes=[];origins=[]
    for idx in product(*(range(i)for i in num[::-1])):
        lo=start[::-1]+np.array(idx)*192
        hi=lo+256
        if mask is not None:
            mm=tuple(slice(i//128,(j-1)//128+1)for i,j in zip(lo,hi))
            ensure(mask[mm].all(),'A requested CT tile contains unmeasured data')
        cube=volume[tuple(slice(i,j)for i,j in zip(lo,hi))]
        ensure(cube.shape==(256,)*3 and cube.dtype==np.uint8,'Missing native CT')
        cubes.append(np.ascontiguousarray(cube))
        origins.append(origin[::-1]+lo)
    return np.asarray(origins),cubes
def command(data,a,device):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reproduce'))
    import panel6_clock as solver
    from types import SimpleNamespace
    start=perf_counter()
    ensure(a.volume.strip()and a.volume==a.volume.strip()and len(a.volume)<=256,'Specify the scale-one VC3D volume ID')
    ensure(a.um is None or (np.isfinite(a.um)and a.um>0),'Check voxel size')
    solver.vx.initialize()
    mods=solver.data.module(a.layers)
    marks=points(a.marks,a.collection)
    origins,cubes=blocks(mods,data,marks,a.margin)
    arm={'full':'RC14','half':'Half','off':'slope'}[a.profile]
    previous={}
    def apply(mod,obj,vol,p,g,kind):
        previous['mesh']=g.copy()
        return adjust(mod,obj,vol,p,g,kind)
    adjust,meta=solver.extension(SimpleNamespace(device=device))if arm!='slope'else(None,{})
    obj,mesh,info=solver.solve(mods,apply,origins,cubes,marks[:,::-1],arm,a.jobs)
    folder=outdir(a.out)
    before=None
    if 'mesh'in previous:
        mods.ink_span.export(folder/'slope.tifxyz',previous['mesh'],obj.base,a.volume)
        before,seen,pitch,_=read_mesh(folder/'slope.tifxyz')
        ensure(pitch==2 and np.allclose(before[seen],(previous['mesh'][seen]+obj.base)[:,::-1],atol=.003,rtol=0),
               'Source mesh readback failed')
    if a.weights is not None:
        v4=solver.vx.engine(a.weights,device)
        ink,valid,ct=solver.render(mods,obj,mesh,cubes,v4)
        solver.write(mods,folder,a.volume,obj,mesh,ink,valid,ct)
    else:
        mods.ink_span.export(folder/'sheet.tifxyz',mesh,obj.base,a.volume)
        save(folder/'frame.json',dict(base=obj.base.tolist(),center=obj.center.tolist(),ax=obj.ax.tolist(),
                                  shift=obj.shift.tolist(),volume=a.volume))
    xyz,seen,pitch,meta_out=read_mesh(folder/'sheet.tifxyz')
    ensure(pitch==2 and meta_out.get('volume')==a.volume and np.array_equal(seen,np.isfinite(mesh).all(-1))
           and np.allclose(xyz[seen],(mesh[seen]+obj.base)[:,::-1],atol=.003,rtol=0),'Mesh readback failed')
    center=marks[np.argmin(np.linalg.norm(marks-marks.mean(0),axis=1))]
    snapshot(data,center,marks=marks,previous=before)(folder,xyz,seen)
    rec=dict(command='scatter',volume=a.volume,marks=marks.tolist(),source=mods.version,
             profile=a.profile,correction=meta.get(arm),origins_zyx=origins.tolist(),
             tiles=[digest(c)for c in cubes],mesh=info,device=device,pitch=pitch,voxel_um=a.um,
             reader=mods.ink_reread.DIGEST if a.weights else None,
             files=solver.fingerprints(folder),seconds=perf_counter()-start)
    save(folder/'receipt.json',rec)
    commit(folder,a.out)
    return rec
