"""Source-preserving CT / TIFXYZ adapters for offline review."""
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib,json,uuid
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from inkrefresh.io import Volume
def ensure(ok,message):
    if not ok:raise ValueError(message)
def digest(a):
    x=np.ascontiguousarray(a)
    h=hashlib.sha256(str(x.shape).encode()+x.dtype.str.encode())
    h.update(memoryview(x).cast('B'))
    return h.hexdigest()
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,item):
    with Path(p).open('x',encoding='utf8')as f:json.dump(item,f,allow_nan=False,indent=2)
def outdir(p):
    p=Path(p)
    ensure(not p.exists()and not p.is_symlink(),'Output already exists. Select a fresh destination.')
    p.parent.mkdir(parents=True,exist_ok=True)
    path=p.parent/('.incomplete-'+p.name+'-'+uuid.uuid4().hex[:12])
    path.mkdir()
    return path
def commit(temp,p):
    p=Path(p)
    ensure(not p.exists()and not p.is_symlink(),'Destination changed during processing')
    temp.rename(p)
def read_mesh(root):
    root=Path(root)
    meta=read(root/'meta.json')
    scales=np.asarray(meta['scale'],float)
    ensure(scales.shape==(2,)and np.isfinite(scales).all()and (scales>0).all()and np.allclose(scales,scales[0],rtol=1e-6),'Use equal axis scales')
    spacing=1./float(scales[0])
    files=[]
    for axis in 'xyz':
        with Image.open(root/(axis+'.tif'))as im:
            ensure(im.mode=='F' and im.n_frames==1,'Use one float32 TIFF per coordinate')
            files.append(np.asarray(im,dtype='f4'))
    a=np.stack(files,-1)
    valid=(a>=0).all(-1)
    ensure(np.isfinite(a).all()and (valid|(a==-1).all(-1)).all(),'Missing locations must be (-1,-1,-1)')
    if (root/'mask.tif').exists():
        with Image.open(root/'mask.tif')as im:v=np.asarray(im)>0
        ensure(np.array_equal(valid,v),'The mask and coordinate support disagree. Resolve this before editing.')
    ensure(valid.any(),'Empty input surface')
    return a,valid,spacing,meta
_legacy_meta=ContextVar('source_registration',default=None)
@contextmanager
def preserve_volume(src):
    """Bind volume metadata for the legacy revision writer without changing its scoring source."""
    token=_legacy_meta.set(registration(read(Path(src)/'meta.json')))
    try:yield
    finally:_legacy_meta.reset(token)
def registration(meta):
    """Keep the source volume registration, never copy its UUID or bounding box."""
    result={k:meta[k]for k in ('volume','coordinates')if k in meta}
    c=result.get('coordinates',{})
    ensure(isinstance(c,dict),'Expected a VC3D coordinate mapping')
    ensure(float(c.get('scale_factor',1.))==1.,'Edit level-zero coordinates only')
    if 'volume'in result and 'volume_uuid'in c:
        ensure(str(result['volume'])==str(c['volume_uuid']),'Conflicting volume identifiers')
    return result
def write_mesh(dst,xyz,pitch,report,*,um=None,flags=None,change=None,proof=None,source_meta=None):
    dst=Path(dst)
    x=np.asarray(xyz,dtype='<f4')
    ensure(x.ndim==3 and x.shape[-1]==3 and np.isfinite(pitch)and pitch>0.,'Expected H x W x 3 positions and a positive pitch')
    seen=np.isfinite(x).all(-1)&(x>=0).all(-1)
    ensure(seen.any(),'No supported surface')
    ensure((seen|(x==-1).all(-1)|np.isnan(x).all(-1)).all(),'Malformed or nonfinite XYZ')
    a=np.where(seen[...,None],x,-1.).astype('f4')
    if flags is not None:ensure(flags.shape==seen.shape and flags.dtype==bool,'Unregistered warning grid')
    meta=dict(format='tifxyz',type='seg',uuid=dst.stem,scale=[1./pitch]*2,bbox=[a[seen].min(0).tolist(),a[seen].max(0).tolist()])
    if source_meta is None:source_meta=_legacy_meta.get()
    if source_meta is not None:meta.update(registration(source_meta))
    if um is not None:
        ensure(np.isfinite(um)and um>0.,'Bad physical pitch')
        meta['voxel_size_um']=float(um)
    temp=outdir(dst)
    for j,axis in enumerate('xyz'):Image.fromarray(a[...,j]).save(temp/(axis+'.tif'),compression='raw')
    save(temp/'meta.json',meta)
    rec=dict(report,shape=list(a.shape),positions=int(seen.sum()),mesh_hash=digest(a),spacing=pitch)
    if flags is not None:
        rec['warnings']=int((flags&seen).sum())
        Image.fromarray((flags&seen).astype('u1')*255).save(temp/'check.png')
    if change is not None:
        np.savez(temp/'change.npz',**change)
        rec['patch_hash']=sha(temp/'change.npz')
        rec['meta_hash']=sha(temp/'meta.json')
    if proof is not None:
        proof(temp,a,seen)
    save(temp/'rc14.json',rec)
    original=read_mesh(temp)
    ensure(np.array_equal(original[0],a)and abs(original[2]-pitch)<1e-6,'Failed independent mesh readback')
    commit(temp,dst)
    return rec
def block_volume(source):
    """A local, caller-generated index for sparse uncompressed 128^3 scan blocks."""
    from concurrent.futures import ThreadPoolExecutor
    meta=read(source)
    ensure(isinstance(meta,dict) and meta.get('format')=='uint8-zyx-128','Unknown scan block format')
    rows=meta['blocks']
    ensure(isinstance(rows,list)and 0<len(rows)<=8192,'Limit the scan region before loading')
    cells=np.asarray([r['zyx']for r in rows])
    ensure(cells.shape==(len(rows),3)and cells.dtype.kind=='i'and cells.min()>=0 and cells.max()<2**20,'Invalid ZYX chunk coordinates')
    ensure(len(np.unique(cells,axis=0))==len(rows),'Duplicate CT block')
    lo=cells.min(0)
    shape=cells.max(0)+1-lo
    ensure(np.prod(shape)<=8192,'Requested CT crop spans more than 16 GiB')
    valid=np.zeros(shape,bool)
    ct=np.zeros(shape*128,np.uint8)
    def copy_one(x):
        row=rows[x];p=source.parent/row['file']
        ensure(not p.as_posix().startswith('//')and p.stat().st_size==128**3,'Expected a local raw 128 cubed tile')
        data=p.read_bytes()
        ensure(hashlib.sha256(data).hexdigest()==row['sha256'],'A CT block does not match the supplied digest')
        z,y,x=(cells[x]-lo)*128
        ct[z:z+128,y:y+128,x:x+128]=np.frombuffer(data,np.uint8).reshape((128,)*3)
        valid[z//128,y//128,x//128]=True
    with ThreadPoolExecutor(max_workers=3)as pool:list(pool.map(copy_one,range(len(rows))))
    return ct,lo[::-1]*128,valid
def ct_input(path,origin=None,bounds=None,cache_mib=None):
    p=Path(path)
    cover=None
    if p.suffix.lower()=='.json'and p.is_file():
        ensure(bounds is None and origin is None,'The CT block index fixes the origin and bounds')
        if cache_mib is not None:
            from sparse14 import BlockVolume
            meta=read(p)
            ensure(meta.get('format')=='uint8-zyx-128'and 0<len(meta['blocks'])<=200000,'Invalid sparse CT metadata')
            ct=BlockVolume(p,meta['blocks'],cache_mib)
            return ct,ct.org,ct.cover
        return block_volume(p)
    ensure(cache_mib is None,'Use --cache-mib with a measured block JSON index')
    if p.is_dir():
        ensure(bounds is not None and origin is None,'Specify --bounds X0 Y0 Z0 X1 Y1 Z1 for a native Zarr level')
        lo,hi=np.asarray(bounds[:3],dtype='i8'),np.asarray(bounds[3:],dtype='i8')
        ensure((hi>lo).all(),'Check increasing crop bounds')
        vol=Volume(p)
        ct,valid=vol.read_zyx(lo[::-1],hi[::-1]);vol.verify()
        ensure(valid.all(),'Requested Zarr crop includes absent chunks. Narrow it to the measured data.')
        org=lo
    else:
        ensure(bounds is None,'Use bounds only with a Zarr array')
        if p.suffix.lower()=='.npz':
            with np.load(p,allow_pickle=False)as z:
                ct=z['ct']
                cover=z['support']if 'support'in z else None
                if 'origin'in z:
                    if origin is not None:ensure(np.array_equal(origin,z['origin']),'File and command origins differ')
                    origin=z['origin']
        else:ct=np.load(p,allow_pickle=False,mmap_mode='r')
        ensure(origin is not None,'Specify global level-0 --origin X Y Z, or include it in the NPZ')
        org=np.asarray(origin)
    ensure(ct.dtype==np.uint8 and ct.ndim==3 and min(ct.shape)>1,'Expected a native ZYX uint8 volume')
    ensure(org.shape==(3,)and org.dtype.kind in 'iu'and(org>=0).all(),'Expected three nonnegative level-0 origin indices')
    if cover is not None:
        ensure(cover.dtype==bool and cover.shape==tuple((np.array(ct.shape)+127)//128),'Need one boolean per 128 cubed tile, ZYX from crop origin')
        ensure(cover.any(),'Empty CT volume')
    return ct,org.astype('i8'),cover
def check_points(points,data,margin=0):
    ct,org,cover=data
    xyz=np.asarray(points,dtype=float)-org
    ensure(xyz.ndim==2 and xyz.shape[1]==3 and np.isfinite(xyz).all(),'Use ordered XYZ positions')
    lo=np.floor(xyz-margin).astype(int)[:,::-1]
    hi=np.floor(xyz+margin).astype(int)[:,::-1]+1
    ensure((lo>=0).all()and(hi<ct.shape).all(),'Guide or required margin outside the CT crop')
    if cover is not None:
        for a,b in zip(lo//128,hi//128):
            ensure(cover[tuple(slice(i,j+1)for i,j in zip(a,b))].all(),'Missing CT near a guide point')
    return xyz
def physical(meta,value):
    source=meta.get('voxel_size_um')
    if value is not None and source is not None:ensure(abs(float(value)-float(source))<.001,'Mesh and CT voxel sizes disagree')
    return float(source)if value is None and source is not None else value
