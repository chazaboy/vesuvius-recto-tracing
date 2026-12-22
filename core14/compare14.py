"""One local review page with many TIFXYZ grids and the same native XY slices."""
from pathlib import Path
from io import BytesIO
import base64,json
import numpy as np
from PIL import Image
import inspect14 as picture
from io14 import ensure,read_mesh,outdir,commit,save,physical,check_points,digest,sha
from mesh_change14 import mask,identity

OFFSETS=(-4,-2,0,2,4)
def png(im):
    buf=BytesIO()
    im.save(buf,format='PNG',compress_level=2)
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')
def window(pairs):
    vals=[t[v]for t,v in pairs if v.any()]
    if not vals:return [0.,255.]
    span=np.percentile(np.concatenate(vals),[.5,99.5]).tolist()
    if span[0]==span[1]:return [max(0.,span[0]-1),min(255.,span[1]+1)]
    return span
def center(grid,v,point):
    """Closest supported vertex. Do not use an unknown current pixel to bridge a hole."""
    best=float('inf');yx=None
    for i in range(0,len(grid),256):
        g=grid[i:i+256]
        u=v[i:i+256]
        if not u.any():continue
        dist=np.where(u,((g-point)**2).sum(-1),np.inf)
        flat=int(dist.argmin())
        if dist.flat[flat]<best:
            best=float(dist.flat[flat])
            y,x=np.unravel_index(flat,u.shape)
            yx=(int(y)+i,int(x))
    return yx,float(best**.5)
def sample_grid(grid,valid,flags,step,yx,size):
    """Continuous row/column chart sampling on complete cells, one nominal voxel per pixel."""
    axis=(np.arange(size)-size//2)/step
    y,x=np.meshgrid(axis+yx[0],axis+yx[1],indexing='ij')
    h,w=valid.shape
    use=(y>=0)&(x>=0)&(y<=h-1)&(x<=w-1)
    i=np.floor(y).astype(int).clip(0,h-2)
    j=np.floor(x).astype(int).clip(0,w-2)
    q=(i,j),(i+1,j),(i,j+1),(i+1,j+1)
    ok=use&np.logical_and.reduce([valid[k]for k in q])
    alert=ok&np.logical_or.reduce([flags[k]for k in q])
    a,b,c,d=[grid[k].astype('f8')for k in q]
    u=(y-i).clip(0,1)[...,None]
    t=(x-j).clip(0,1)[...,None]
    p=(1-u)*((1-t)*a+t*c)+u*((1-t)*b+t*d)
    dy=(1-t)*(b-a)+t*(d-c)
    dx=(1-u)*(c-a)+u*(d-b)
    normal=np.cross(dx,dy)
    length=np.linalg.norm(normal,axis=2)
    n=normal/np.maximum(1.e-9,length[...,None])
    return p,n,ok,ok&(length>1.e-7),alert
def stage(data,source,point,size,vol,pitch,name,unregistered=False):
    grid,v,step,meta=read_mesh(source)
    sid=identity(meta)
    ensure((unregistered and sid is None)or(sid is not None and str(sid)==vol),'Missing or conflicting level-zero volume ID')
    physical(meta,pitch)
    ensure(min(v.shape)>=2 and .25<=step<=128,'Grid needs at least one cell and a usable nominal step')
    marks=mask(source,v)
    yx,dist=center(grid,v,point)
    ensure(dist<size/2.,'No grid vertices near the requested position')
    p,n,ok,normal_ok,flags=sample_grid(grid,v,marks,step,yx,size)
    layers=[picture.sample(data,p+d*n,normal_ok if d else ok)for d in OFFSETS]
    seen=layers[OFFSETS.index(0)][1]
    ensure(seen.any(),'No measured CT on the center layer')
    rgba=np.zeros((*flags.shape,4),'u1')
    rgba[flags&seen]=[253,174,26,136]
    xyz=np.where(seen[...,None],p,np.nan).astype('<f4')
    vertices=base64.b64encode(xyz.tobytes()).decode('ascii')
    # Only use a bounded chart neighborhood for the overlay. Never connect across a hole.
    radius=int(np.ceil(size/step))+2
    i,j=yx
    crop=np.s_[max(0,i-radius):i+radius+1,max(0,j-radius):j+radius+1]
    cut=np.where(v[crop][...,None],grid[crop],np.nan)
    meta=dict(name=name,verified=sid is not None,nominal=step,source=digest(grid),anchor=list(yx),
        distance=dist,rows=list(v.shape),window_start=[max(0,i-radius),max(0,j-radius)],
        measured=[int(m.sum())for _,m in layers],warnings=int((flags&seen).sum()))
    payload=dict(info=meta,flags=png(Image.fromarray(rgba)),coords=vertices)
    return payload,layers,cut
def build(data,meshes,labels,point,dest,volume,size=384,slices=33,interval=4,um=None,unregistered=False):
    from side_by_side import PAGE
    ct,org,cover=data
    point=np.asarray(point,dtype=float)
    ensure(point.shape==(3,)and np.isfinite(point).all(),'Enter absolute XYZ')
    check_points([point],data)
    ensure(1<=len(meshes)<=4 and len(labels)==len(meshes) and len(set(labels))==len(labels),'One to four surfaces with distinct labels')
    ensure(volume and all(isinstance(k,str) and 0<len(k)<=100 and k.strip()for k in [volume,*labels]),'Missing or long names')
    ensure(96<=size<=512 and size%2==0 and 1<=slices<=65 and slices%2==1 and 1<=interval<=32,'Invalid view size or slice request')
    pitch=um
    for f in meshes:
        meta=read_mesh_header(f)
        pitch=physical(meta,pitch)
    if pitch is not None:ensure(np.isfinite(pitch)and pitch>0,'Bad physical spacing')
    entries=[stage(data,f,point,size,volume,pitch,label,unregistered)for f,label in zip(meshes,labels)]
    surfaces=[e[0]for e in entries]
    span=window([pair for _,layers,_ in entries for pair in layers])
    for item,layers,_ in entries:
        item['images']=[png(picture.gray(t,v,span))for t,v in layers]
    z0=int(round(point[2]-org[2]))+int(org[2])
    chosen=[z0+interval*i for i in range(-(slices//2),slices//2+1)if org[2]<=z0+interval*i<org[2]+ct.shape[0]]
    images=[picture.xy_crop(ct,org,[*point[:2],z],size,cover)for z in chosen]
    span_xy=window([(g,v)for g,v,_,_ in images])
    pages=[];evidence=[]
    for z,(g,v,offset,actual)in zip(chosen,images):
        ensure(actual==z,'XY origin error')
        edges=[]
        for item,layers,grid in entries:
            a=picture.section(grid,z)
            xy=a-offset
            extent=np.asarray(g.shape[::-1])
            keep=(xy.max(1)>=-.5).all(1)&(xy.min(1)<extent-.5).all(1)
            xy=xy[keep]
            edges.append(np.round(xy+.5,4).reshape(-1,4).tolist())
        row=dict(z=z,measured=int(v.sum()),origin=offset.tolist(),segments=[len(q)for q in edges],
              pixels=digest(np.where(v,g,0)),support=digest(v))
        evidence.append(row)
        pages.append(dict(edges=edges,img=png(picture.gray(g,v,span_xy)),info=row,
               seen=None if v.all()else base64.b64encode(np.packbits(v,bitorder='little').tobytes()).decode('ascii')))
    info=dict(volume=volume,voxel_size_um=pitch,focus=point.tolist(),size=size,offsets=list(OFFSETS),
       initial=chosen.index(z0),ct_window=span_xy,texture_window=span,
       surfaces=[item['info']for item in surfaces],slices=evidence)
    if hasattr(ct,'verify'):info['ct_access']=ct.verify()
    bundle=dict(meta={k:v for k,v in info.items()if k not in ('ct_access','slices','surfaces')},cards=surfaces,planes=pages)
    body=json.dumps(bundle,allow_nan=False,separators=(',',':'),ensure_ascii=True).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    folder=outdir(dest)
    page=folder/'index.html'
    page.write_text(PAGE.replace('@@DATA@@',body),encoding='utf8')
    info['html']=sha(page)
    save(folder/'comparison.json',info)
    commit(folder,dest)
    return dict(views=len(entries),z=chosen,html=info['html'],unregistered=[v['name']for v in info['surfaces']if not v['verified']])
def read_mesh_header(f):
    from io14 import read
    return read(Path(f)/'meta.json')
def run(data,a):
    return build(data,a.meshes,a.names or [p.name for p in a.meshes],a.xyz,a.out,a.volume,a.size,a.slices,
                 a.interval,a.um,a.allow_unregistered)
