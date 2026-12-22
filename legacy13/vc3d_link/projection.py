"""Incremental UV to Zarr, rebuilding every contributor to a changed chunk."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gzip,hashlib,math
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from inkrefresh.core import crop,dependencies
from inkrefresh.io import digest,need
from .overlay import SIDE,_json,write_overlay


def _block(parts):
    block=np.zeros(SIDE**3,'u1')
    for flat,value in parts:
        np.maximum.at(block,flat,value)
    return gzip.compress(block,compresslevel=1,mtime=0),int(np.count_nonzero(block)),block


class Projection:
    """One unshared writer for each link. New volume IDs and paths on every call.

    Cache the pixel-to-block addresses, compressed bytes and small value
    vectors, not references to mutable files. Collisions are reduced from
    all current contributors. Last output values are never subtracted.
    """
    def __init__(self,workers=4):
        need(type(workers)is int and 1<=workers<=12,'Invalid worker count')
        self.workers=workers
        self.frame=None
        self.blocks={}
        self.groups={}
        self.stats={}

    def write(self,path,grid,view,scores,valid,source_meta,uid):
        if view.offset!=0:
            self.stats={'fallback':True}
            return write_overlay(path,grid,view,scores,valid,source_meta,uid)
        path=Path(path)
        need(path.suffix.lower()=='.zarr' and not path.exists(),'Choose a new .zarr path')
        need(isinstance(uid,str) and uid.strip() and uid!=source_meta.get('uuid'),'Expected a distinct name')
        shape=[source_meta[k] for k in ('slices','height','width')]
        pitch=float(source_meta['voxelsize'])
        need(math.isfinite(pitch) and pitch>0 and all(type(n)is int and 0<n<2**31 for n in shape),
             'Invalid CT metadata')
        scores,valid=np.asarray(scores),np.asarray(valid)
        need(scores.shape==valid.shape==(view.height,view.width) and valid.dtype==bool and
             scores.dtype.kind in 'fiub','Invalid display grid')
        sc=scores[valid]
        need(np.isfinite(sc).all() and (sc>=0).all() and (sc<=1).all(),'Invalid probability')
        quant=np.zeros(valid.shape,'u1')
        quant[valid]=np.rint(sc.astype('f8')*255).astype('u1')
        frame=(tuple(shape),grid.shape,source_meta.get('uuid'),view)
        first=frame!=self.frame
        g,left,top=crop(grid,view)
        if first:
            dirty=np.ones_like(valid)
            groups={};prior={}
        else:
            dirty=dependencies(view,np.any(g!=self.grid,axis=2),left,top)|(valid!=self.mask)
            groups=self.groups.copy()
            prior=self.blocks
        # Group by native UV blocks. Reuse sorted addresses across ink changes.
        dims=(np.array(shape)+SIDE-1)//SIDE
        need(math.prod(int(k)for k in dims)<2**63,'CT address overflow')
        planes=[np.ascontiguousarray(a)for a in g.transpose(2,0,1)[::-1]]
        holes=g[...,0]==0
        check=holes.any()
        geo=0
        changed=set()
        for y in range(0,valid.shape[0],128):
            for x in range(0,valid.shape[1],128):
                box=np.s_[y:y+128,x:x+128]
                group=(y,x)
                rebuild=first or dirty[box].any()
                values=quant[box]
                if not rebuild and np.array_equal(values,self.quant[box]):continue
                old=groups.get(group,{})
                if rebuild:
                    local={}
                    j,i=np.nonzero(valid[box])
                    geo+=len(j)
                    if len(j):
                        uv=np.array(((j+y+view.y)/view.step-top,(i+x+view.x)/view.step-left))
                        if check:need(not map_coordinates(holes,uv,order=1,output='f8',prefilter=False).any(),
                                      'Invalid measurement under a score')
                        q=np.floor(np.array([map_coordinates(a,uv,order=1,prefilter=False) for a in planes])+.5)
                        need(np.isfinite(q).all() and (q>=0).all() and (q<np.asarray(shape)[:,None]).all(),
                            'Invalid CT position')
                        q=q.astype('i8')
                        keys=np.ravel_multi_index(q//SIDE,tuple(dims))
                        order=np.argsort(keys,kind='stable');keys=keys[order]
                        ids=np.ravel_multi_index((j,i),values.shape)[order].astype('i4')
                        ix=np.ravel_multi_index(q%SIDE,(SIDE,)*3)[order].astype('i4')
                        jumps=np.flatnonzero(np.diff(keys))+1
                        for a,b in zip(np.r_[0,jumps],np.r_[jumps,len(keys)]):
                            local[int(keys[a])]=(ids[a:b],ix[a:b],None)
                    changed.update(set(old)-set(local))
                else:local=old.copy()
                pixels=values.ravel()
                for key,(indices,addr,_) in local.items():
                    v=pixels[indices]
                    if key not in old or not np.array_equal(v,old[key][2]) or (rebuild and
                            not np.array_equal(addr,old[key][1])):
                        changed.add(key)
                    local[key]=(indices,addr,v)
                groups[group]=local
        current=defaultdict(list)
        for group in groups.values():
            for key,(_,addr,v)in group.items():
                if v.any():current[key].append((addr,v))
        update=[k for k in current if k not in prior or k in changed]
        # SHA-256 concatenation is part of the file format. Retain the raw
        # sparse contributor list. Unchanged compressed bytes are reusable.
        path.mkdir()
        base=path/'0';base.mkdir()
        _json(path/'.zgroup',{'zarr_format':2})
        _json(base/'.zarray',dict(zarr_format=2,shape=shape,chunks=[SIDE]*3,dtype='|u1',fill_value=0,
                order='C',filters=None,dimension_separator='/',compressor=dict(id='gzip',level=1)))
        keys=sorted(current)
        staged={};checksum=hashlib.sha256()
        voxels=stored=0
        def encode(k):
            name='/'.join(map(str,np.unravel_index(k,tuple(dims))))
            if k not in prior or k in changed:
                raw,count,block=_block(current[k])
            else:
                raw,count=prior[k]
                block=gzip.decompress(raw)
            dest=base/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb')as out:out.write(raw)
            return k,raw,count,name,block
        with ThreadPoolExecutor(max_workers=self.workers)as pool:
            for j in range(0,len(keys),self.workers*2):
                for k,raw,count,name,block in pool.map(encode,keys[j:j+self.workers*2]):
                    staged[k]=(raw,count)
                    voxels+=count;stored+=len(raw)
                    checksum.update(name.encode('ascii')+b'\n')
                    checksum.update(block)
        pixels=int(np.count_nonzero(quant))
        report=dict(uuid=uid,source_uuid=source_meta.get('uuid'),view=asdict(view),shape_zyx=shape,
                    blocks=len(keys),voxels=voxels,valid_pixels=int(valid.sum()),positive_pixels=pixels,
                    collisions=pixels-voxels,chunk_bytes=stored,score_sha256=digest(scores.tobytes()),
                    mask_sha256=digest(valid.tobytes()),chunks_sha256=checksum.hexdigest(),
                    projection='central plane, nearest voxel, max on collision, round(255 * score)')
        _json(path/'projection.json',report)
        _json(path/'meta.json',dict(type='vol',format='zarr',name=uid,uuid=uid,width=shape[2],height=shape[1],
                                   slices=shape[0],voxelsize=pitch,min=0.,max=255.))
        self.stats=dict(projected=geo,rebuilt=len(update),reused=len(keys)-len(update),
                        retired=len(set(prior)-set(keys)),payload=stored)
        self.groups,self.blocks,self.frame,self.grid,self.mask,self.quant=groups,staged,frame,g,valid.copy(),quant
        return dict(report,path=str(path))


def verify_volume(volume,workers=4):
    """Re-hash every observed source, including evicted chunks."""
    need(digest((volume.root/'.zarray').read_bytes())==volume.signature,'Changed CT metadata')
    def verify(item):
        k,h=item
        need(digest((volume.root/k).read_bytes())==h,'Changed CT chunk: '+k)
    with ThreadPoolExecutor(max_workers=workers)as pool:
        for _ in pool.map(verify,volume.seen.items()):pass
