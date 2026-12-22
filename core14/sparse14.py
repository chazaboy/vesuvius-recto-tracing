"""Bounded memory access to registered native uncompressed CT blocks."""
from pathlib import Path
from collections import OrderedDict
import itertools,hashlib
import numpy as np
from scipy import ndimage as nd

class BlockVolume:
    ndim=3
    dtype=np.dtype('u1')
    def __init__(self,source,records,cache_mib=512):
        if not 4<=cache_mib<=4096:raise ValueError('Cache outside the supported range')
        self.limit=cache_mib//2
        self.cache=OrderedDict()
        self.index={};self.seen={}
        self.loads=0
        cells=np.asarray([r['zyx']for r in records])
        if cells.shape!=(len(records),3)or cells.dtype.kind!='i'or cells.min()<0 or cells.max()>2**20:raise ValueError('Invalid block coordinates')
        lo=cells.min(0);shape=cells.max(0)-lo+1
        if int(np.prod(shape))>8_000_000:raise ValueError('Limit the requested region')
        self.org=lo[::-1]*128
        self.shape=tuple(map(int,shape*128))
        self.cover=np.zeros(shape,bool)
        for cell,rec in zip(cells-lo,records):
            key=tuple(cell.tolist());path=Path(source).parent/rec['file']
            if key in self.index or path.as_posix().startswith('//'):raise ValueError('Duplicate or nonlocal block')
            self.index[key]=(path,rec['sha256'])
            self.cover[key]=True
    def __len__(self):return self.shape[0]
    def block(self,key):
        entry=self.index.get(key)
        if entry is None:return None
        path,signature=entry
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if path.stat().st_size!=128**3:raise OSError('CT block size changed')
        buf=path.read_bytes()
        if hashlib.sha256(buf).hexdigest()!=signature:raise OSError('Raw CT signature mismatch for '+path.name)
        self.loads+=1
        self.seen[key]=signature
        slab=np.frombuffer(buf,'u1').reshape(128,128,128)
        if len(self.cache)>=self.limit:self.cache.popitem(last=False)
        self.cache[key]=slab
        return slab
    def verify(self):
        for k,h in self.seen.items():
            p=self.index[k][0]
            with p.open('rb')as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=h:raise OSError('A CT source changed while reading')
        return dict(used=len(self.seen),blocks=len(self.index),loads=self.loads,cache_mib=self.limit*2)
    def __getitem__(self,ix):
        if len(ix)!=3:raise IndexError('Three ZYX axes required')
        squeezed=tuple(i for i,v in enumerate(ix)if isinstance(v,(int,np.integer)))
        bounds=[]
        for i,(sel,n)in enumerate(zip(ix,self.shape)):
            if i in squeezed:
                k=int(sel)
                if k<0 or k>=n:raise IndexError('Outside CT')
                bounds.append((k,k+1))
            else:
                if not isinstance(sel,slice)or sel.step not in (None,1):raise IndexError('Use a contiguous crop')
                bounds.append(sel.indices(n)[:2])
        shape=tuple(max(0,b-a)for a,b in bounds)
        if np.prod(shape)>512*1024**2:raise MemoryError('Read a smaller local volume')
        out=np.zeros(shape,'u1')
        for key in itertools.product(*(range(l//128,(r+127)//128)for l,r in bounds)):
            buf=self.block(key)
            if buf is None:continue
            src=[];dst=[]
            for j,(l,r)in zip(key,bounds):
                s=j*128
                a=max(s,l);b=min(s+128,r)
                src.append(slice(a-s,b-s));dst.append(slice(a-l,b-l))
            out[tuple(dst)]=buf[tuple(src)]
        return np.squeeze(out,axis=squeezed)
    def samples(self,zyx,output='f8'):
        """Match scipy order=1, constant exterior, no prefilter. The caller applies CT support."""
        coords=np.asarray(zyx)
        if coords.shape[0]!=3 or not np.isfinite(coords).all():raise ValueError('Expected finite ZYX coordinate planes')
        points=coords.reshape(3,-1)
        result=np.zeros(points.shape[1],output)
        keep=(points>=0).all(0)&(points<=(np.asarray(self.shape)-1)[:,None]).all(0)
        ids=np.flatnonzero(keep)
        if ids.size:
            tile=np.ravel_multi_index(tuple((points[:,ids]//128).astype('i8')),self.cover.shape)
            order=np.argsort(tile,kind='stable')
            keys=tile[order]
            breaks=np.r_[0,1+np.flatnonzero(keys[1:]!=keys[:-1]),len(keys)]
            for l,r in zip(breaks,breaks[1:]):
                indices=ids[order[l:r]]
                pts=points[:,indices]
                a=pts.min(1).astype('i8')
                b=np.minimum(pts.max(1).astype('i8')+2,self.shape)
                box=self[tuple(slice(i,j)for i,j in zip(a,b))]
                result[indices]=nd.map_coordinates(box,pts-a[:,None],order=1,output=output,prefilter=False)
        return result.reshape(coords.shape[1:])
    def __array__(self,*args,**kwargs):
        raise ValueError('Sparse source requires explicit local sampling')
