"""Local-only access for the previously published sign controls. Ink rasters are not used."""
from pathlib import Path
from functools import lru_cache
import os,sys,zlib,json,hashlib,re,itertools
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import sign_grid as g
from sign_grid import np,nd,read,sha,ensure

def encoded(a):return json.dumps(a,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def commit(file,doc):
    if not file.exists():
        file.parent.mkdir(parents=True,exist_ok=True)
        with file.open('xb')as stream:stream.write(encoded(doc))
    ensure(file.read_bytes()==encoded(doc),'Sign record changed '+file.name)
def fingerprint(a):return hashlib.sha256(encoded(a)).hexdigest()
def sources():
    a=read(D/'sign_sources.json')
    ensure(a['sha']==g.REV and len(a['canvases'])==9,'Unexpected HercuLabels revision')
    return a
def compose(root):
    """Regenerate the public location list with the original row order. Only box_yx is read."""
    import duckdb
    d=sources()
    out=[];traces={};registration={}
    with duckdb.connect(':memory:',config={'threads':1,'autoinstall_known_extensions':'false',
                   'allow_unsigned_extensions':'false'})as con:
        con.execute('SET enable_progress_bar=false')
        con.execute('SET preserve_insertion_order=true')
        for i in range(9):
            a=d['canvases'][str(i)]
            k=a['roll'];roll=d['scans'][k]
            meta=root/'store'/a['canvas']/'record.json'
            ensure(sha(meta)==a['metadata'],'Changed canvas')
            h=read(meta)
            ensure(h['scroll']==k and h['canvas_shape']==a['shape'] and
                    abs(roll['pitch']-h.get('voxel_um',h.get('pixel_um',-1.)))<.001,'Misregistered canvas')
            p=root/'store'/a['letters']
            ensure(sha(p)==a['letters_sha'],'Changed published sign locations')
            s=g.surface(root/'store',a)
            registration[str(i)]=g.audit(s)
            for j,(box,)in enumerate(con.execute('select box_yx from read_parquet(?)',[str(p)]).fetchall()):
                item,tr=g.record(s,roll['shape'],i,j,list(map(int,box)))
                out.append(dict(item,roll=k))
                traces[item['uid']]=tr
    links=g.group(out,traces)
    ensure(len(out)==163 and fingerprint(out)==d['sites_digest'],'Changed sign plan or interpolation')
    commit(root/'signs.json',dict(sites=out,association=links,registration=registration))
def plan(root):
    d=sources()
    sites=read(root/'signs.json')['sites']
    ensure(fingerprint(sites)==d['sites_digest'],'Changed sign geometry')
    return d,sites
def ref(root,d,i):
    return g.surface(root/'store',d['canvases'][str(i)])
def keys(k,names):return {k+'/'+t for t in names}
def coords(name):
    ensure(re.fullmatch(r'\d+/\d+/\d+',name),'Malformed block coordinate')
    return np.array(list(map(int,name.split('/'))))
class Local:
    """Validated raw ZYX chunks, either in ct/<roll>/z/y/x or in a private local cache."""
    def __init__(self,root,d,cache=None,extra=None):
        self.root=root
        self.pins={**d['block_sha'],**(extra or {})}
        self.seen=set()
        self.base=cache.parent.resolve()if cache else root.resolve()
        self.pointers=read(cache)if cache else {}
        self.data=d
    def path(self,name):
        if name in self.pointers:
            v=self.pointers[name]
            p=(self.base/v['path']).resolve()
            ensure(p.is_relative_to(self.base)and v['fmt']in ('z','raw'),'Nonlocal block source')
            return p,v['fmt']=='z'
        return self.root/'ct'/name,False
    @lru_cache(maxsize=160)
    def block(self,name):
        h=self.pins.get(name)
        ensure(h,'Block outside acquisition plan')
        p,z=self.path(name)
        ensure(p.stat().st_size<128**3+65536,'CT file size')
        b=p.read_bytes()
        if z:
            dec=zlib.decompressobj()
            b=dec.decompress(b,128**3+1)
            ensure(dec.eof and not dec.unused_data,'Invalid compressed CT')
        ensure(len(b)==128**3 and hashlib.sha256(b).hexdigest()==h,'CT checksum '+name)
        self.seen.add(name)
        return np.frombuffer(b,'u1').reshape((128,)*3)
    def has(self,k,names):
        return all(self.pins.get(k+'/'+n)for n in names)
    def cube(self,k,org):
        org=np.asarray(org)
        shape=np.array(self.data['scans'][k]['shape'])
        if (org<0).any()or (org[::-1]+256>shape).any():return None
        names=g.core(org)
        if not self.has(k,names):return None
        out=np.empty((256,)*3,'u1')
        p=org[::-1]
        count=0
        for name in sorted(names):
            o=coords(name)*128
            a=np.maximum(o,p);b=np.minimum(o+128,p+256)
            sl=lambda t:tuple(slice(i,j) for i,j in zip(a-t,b-t))
            out[sl(p)]=self.block(k+'/'+name)[sl(o)]
            count+=int(np.prod(b-a))
        ensure(count==256**3,'Bad coverage')
        return out
    def volume(self,k,names):
        cells=np.stack([coords(q)for q in names])
        org=cells.min(0);shape=cells.max(0)-org+1
        ensure(np.prod(shape)<=512,'Chart extends beyond local allocation')
        measured=np.zeros(shape,bool)
        ct=np.zeros(shape*128,'u1')
        for key,at in zip(names,cells-org):
            if not self.pins.get(k+'/'+key):continue
            measured[tuple(at)]=True
            ct[tuple(slice(i*128,i*128+128)for i in at)]=self.block(k+'/'+key)
        return ct,org[::-1]*128,measured
def render(store,s,r):
    from survey_local import layers,has_corners
    a=g.scan(s,r['yx'])
    p,n,v,uv=(a[t]for t in ('p','n','v','yx'))
    k=r['roll']
    shape=np.array(store.data['scans'][k]['shape'][::-1])
    v&=((p-12*abs(n)>=0)&(p+12*abs(n)<shape-1)).all(-1)
    ensure(int(v.sum())==r['valid'] and sorted(g.blocks(p[v],n[v]))==r['render'],'Different sampling support')
    if not v.any() or not store.has(k,r['render']):return None
    ct,off,m=store.volume(k,r['render'])
    local=p-off
    for d in range(-12,13,4):
        ensure(has_corners(local[v]+d*n[v],m),'Missing interpolation corner')
    pixels=np.zeros((25,384,384),'u1')
    pixels[:,v]=np.maximum(layers(ct,local[v],n[v]),1)
    lo=np.asarray(r['box'][:2]);hi=np.asarray(r['box'][2:])
    within=((uv>=lo)&(uv<hi)).all(-1)
    interior=nd.distance_transform_edt(np.pad(v,1))[1:-1,1:-1]>24
    inside=within&interior
    return dict(p=local,n=n,v=v,pixels=pixels,offset=off,measured=m,ct=ct,
               inside=inside,within=within,interior=interior)
