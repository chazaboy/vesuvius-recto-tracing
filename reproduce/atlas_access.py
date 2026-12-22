"""Materialize a full repeated experiment or one demonstration from the corrected ATLAS.
Never fetch competing coordinates during primary preparation. No network without --fetch.
"""
from pathlib import Path
import hashlib,sys,json,re,itertools,zlib,threading,argparse,os,shutil,time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
D=Path(__file__).resolve().parent
store=threading.local()
ATLAS='https://dl.ash2txt.org/datasets/surfaces/ATLAS-15k_surfaces_cleaned/'
BUCKET='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
FILES=('meta.json','x.tif','y.tif','z.tif','mask.tif')
def digest(raw):return hashlib.sha256(raw).hexdigest()
def sha(p):return digest(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def check(cond,msg):
    if not cond:raise ValueError(msg)
def save(p,obj):
    s=(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb')as f:f.write(s)
    check(p.read_bytes()==s,'Existing file changed')
def catalog():
    p=D/'atlas_sites.json'
    check(sha(p)=='770a61d21aab7de7df242bf0afe209ac7b45000915e80c76409dc9d3d653f8b2','Unexpected ATLAS index')
    doc=read(p)
    for k,rows in doc['sites'].items():
        for r in rows:
            check(r['roll']==k and re.fullmatch(r'PHerc\d{4}[AB]?',k),'Object identifier')
            check(re.fullmatch(r'\d{14}-[0-9.]+um-[0-9.]+m-\d+keV-masked',r['scan']),'Expected scan descriptor')
    return doc
def load(p,h,ct=False):
    raw=p.read_bytes()
    if ct:
        inf=zlib.decompressobj()
        raw=inf.decompress(raw,128**3+1)
        check(inf.eof and not inf.unused_data and len(raw)==128**3,'Invalid CT block')
    check(digest(raw)==h,'Changed '+str(p))
    return raw
def ensure_asset(root,url,p,h,fetch,ct=False):
    check(p.resolve().is_relative_to(root.resolve()),'Unsafe output')
    if not p.is_file()and fetch:
        import requests
        if not hasattr(store,'conn'):store.conn=requests.Session()
        check(shutil.disk_usage(root).free>=1024**3,'Keep free space for outputs')
        for trial in range(4):
            try:
                with store.conn.get(url,timeout=(12,40),stream=True,headers={'Accept-Encoding':'identity'})as res:
                    res.raise_for_status()
                    check(res.url==url,'Unexpected redirect')
                    raw=res.raw.read(2**21+1,decode_content=True)
                check(len(raw)<=2**21 and digest(raw)==h,'Changed remote asset')
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb')as f:f.write(zlib.compress(raw,1)if ct else raw)
                break
            except requests.RequestException:
                if trial==3:raise
                time.sleep(2**trial)
    return load(p,h,ct)
def grid(root,r):
    k=r['key'];directory=root/'surfaces'/k
    check(re.fullmatch(r['roll']+r'-x\d+-y\d+-z\d+',k),'Bad surface key')
    for f in FILES:check(sha(directory/f)==r['primary'][f],'Changed '+f)
    meta=read(directory/'meta.json')
    check(meta['uuid']==k and meta['scroll']==r['roll']and meta['surface_side']=='recto'
          and meta['scan']==r['scan'] and meta['grid_step_vx']==2 and meta['voxel_size_um']==r['pitch'],'Wrong surface')
    xyz=np.stack([np.array(Image.open(directory/(f+'.tif')))for f in 'xyz'],-1)
    valid=np.asarray(Image.open(directory/'mask.tif'))>0
    check(xyz.dtype==np.float32 and np.array_equal(valid,(xyz>0).all(-1)),'Unexpected support')
    return xyz,valid
def marks(root,r):
    g,v=grid(root,r)
    y,x=np.array(v.shape)//2
    start=np.rint(g[y,x]).astype(int)
    lines=[]
    for axis,t in itertools.product((0,1),(0,-16,16)):
        d=np.arange(-12,13,8)
        ij=(y+t,x+d)if axis==0 else(y+d,x+t)
        check(v[ij].all(),'Missing guide')
        lines.append(g[ij].tolist())
    return dict(id=r['id'],roll=r['roll'],origin=(start-128).tolist(),marks=lines,
                blocks={k:r['blocks'][k]for k in r['core']})
def block(root,r,key,fetch=False):
    k=r['roll']
    check(re.fullmatch(r'\d+/\d+/\d+',key)and key in r['blocks'],'Unexpected block')
    url=BUCKET+k+'/volumes/'+r['scan']+'.zarr/0/'+key
    return ensure_asset(root,url,root/'ct'/k/(key.replace('/','-')+'.z'),r['blocks'][key],fetch,True)
def materialize(a):
    doc=catalog()
    secondary=a.phase=='second'
    if secondary:
        check(a.seal and a.seal.is_file()and a.site is None,'Provide the complete sealed.json from the tracing phase')
        seal=read(a.seal)
        check(len(seal['traces'])==54 and sha(a.seal.parent/'config.json')==seal['config'],'Incomplete results')
        refs=read(D/'atlas_second.json')
    a.root.mkdir(exist_ok=True,parents=True)
    full={};items={}
    with ThreadPoolExecutor(max_workers=4)as ex:
        for k,rows in doc['sites'].items():
            full[k]=[]
            for r in rows:
                if a.site is not None and a.site!=r['id']:continue
                n=str(r['id'])
                rec=dict(name=r['key'],hashes=r['primary'])
                use=refs[n]if secondary else rec
                key=use['name']
                check(re.fullmatch(k+r'-x\d+-y\d+-z\d+',key),'Unexpected chart')
                def file(name):
                    url=ATLAS+'/'.join((k,r['scan'],key,name))
                    ensure_asset(a.root,url,a.root/'surfaces'/key/name,use['hashes'][name],a.fetch)
                list(ex.map(file,FILES))
                if not secondary:
                    def check_tile(b):block(a.root,r,b,a.fetch)
                    list(ex.map(check_tile,r['blocks']))
                    full[k].append(marks(a.root,r))
                else:items[n]=dict(a=rec,b=use)
                print(n,k,len(r['blocks']),flush=True)
    if secondary:save(a.root/'reference.json',dict(sites=items,predictions=sha(a.seal)))
    elif a.site is None:
        save(a.root/'crops.json',full)
        check(sha(a.root/'crops.json')==doc['inputs'],'Different CT or guide input')
    else:check(sum(map(len,full.values()))==1,'Choose --site 0 through 53')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['primary','second'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--site',type=int)
    p.add_argument('--seal',type=Path)
    materialize(p.parse_args())
