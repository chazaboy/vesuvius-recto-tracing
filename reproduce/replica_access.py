"""Regenerate four-mark input sets. Request comparison meshes only after both seals."""
from pathlib import Path
import argparse,sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import atlas_access as src
from atlas_access import D,sha,read,save,check,ThreadPoolExecutor
def index():
    f=D/'replication_sites.json'
    check(sha(f)=='37e4f1583b5b8c9fe97b6f305735b8a58378728e1f41932ed1ab4092cd32de7d','Registration changed')
    doc=read(f)
    for name,sites in doc['sites'].items():
        for row in sites:
            check(name==row['roll']and re.fullmatch(r'PHerc\d{4}[AB]?',name)
                  and re.fullmatch(r'\d{14}-[0-9.]+um-[0-9.]+m-\d+keV-masked',row['scan']),'Bad scan')
    return doc
def generate(a):
    doc=index()
    after=a.phase=='second'
    if after:
        g=a.root/'geometry'
        r=a.root/'edits'
        one,two=read(g/'sealed.json'),read(r/'sealed.json')
        check(len(one['traces'])==99 and sha(g/'config.json')==one['config']and len(two['objects'])==9
              and sha(r/'config.json')==two['config']and read(r/'config.json')['geometry']==sha(g/'sealed.json'),
              'First complete the paired tracing and revision trials')
        refs=read(D/'replication_second.json')
    a.root.mkdir(exist_ok=True,parents=True)
    full={};items={}
    with ThreadPoolExecutor(4)as pool:
        for k,rows in doc['sites'].items():
            full[k]=[]
            for row in rows:
                n=str(row['id'])
                rec=dict(name=row['key'],hashes=row['primary'])
                use=refs[n]if after else rec
                key=use['name']
                check(re.fullmatch(k+r'-x\d+-y\d+-z\d+',key)and set(use['hashes'])==set(src.FILES),'Unexpected chart')
                def get_file(name):
                    url=src.ATLAS+'/'.join((k,row['scan'],key,name))
                    src.ensure_asset(a.root,url,a.root/'surfaces'/key/name,use['hashes'][name],a.fetch)
                list(pool.map(get_file,src.FILES))
                if not after:
                    full[k].append(src.marks(a.root,row))
                    if a.phase!='marks':
                        def block(b):src.block(a.root,row,b,a.fetch)
                        list(pool.map(block,row['blocks']))
                else:items[n]=dict(a=rec,b=use)
            print(k,len(rows),flush=True)
    if after:
        save(a.root/'reference.json',dict(sites=items,predictions=sha(g/'sealed.json')))
    else:
        save(a.root/'crops.json',full)
        check(sha(a.root/'crops.json')==doc['inputs'],'Changed pilot coordinates')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['primary','marks','second'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--fetch',action='store_true')
    generate(p.parse_args())
