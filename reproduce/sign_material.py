"""Prepare verified local positive controls from the pinned public sources, with explicit --fetch."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote,urlparse
import argparse,hashlib,re,sys,time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import sign_access as src
from sign_access import read,sha,ensure
BASE='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
def entries(a):
    d=src.sources()
    hub='https://huggingface.co/datasets/Dreamskid/herculabels/resolve/'+d['sha']+'/'
    def item(name,h):
        ensure('..'not in name.split('/')and not name.startswith('/')and chr(92)not in name,'Asset name')
        return a.root/'store'/name,h,hub+quote(name),24_000_000
    if a.phase=='grids':
        for r in d['canvases'].values():
            yield item(r['canvas']+'/record.json',r['metadata'])
            yield item(r['letters'],r['letters_sha'])
            for key,h in r['files'].items():yield item(r['storage'][key],h)
    elif a.phase=='labels':
        for method in ['pilot','active','trace']:
            s=read(a.root/method/'sealed.json')
            ensure(s['pin']==sha(D/'sign_sources.json')and set(s['rows'])==set(d['selected'])
                 and s['protocol']==sha(a.root/method/'protocol.json'),'Finish predictions first')
        doc=read(D/'sign_labels.json')
        ensure(doc['revision']==d['sha']and doc['sources']==sha(D/'sign_sources.json'),'Label registration')
        for rec in doc['blobs'].values():
            for r in rec.values():yield item(r['path'],r['sha'])
    else:
        extra={}
        if a.phase=='extra':
            doc=read(D/'sign_extra.json')
            ensure(doc['source']==sha(D/'sign_sources.json'),'Extra CT registration')
            extra=doc['block_sha']
        store=src.Local(a.root,d,a.cache,extra)
        for full,h in (d['block_sha']if a.phase=='ct'else extra).items():
            if not h:continue
            roll,k=full.split('/',1)
            scan=d['scans'][roll]['scan']
            ensure(re.fullmatch(r'PHerc[0-9]{4}[AB]?',roll)and re.fullmatch(r'[0-9]{14}-[0-9.]+um-[0-9.]+m-[0-9]+keV-masked',scan),'Unexpected volume')
            src.coords(k)
            if full in store.pointers:
                store.block(full)
                continue
            yield a.root/'ct'/full,h,BASE+roll+'/volumes/'+scan+'.zarr/0/'+k,128**3
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['grids','ct','extra','labels'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--cache',type=Path)
    p.add_argument('--fetch',action='store_true')
    a=p.parse_args()
    def acquire(row):
        f,h,url,limit=row
        ensure(f.resolve().is_relative_to(a.root.resolve()),'Unexpected store path')
        if f.exists():
            ensure(f.stat().st_size<=limit and sha(f)==h,'Content differs '+f.name)
            return 0
        ensure(a.fetch,'Missing file '+str(f))
        import requests
        for attempt in range(3):
            try:
                with requests.get(url,timeout=(12,90),stream=True)as r:
                    ensure(r.status_code==200 and urlparse(r.url).scheme=='https','Unavailable source')
                    buf=bytearray()
                    for part in r.iter_content(256*1024):
                        buf.extend(part)
                        ensure(len(buf)<=limit,'Asset size exceeds registration')
                    ensure(hashlib.sha256(buf).hexdigest()==h,'Source contents changed')
                break
            except (ValueError,requests.RequestException):
                if attempt==2:raise
                time.sleep(2**attempt)
        f.parent.mkdir(parents=True,exist_ok=True)
        with f.open('xb')as w:w.write(buf)
        ensure(sha(f)==h,'Readback')
        return len(buf)
    rows=list(dict.fromkeys(entries(a)))
    with ThreadPoolExecutor(4)as pool:
        size=sum(pool.map(acquire,rows))
    print(a.phase,len(rows),'local entries checked.',size,'bytes fetched.')
if __name__=='__main__':main()
