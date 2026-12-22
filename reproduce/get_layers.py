"""Fetch the pinned comparison source only when requested, or verify an existing tree."""
from pathlib import Path
import sys,argparse,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import panel6_data as data
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--fetch',action='store_true')
    a=parser.parse_args()
    f=Path(data.__file__).with_name('panel6_commit.json')
    data.check(data.sha(f)=='1ee71c0b1f18b4721b5e8849303bf044f49372c4c11c8560c41a79fe56ac1a7e','Source list changed')
    doc=data.read(f)
    for file,sig in doc['files'].items():
        path=a.root/file
        data.check(path.resolve().is_relative_to(a.root.resolve()),'Path outside target')
        if not path.exists()and a.fetch:
            import requests
            src='https://raw.githubusercontent.com/andreaenea0/scroll-layers/'+doc['commit']+'/'+file
            with requests.get(src,timeout=(12,45),stream=True,allow_redirects=False)as r:
                data.check(r.status_code==200 and r.url==src,'Unavailable source')
                body=r.raw.read(1_000_001,decode_content=True)
            data.check(len(body)<=1_000_000 and hashlib.sha256(body).hexdigest()==sig,'Source digest differs')
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('xb')as fp:fp.write(body)
        data.check(path.is_file()and data.sha(path)==sig,'Provide a matching file with LF endings at '+file)
    print('Verified',len(doc['files']),'files from Scroll Layers',doc['commit'])
if __name__=='__main__':main()
