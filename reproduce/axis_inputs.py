"""Optionally fetch the five VILLA source files and the Lasagna SD2 model. No installation."""
from pathlib import Path
import sys,hashlib,argparse,urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import rc14
from lasagna14 import inventory,SOURCES,WEIGHT
from io14 import sha,ensure
def get(path,url,n,h,fetch):
    if path.is_file():
        ensure(path.stat().st_size==n and sha(path)==h,'Source mismatch '+str(path))
        return
    ensure(fetch,'Missing '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    staged=path.with_suffix(path.suffix+'.part')
    start=staged.stat().st_size if staged.is_file()else 0
    ensure(0<=start<=n,'Invalid partial receipt')
    if start<n:
        headers={'Accept-Encoding':'identity'}
        if start:headers['Range']='bytes='+str(start)+'-'
        with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=90)as r:
            ensure(r.geturl().startswith('https://')and r.status==(206 if start else 200),'Unexpected response')
            if start:ensure(r.getheader('Content-Range','').startswith('bytes '+str(start)+'-'),'Wrong continuation')
            with staged.open('ab' if start else 'xb')as f:
                left=n-start
                while left:
                    data=r.read(min(2**20,left))
                    ensure(data,'Incomplete source')
                    left-=len(data);f.write(data)
                ensure(not r.read(1),'Oversized source')
    ensure(staged.stat().st_size==n and sha(staged)==h,'Mismatch '+str(path))
    ensure(not path.exists(),'Destination exists')
    staged.rename(path)
def main(a):
    for s,(n,h)in inventory().items():
        get(a.villa/s,'https://raw.githubusercontent.com/ScrollPrize/villa/'+SOURCES+'/'+s,n,h,a.fetch)
    if a.sd2:
        get(a.sd2,'https://huggingface.co/scrollprize/lasagna-fiber/resolve/a9aaf89cc504206f4dda0f0398a4f3e263fee25f/s1a_128_2_single_8x8_20260728_094259_best_25_9k.pt',344225753,WEIGHT,a.fetch)
    print('Verified 5 Python sources'+(' and the public SD2 model'if a.sd2 else''))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--villa',type=Path,required=True)
    p.add_argument('--sd2',type=Path,help='Checkpoint path. Omit to prepare sources alone.')
    p.add_argument('--fetch',action='store_true')
    main(p.parse_args())
