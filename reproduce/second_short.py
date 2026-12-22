"""Repeat the original short first-look clock on the second set. No score until sealed."""
from pathlib import Path
import argparse,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import active_read as short,replica_access as source
from revisit_ct import V3
from paired_surfaces import sha,lock,require,read
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('test','run','grade'))
    for k in ('root','reader','scroll-trace','cubes','relay'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    a.out=a.root/'short'
    a.secondary=None;a.fetch=False
    require(__debug__ and sha(a.reader)in V3,'Use the pinned V3 numeric NPZ without -O')
    charts=source.index()['sites']
    binding=dict(script=sha(Path(__file__)),source=sha(Path(short.__file__)),index=sha(D/'replication_sites.json'),prior=short.cfg(a))
    if a.phase=='test':return short.run(a,charts)
    if a.phase=='grade':
        require(read(a.out/'registration.json')==binding and read(a.out/'complete.json')==dict(
            seal=sha(a.out/'sealed.json'),registration=sha(a.out/'registration.json')),'Unpaired registration')
        return short.grade(a,charts)
    lock(a.out/'registration.json',binding)
    short.run(a,charts)
    if (a.out/'sealed.json').is_file():
        lock(a.out/'complete.json',dict(seal=sha(a.out/'sealed.json'),registration=sha(a.out/'registration.json')))
if __name__=='__main__':main()
