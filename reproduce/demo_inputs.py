"""Make ordinary user inputs from a local, verified replication. Does not need B or any labels."""
from pathlib import Path
import argparse,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from replicate import np,read,sha,require,record,depth,io14,recto,base,KEYS,REVISE
import replica_access as atlas,atlas_access as src

def queue(a):
    inputs=a.root/'crops.json'
    source=atlas.index()
    require(sha(inputs)==source['inputs'],'Markers changed')
    bundle=base.release_inputs(a.root,read(inputs))[a.roll]
    clock=a.root/'geometry'
    t=record(clock,a.method,bundle,read(clock/'sealed.json'))
    paths=[]
    temp=io14.outdir(a.out)
    volume=source['sites'][a.roll][0]['scan'][:14]
    for spec,r in zip(source['sites'][a.roll],bundle,strict=True):
        require(r['id']==spec['id']and spec['scan'].startswith(volume),'Different volume')
        ct=base.cut(a.root,r)
        org=np.array(r['origin'])
        filename='site-%02d.npz'%r['id']
        with (temp/filename).open('xb')as f:np.savez(f,ct=ct,origin=org)
        for j,line in enumerate(r['marks']):
            slot=len(paths)
            h=depth(clock,r,j,a.method,t[slot])
            b,n=recto.fixed14.plane(ct,np.array(line)-org)
            mesh,seen=recto.revise14.measured(b,n,h,ct.shape,org)
            stem='%s-%02d'%(a.method,slot)
            guide=stem+'.json';dst=stem+'.tifxyz'
            io14.save(temp/guide,dict(marks=line))
            io14.write_mesh(temp/dst,mesh,2.,dict(command='original',marks=line,trace=slot,source=a.method),
                   um=spec['pitch'],source_meta=dict(volume=volume,coordinates=dict(volume_uuid=volume,scale_factor=1.)))
            paths.append(dict(label=stem,ct=filename,mesh=dst,marks=guide))
    io14.save(temp/'list.json',dict(volume=volume,strips=paths))
    io14.commit(temp,a.out)
    print(a.roll,a.method,'inputs',len(paths))

def revisit(a):
    source=atlas.index()
    spec=next(r for rows in source['sites'].values()for r in rows if r['id']==a.site)
    mesh=src.grid(a.root,spec)
    require(np.array_equal(mesh[0],io14.read_mesh(a.root/'surfaces'/spec['key'])[0]),'Bad chart')
    p=D/'revisit_blocks.json'
    extra=read(p)
    require(extra['sites']==sha(D/'replication_sites.json'),'Different support')
    temp=io14.outdir(a.out)
    records=[]
    for name,sources in [('primary',spec['blocks']),('extended',extra['extra'][spec['roll']][str(a.site)])]:
        for key,h in sorted(sources.items()):
            b=src.block(a.root,dict(spec,blocks=sources),key)
            f=key.replace('/','-')+'.raw'
            with (temp/f).open('xb')as handle:handle.write(b)
            require(sha(temp/f)==h,'CT readback failure')
            records.append(dict(file=f,sha256=h,zyx=list(map(int,key.split('/')))))
        io14.save(temp/(name+'.json'),dict(format='uint8-zyx-128',blocks=records))
    io14.save(temp/'source.json',dict(chart=spec['key'],pitch=spec['pitch'],site=a.site,volume=spec['scan']))
    io14.commit(temp,a.out)
    print('Pass --mesh',a.root/'surfaces'/spec['key'],'--ct',a.out/'primary.json','--cache-mib 128 --supplement',a.out/'extended.json')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['queue','revisit'])
    p.add_argument('--roll',choices=KEYS,default=KEYS[0])
    p.add_argument('--method',choices=REVISE,default='Wide')
    p.add_argument('--site',type=int,choices=range(54),default=0)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.command=='queue':queue(a)
    else:revisit(a)
if __name__=='__main__':main()
