"""Diagnostic only. Select a measured B contact after evaluation and show that exact physical ray."""
from pathlib import Path
import sys,argparse
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import reference_view as view
from reference_view import np,io14,sample,read,require,compare14
from pair_grade import intersect,classify

def example(a,case):
    path=a.example/case
    spec,guide,ct=sample.inputs(a,case)
    marks=np.array(guide['marks'])
    org=np.asarray(guide['origin'])
    ref=sample.refs(a,spec,guide)
    record=read(path/'predicted.json')
    require(record['source']=='Wide'and record['site']==spec['id']and
            record['slot']==guide['line']and record['input_sha']==io14.digest(ct),'Use the matching v5 comparison')
    grid,n=sample.rc.fixed14.plane(ct,marks-org)
    paths=[path/'proposed.tifxyz',path/'input.tifxyz']
    depths=[]
    for f,k in zip(paths,['after','before'],strict=True):
        xyz,h=sample.project_mesh(f,ct,org,grid,n)
        require(io14.digest(xyz)==record[k],'Changed result')
        depths.append(h)
    h1,h2=depths
    ah,an,_=intersect(ref[0],grid,n,(256,)*3)
    bh,bn,_=intersect(ref[1],grid,n,(256,)*3)
    hits=((abs((an*bn).sum(-1))>=.7)&(abs(ah-bh)>=12)&(abs(ah-bh)<=56)
       &(np.arange(len(grid))[:,None]!=len(grid)//2))
    m1,m2=[classify(ah,np.where(hits,bh,np.nan),h)for h in depths]
    for m,k in [(m1,'RC14'),(m2,'Wide')]:
        require(int(((m==1)&hits).sum())==read(path/'counts.json')['results'][k]['other'],'Contact count changed')
    flag=(((m1==1)&(m2==2))if case=='failure'else((m1==0)&(m2==1)))&hits
    yx=np.argwhere(flag)
    require(len(yx)>0,'No qualifying point')
    i,j=yx[np.argmin(np.sum((yx-np.median(yx,axis=0))**2,axis=-1))]
    def at(h):return (grid[i,j]+n*h[i,j]+org).tolist()
    focus=at(h1 if case=='failure'else h2)
    names=['RC14','v5 · widened','A · supplied sheet','B · near chart']
    points=[at(h)for h in (h1,h2,ah,bh)]
    charts=[spec['key'],read(D/'replication_second.json')[str(spec['id'])]['name']]
    for k in charts:
        f=a.root/'surfaces'/k
        meta=read(f/'meta.json')
        require(meta['scan']==spec['scan']and meta['uuid']==k and meta['scroll']==spec['roll'],'Wrong reference')
        paths.append(f)
    folder=a.out/case
    compare14.build((ct,org,None),paths,names,focus,folder,spec['scan'][:14],size=256,slices=49,
                      interval=1,um=spec['pitch'],unregistered=True)
    summary=dict(selection='RC14 close to B, v5 on neither reference'if case=='failure'else 'v5 close to B and RC14 on A',
        post_score=True,yx=list(map(int,[i,j])),n=int(len(yx)),xyz=dict(zip(names,points)),slice_center=focus,
        to_a=[float(abs(h[i,j]-ah[i,j]))for h in depths],to_b=[float(abs(h[i,j]-bh[i,j]))for h in depths])
    io14.save(folder/'scoring-point.json',summary)
    print(case,summary['n'],summary['to_a'],summary['to_b'],flush=True)
if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__)
    for k in ('example','root','out'):c.add_argument('--'+k,type=Path,required=True)
    a=c.parse_args();a.fetch=False
    for case in ('contact','failure'):example(a,case)
