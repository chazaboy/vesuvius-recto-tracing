"""One small CT crop to an inspected TIFXYZ, before/after geometry, references and exact undo/redo.
Use --fetch only to obtain missing public data. Reader, VILLA and external weights are not needed.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,sys,html
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent)]
import paired_surfaces as base,replica_access as atlas,atlas_access as src,pair_grade as measure
from paired_surfaces import np,read,sha,w,torch,require
import recto_action as rc,io14,geometry14,inspect14
import compare14,review_state14,mesh_change14
from io14 import save,read_mesh
CASES=['typical','contact','failure','edit']
def inputs(a,key):
    f=D/'demo_guides.json'
    require(sha(f)=='943dd9585cd08a2798b412472b22e82defb01145526bc7e6d9fc22d372cc32ce','Guide changed')
    guide=read(f)[key]
    spec=next(row for row in atlas.index()['sites'][guide['roll']]if row['id']==guide['site'])
    origin=guide['origin']
    row=dict(spec,origin=origin,blocks={k:spec['blocks'][k]for k in spec['core']})
    def block(b):
        src.block(a.root,row,b,a.fetch)
    print(key,row['roll'],len(row['blocks'])*2,'MiB of verified source CT',flush=True)
    with ThreadPoolExecutor(4)as pool:list(pool.map(block,row['blocks']))
    return row,guide,base.cut(a.root,row)
def refs(a,spec,guide):
    descriptors=[dict(name=spec['key'],hashes=spec['primary']),read(D/'replication_second.json')[str(spec['id'])]]
    result=[]
    for doc in descriptors:
        key=doc['name']
        require(key.startswith(spec['roll']+'-x')and Path(key).name==key and set(doc['hashes'])==set(src.FILES),'Reference name')
        def part(f):
            url=src.ATLAS+'/'.join([spec['roll'],spec['scan'],key,f])
            src.ensure_asset(a.root,url,a.root/'surfaces'/key/f,doc['hashes'][f],a.fetch)
        with ThreadPoolExecutor(4)as pool:list(pool.map(part,src.FILES))
        tri,tag=measure.surface(a.root,doc,spec)
        require(tag==spec['scan'],'Different scan')
        result.append(tri)
    x,v=src.grid(a.root,spec)
    y,i=np.array(v.shape)//2
    j=guide['line']
    off=[0,-16,16][j%3]
    points=np.arange(-12,13,8)
    selected=x[y+off,i+points]if j<3 else x[y+points,i+off]
    require(np.array_equal(selected,guide['marks']),'The replay did not reproduce the four selected positions')
    return result
def v5(path,ct,rail,b,n):
    _,sg=w.locate(path)
    import surface_spatial as v
    import cv2
    cv2.setNumThreads(1)
    profile,grid,_,axis=sg.grow(ct,rail,64,2,comparisons=True)
    require(np.array_equal(grid,b)and np.array_equal(n,axis),'Different v5 grid')
    slab,tracks=v.trace_inputs(ct,profile,grid,axis,64,2)
    cfg=v.configuration()
    return v.decode(v.potential(v.fitted(),slab,tracks,cfg.ensemble),*v.context_arrays(slab,tracks),cfg)
def project_mesh(path,ct,origin,b,n):
    mesh,v,step,meta=read_mesh(path)
    h=rc.review14.verify(ct,mesh-origin,v,b,n)
    require(abs(step-2.)<1.e-6,'Wrong pitch')
    return mesh,h
def comparison_page(root,key,spec,guide,row,source,tip):
    method='Scroll Trace v5 at ±64'if source=='Wide'else 'Earlier RC14 on the same rays'
    def n(a):return f'{a:,}'
    def values(title,t):
        return '<tr><th>'+title+'</th>'+''.join('<td>'+n(row['results'][t][k])+'</td>'for k in ('target','other','missing'))+'</tr>'
    stats=row['population']
    title=html.escape(spec['roll'])+' · '+key
    html0=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{max-width:980px;margin:3rem auto;padding:0 1.2rem;font:17px/1.55 system-ui;color:#26333b;background:#f7f7f1}}
strong,h1,h2{{color:#133d3d}}th,td{{padding:.6rem;border-bottom:1px solid #c2cdcc;text-align:right}}
th:first-child{{text-align:left}}a{{color:#156e63}}img{{display:block;width:100%;background:#15242f;border-radius:5px}}
figure{{margin:0}}figcaption{{padding:.4rem 0;font-size:.9em}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(305px,100%),1fr));gap:1rem}}
table{{width:100%;font-variant-numeric:tabular-nums}}.table{{overflow-x:auto}}small{{letter-spacing:.03em}}.tip{{border-left:4px solid #df9256;padding-left:1em}}
</style><small>FOUR MARKS / {title.upper()}</small><h1>Check a sheet correction in native CT</h1>
<p class="tip">{tip}</p>
<p><a href="slices/index.html"><strong>Open the native slice and texture viewer</strong></a> · Click a texture to mark its XYZ on the scan. Toggle each line separately.</p>
<section><figure><a href="review/xy.png"><img alt="Native XY scan" src="review/xy.png"></a><figcaption>Native XY. Blue marks missing CT.</figcaption></figure>
<figure><a href="review/xy-overlay.png"><img alt="Both intersections with one slice" src="review/xy-overlay.png"></a><figcaption>Orange is the old surface. Green is the proposed surface. Both lines intersect the same CT plane.</figcaption></figure></section>
<p>Inspect the two intersections before accepting a change. A smooth surface can follow the wrong wrap. The marker selects a predicted change, without access to the scoring meshes.</p>
<div class="table"><table><tr><th>Method</th><th>On A</th><th>Near B</th><th>Missing</th></tr>{values(method,source)}{values('Recto correction','RC14')}</table></div>
<p>{n(stats['target'])} ray locations on reference A, excluding the supplied row. {n(stats['dual'])} also have a separated comparison surface B. The tolerance is 4 native voxels. Counts can be spatially correlated. B contacts estimate risk only. These checks use the reloaded TIFXYZ coordinates.</p>
<h2>Review in VC3D</h2><p>Load the registered <a href="input.tifxyz/">input</a> and <a href="proposed.tifxyz/">proposed</a> surfaces in volume {spec['scan'][:14]}. Import <a href="review/review-points.json">the review point</a>. The original file is unchanged. Undo and redo have been checked against exact coordinate arrays.</p>
<p><a href="counts.json">All scores</a> · <a href="guide.json">Four original marks</a> · <a href="review/review.json">Review coordinates</a> · <a href="review/section.json">Native slice position</a></p>
</html>"""
    with (root/'index.html').open('x',encoding='utf8')as f:f.write(html0)
@torch.inference_mode()
def run(a,key,dest):
    spec,guide,ct=inputs(a,key)
    marks=np.asarray(guide['marks'])
    org=np.asarray(guide['origin'])
    rail=marks-org
    data=(ct,org,None)
    b,n=rc.fixed14.plane(ct,rail)
    ct_meta=dict(volume=spec['scan'][:14],coordinates=dict(volume_uuid=spec['scan'][:14],scale_factor=1.))
    work=io14.outdir(dest)
    save(work/'guide.json',dict(marks=guide['marks']))
    with (work/'input.npz').open('xb')as f:np.savez(f,ct=ct,origin=org)
    if a.scroll_trace:
        source='Wide';h=v5(a.scroll_trace,ct,rail,b,n)
    else:
        source='First'
        left=geometry14.geometry_model(a.device,True)
        right=w.guidenet.load(w.BASE/'core14/wide-5200.npz',a.device)
        h=rc.fixed14.propose(ct,b,n,rail,left,right)[0]
    old,valid=rc.revise14.measured(b,n,h,ct.shape,org)
    path=work/'input.tifxyz'
    io14.write_mesh(path,old,2.,dict(command='demonstration',source=source),um=spec['pitch'],source_meta=ct_meta)
    replacement=work/'proposed.tifxyz'
    rc.command('review',data,marks,path,work/'review',a.device,spec['pitch'])
    review_state14.revise(path,replacement,lambda folder:rc.command('revise',data,marks,path,folder,a.device,spec['pitch']))
    undo,redo=work/'undo.tifxyz',work/'redo.tifxyz'
    mesh_change14.reverse(replacement,undo,False)
    mesh_change14.reverse(undo,redo,True)
    a0,h0=project_mesh(path,ct,org,b,n)
    a1,h1=project_mesh(replacement,ct,org,b,n)
    for f,arr in [(path,a0),(replacement,a1),(undo,a0),(redo,a1)]:
        g,v,pitch,metadata=read_mesh(f)
        require(np.array_equal(g,arr)and np.array_equal(valid,v)and metadata['volume']==ct_meta['volume'],'Reversal or support')
    save(work/'predicted.json',dict(before=io14.digest(a0),after=io14.digest(a1),marks=sha(work/'guide.json'),
       site=guide['site'],slot=guide['line'],model=sha(rc.MODEL),input_sha=io14.digest(ct),source=source))
    target=refs(a,spec,guide)
    stats=measure.score(None,b,n,target,{source:h0,'RC14':h1},{source:False,'RC14':False})['full']
    for d in stats['results'].values():
        for k in list(d):
            if k.endswith('60')or k=='ontime':del d[k]
    save(work/'counts.json',stats)
    notes=dict(typical='Median change in on-target count against earlier RC14 among 324 tracks.',
               contact='Largest drop in B contacts against widened v5 among 324 tracks. Use --scroll-trace to show this baseline.',
               failure='Most residual B contacts from the proposed model. A target loss is also present.',
               edit='First item in a six-site queue for the widened v5 on PHerc0125. This track has no comparable B.')
    comparison_page(work,key,spec,guide,stats,source,notes[key])
    selected=read(work/'review/review.json')['xyz']
    pair=[replacement,path]
    labels=['RC14 · Recto','v5 · widened'if source=='Wide'else'RC14 · earlier method']
    compare14.build(data,pair,labels,selected,work/'slices',spec['scan'][:14],size=192,slices=33,interval=2,um=spec['pitch'])
    for f,g in [(path,undo),(replacement,redo)]:
        require(np.array_equal(mesh_change14.mask(f,valid),mesh_change14.mask(g,valid)),'Review mask did not round-trip')
    io14.commit(work,dest)
    print(dest/'index.html',[(k,v['target'],v['other'])for k,v in stats['results'].items()],flush=True)
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case',choices=['all']+CASES,default='typical')
    cli.add_argument('--root',type=Path,required=True,help='Cache directory containing ct/ and surfaces/')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    cli.add_argument('--scroll-trace',type=Path,help='Use a trusted pinned local v5 checkout for the source strip')
    cli.add_argument('--fetch',action='store_true',help='Only missing registered public CT and surfaces')
    a=cli.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for key in CASES if a.case=='all'else[a.case]:
        run(a,key,a.out/key if a.case=='all'else a.out)
if __name__=='__main__':main()
