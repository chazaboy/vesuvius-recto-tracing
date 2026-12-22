"""Make a real, locally reproducible example from checksummed data. No external calls without --fetch."""
import argparse,sys,json,html
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import gap_replay as gap
from PIL import Image
from inputs import np,require
from io14 import read,save,read_mesh,write_mesh,outdir,commit,sha
from pair_view import render
import rc14

def call(*args):
    return rc14.main(rc14.parser().parse_args([str(v)for v in args]))

def errors(root,meshes,truth,mask):
    """Each colored square is a measured distance at an omitted vertex."""
    panels=[]
    for j,(label,mesh)in enumerate(meshes):
        d=np.linalg.norm((mesh[mask]-truth[mask]).astype('f8'),axis=1).reshape(39,39)
        rgb=np.zeros((39,39,3),'u1')
        for lim,color in [(0,(55,138,122)),(1,(91,194,160)),(2,(239,201,104)),(4,(241,105,68)),(8,(210,71,133))]:
            rgb[d>lim]=color
        rgb[d==0]=(55,138,122)
        path='error-'+str(j)+'.png'
        Image.fromarray(rgb).save(root/path)
        panels.append(f'''<figure><figcaption>{label} · {int((d>4).sum())} beyond four</figcaption>
<img src="{path}" class="square" alt="Distance to the reference at each hidden vertex" data-error="{j}">
<output id="readout{j}">Move over the map to inspect each vertex.</output></figure>''')
    data=[np.linalg.norm((m[mask]-truth[mask]).astype('f8'),axis=1).round(5).tolist()for _,m in meshes]
    return ('<h2>Position error at each of the 39 × 39 hidden nodes</h2>'
            '<p><span style="color:#78cbb5">Green ≤ 2 voxels</span> · <span style="color:#efc968">Yellow 2–4</span> · '
            '<span style="color:#f16944">Orange &gt; 4</span> · <span style="color:#d24785">Pink &gt; 8</span></p>'
            '<aside style="max-width:760px">'+''.join(panels)+'</aside><script>const values='+json.dumps(data)+''';
for(const el of document.querySelectorAll('[data-error]'))el.addEventListener('pointermove',ev=>{
const r=el.getBoundingClientRect(),ix=v=>Math.max(0,Math.min(38,Math.floor(v*39)));
const i=ix((ev.clientY-r.top)/r.height),j=ix((ev.clientX-r.left)/r.width);
values.forEach((q,k)=>document.getElementById('readout'+k).textContent='Row '+(i+11)+' · Column '+(j+11)+' · '+q[i*39+j].toFixed(3)+' voxels');
});</script>''')
def index(root,title,paragraph,label,section,extra=''):
    pattern='''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Local CT comparison</title>
<style>
body{background:#101818;color:#e8eeea;margin:3.5vw auto;padding:0 18px;max-width:1100px;font:16px/1.5 system-ui,sans-serif}
h1{font-size:clamp(22px,3vw,36px);letter-spacing:-.04em;margin:12px 0}a{color:#7bded1}main{display:grid;grid-template-columns:minmax(230px,1.5fr) minmax(210px,1fr);gap:30px}
input{accent-color:#99d5c8}label{margin:0 20px 8px 0;display:inline-flex;gap:6px;cursor:pointer;font-weight:600}
article{display:grid;background:#162523;align-self:start}article img{width:100%;grid-area:1/1;image-rendering:pixelated}
aside{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));align-self:start;gap:18px 12px}
figure{margin:0}figure img{image-rendering:pixelated;display:block;max-width:100%;width:auto;max-height:56vh;margin:8px auto}
figure img.square{width:100%}footer{margin:24px 0;color:#b0c1ba}small{color:#8ad0bd;font:600 13px monospace;letter-spacing:.08em}
@media(max-width:670px){main{display:block}aside{margin-top:22px}}
</style>
<small>RC14 &nbsp; / &nbsp; LOCAL REVIEW</small>'''
    pattern+='<h1>'+html.escape(title)+'</h1><p>'+html.escape(paragraph)+'</p>'
    pattern+='<p>Toggle each line on the same CT section at Z = '+str(section['z'])+'. Hold Space to isolate raw CT.</p>'
    layers='';figs=''
    for j,((name,link),r)in enumerate(zip(label,section['series'])):
        title=html.escape(name);color=r['color']
        pattern+=f'<label style="color:{color}"><input type="checkbox" checked data-layer="{j}">{title}</label>'
        layers+=f'<img alt="{title} intersection" id="l{j}" src="compare/lines-{j}.png">'
        style='class="square"'if r['shape'][0]==r['shape'][1]else'style="width:42%"'
        figs+=f'<figure><figcaption style="color:{color}">{title}</figcaption><img {style} alt="{title} texture" src="compare/texture-{j}.png"><a href="{link}">Inspect record</a></figure>'
    pattern+='<main><article><img src="compare/raw.png" alt="Raw axial CT">'+layers+'</article><aside>'+figs+'</aside></main>'
    pattern+=extra
    pattern+='''<footer>The line segments are triangle intersections with this XY plane. Textures share an intensity window. Different meshes may have different extents. Dark blue marks absent data. A nearby curve alone cannot establish layer identity or ink. <a href="result.json">Measurements</a> · <a href="compare/section.json">Display parameters</a></footer>
<script>
const toggles=[...document.querySelectorAll('input')];
function set(raw=false){for(const b of toggles)document.getElementById('l'+b.dataset.layer).style.visibility=raw||!b.checked?'hidden':'visible'}
for(const b of toggles)b.onchange=()=>set();
document.addEventListener('keydown',e=>{if(e.code==='Space'&&e.target.tagName!=='INPUT'){e.preventDefault();set(true)}});
document.addEventListener('keyup',e=>{if(e.code==='Space')set()});
window.addEventListener('blur',()=>set());set();
</script></html>'''
    with (root/'index.html').open('x',encoding='utf8')as f:f.write(pattern)

def hole(a,root):
    i=1 if a.site is None else a.site
    require(0<=i<len(gap.SITES),'Expected a zero-based site in [0,20]')
    r=gap.SITES[i];gap.check(r)
    gap.prepare(a.root,r,a.fetch)
    mesh,mask,_=gap.load(a.root,r)
    info=gap.DATA['rolls'][r['roll']]
    x,origin,coverage=gap.load_ct(a.root,r,info)
    p=root/'ct.npz'
    np.savez(p,ct=x,origin=origin,support=coverage)
    um=float(info['scan'].split('-')[1].removesuffix('um'))
    before=root/'source.tifxyz';after=root/'repair.tifxyz'
    undo=root/'undone.tifxyz';redo=root/'reapplied.tifxyz'
    write_mesh(before,mesh,4,dict(example='registered internal gap'),um=um)
    common=['--mesh',before,'--device',a.device,'--threads',1,'--yx',30,30]
    call('fill',*common,'--rule','geometry','--out',root/'infill.tifxyz')
    call('fill',*common,'--rule','tensor','--ct',p,'--out',after)
    call('undo','--mesh',after,'--out',undo)
    call('redo','--mesh',undo,'--out',redo)
    fitted=read_mesh(after)[0];other=read_mesh(root/'infill.tifxyz')[0]
    require(np.array_equal(fitted[~mask],mesh[~mask]) and np.array_equal(mesh,read_mesh(undo)[0]) and np.array_equal(fitted,read_mesh(redo)[0]),'Round trip changed XYZ')
    # Only now retrieve the scoring points from the prepared local reference.
    full=gap.reference(a.root,r)
    y,c=np.array(full.shape[:2])//2
    truth=full[y-60:y+61:2,c-60:c+61:2]
    require(np.array_equal(truth[~mask],mesh[~mask]),'Bad scoring lattice')
    def stats(g):
        d=np.linalg.norm((g[mask]-truth[mask]).astype('f8'),axis=1)
        return dict(within4=int((d<=4).sum()),beyond8=int((d>8).sum()),max=float(d.max()),rmse=float(np.sqrt((d**2).mean())))
    result=dict(key=r['key'],unit='native voxel',n=int(mask.sum()),infill=stats(other),tensor=stats(fitted),XYZ_undo_redo=True)
    save(root/'result.json',result)
    write_mesh(root/'reference.tifxyz',truth,4,dict(review='unlocked after repair'),um=um)
    dest=root/'compare';dest.mkdir()
    section=render((x,origin,coverage),[other,truth,fitted],truth[30,30],dest,size=320)
    summary=f"At pitch 4, {result['tensor']['within4']} of 1,521 hidden nodes fall within four voxels. Infill alone recovers {result['infill']['within4']}. Undo and redo match exactly."
    panel=errors(root,[('Infill',other),('RC14',fitted)],truth,mask)
    index(root,r['roll']+' / interior gap',summary,[('Infill','infill.tifxyz/rc14.json'),('Reference','reference.tifxyz/rc14.json'),('RC14','repair.tifxyz/rc14.json')],section,panel)
    return result

def turn(a,root):
    import turn_replay as t
    from types import SimpleNamespace
    cohort=t.MAN['cohorts'][a.cohort]
    j=0 if a.site is None else a.site
    require(0<=j<len(cohort),'Invalid station')
    i,*g=cohort[j]
    settings=SimpleNamespace(lines=a.lines or a.root/'lines',volume=a.volume or a.root/'volume',fetch=a.fetch)
    v,c=t.load_line(settings,i)
    x,origin=t.volume(settings,c[g[1]])
    # An implicit fill belongs in the numerical sensitivity study, not this measured demo.
    require(all(x[k*128:k*128+128,b*128:b*128+128,d*128:d*128+128].any()for k,b,d in np.ndindex(3,3,3)),'Select a station without a fill block')
    picks=c[g[a.turn]+t.G]
    p=root/'ct.npz';m=root/'marks.json'
    np.savez(p,ct=x,origin=origin)
    save(m,picks.tolist())
    arms=['texture',a.mode]
    charts=[];labels=[]
    if a.with_v5:
        import torch
        torch.set_num_threads(1)
        model=t.models(a)
        with torch.inference_mode():
            surfaces=t.solve(x,picks-origin,'original',model)
        charts.append(surfaces['chart']+origin)
        write_mesh(root/'v5.tifxyz',charts[-1],2,dict(review='Expanded Scroll Trace v5'),um=9.596)
        labels.append(('v5 wide','v5.tifxyz/rc14.json'))
    for name in arms:
        args=['follow','--ct',p,'--marks',m,'--device','cpu','--threads',1,'--mode',name,'--half-width',128,'--um',9.596,'--out',root/name]
        if name in ('appearance','joint'):
            require(a.villa and a.sd2,'Supply --villa and --sd2')
            args+=['--villa',a.villa,'--sd2',a.sd2]
        call(*args)
        with np.load(root/name/'track.npz')as f:charts.append(f['chart'])
        labels.append((name.capitalize(),name+'/follow.json'))
    axis=sorted(t.document(settings,t.MAN['axis'],'axis.z')['control_points'],key=lambda r:r['z'])
    target,comp,eligible=t.competitors(v,c,axis,g[a.turn],a.turn)
    result=dict(cohort=a.cohort,station=j,turn=a.turn,unit='level 2 voxel',order=['target','other','both','neither','missing'],
        counts={name:t.calculate(shape,target,comp,eligible,False)for (name,_),shape in zip(labels,charts)})
    save(root/'result.json',result)
    dest=root/'compare';dest.mkdir()
    section=render((x,origin,None),charts,target[a.position],dest,size=348)
    msg='Four input marks and ten held-out turn checks. Counts of exclusive target contacts out of ten are '+', '.join(k+' '+str(r[0])for k,r in result['counts'].items())+'. All coordinates use the level 2 frame.'
    index(root,'PHerc0332 / tracking',msg,labels,section)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['turn','gap'])
    for k in ['root','out']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--fetch',action='store_true',help='Fetch missing authorized inputs only')
    p.add_argument('--site',type=int)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu',help='For gap correction only')
    p.add_argument('--cohort',choices=['replication','third'],default='replication')
    p.add_argument('--turn',type=int,choices=[0,1,2],default=1)
    p.add_argument('--position',type=int,choices=range(10),default=9)
    p.add_argument('--mode',choices=['density','appearance','joint'],default='density')
    for name in ['lines','volume','with-v5','villa','sd2']:p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    root=outdir(a.out)
    result=(hole if a.kind=='gap'else turn)(a,root)
    commit(root,a.out)
    print(a.out/'index.html',result)
if __name__=='__main__':main()
