"""Prioritize comparable strips on one scan without editing any source."""
from pathlib import Path
from html import escape
import time,uuid
import numpy as np
import recto_action as recto
from io14 import (ensure,read,save,sha,digest,read_mesh,ct_input,check_points,registration,
                  physical,outdir,commit)
from scatter_action import points
from inspect14 import snapshot

def plan(path):
    doc=read(path)
    ensure(isinstance(doc,dict)and set(doc)=={'volume','strips'},'Provide volume and strips')
    volume=doc['volume']
    rows=doc['strips']
    ensure(type(volume)is str and volume.strip()and isinstance(rows,list)and 1<=len(rows)<=4096,
           'Give the VC3D volume ID and 1 to 4096 strips')
    stack=set();labels=set()
    for r in rows:
        keys={'label','ct','marks','mesh'}
        ensure(isinstance(r,dict)and keys<=r.keys()and not (set(r)-keys-{'origin','bounds','collection'})
            and all(type(r[k])is str and r[k].strip()for k in keys),'Expected label, ct, marks and mesh per row')
        if 'collection'in r:ensure(isinstance(r['collection'],str)and r['collection'].strip(),'Missing collection identifier')
        full=(path.parent/r['mesh']).resolve()
        ensure(full not in stack and r['label']not in labels,'Use distinct surfaces and labels')
        stack.add(full);labels.add(r['label'])
        ensure('origin'not in r or 'bounds'not in r,'Use only one crop specification')
        for attr,n in [('origin',3),('bounds',6)]:
            if attr in r:
                v=r[attr]
                ensure(isinstance(v,list)and len(v)==n and all(type(t)is int and t>=0 for t in v),'Bad crop specification')
    return volume,rows

def score(path,volume,row,model):
    get=lambda k:path.parent/row[k]
    data=ct_input(get('ct'),row.get('origin'),row.get('bounds'))
    ct,org,cover=data
    ensure(cover is None or cover.all(),'Review needs a complete native CT crop')
    marks=points(get('marks'),row.get('collection'))
    ensure(marks.shape==(4,3),'Expected four XYZ marks on each strip')
    rail=check_points(marks,data,margin=5)
    source=get('mesh')
    old,mask,step,meta=read_mesh(source)
    reg=registration(meta)
    ident=reg.get('volume',reg.get('coordinates',{}).get('volume_uuid'))
    ensure(ident is None or str(ident)==volume,'Review one volume per list')
    ensure(abs(step-2.)<1.e-5,'Provide the regular two-voxel grid')
    dec=recto.decode(ct,rail,model)
    proposed,before,after,info=recto.proposal(ct,org,dec,old,mask)
    shifts=np.linalg.norm(proposed-old,axis=-1)
    record=dict(label=row['label'],input_hash=digest(old),new_hash=digest(proposed),
                source_metadata=sha(source/'meta.json'),origin=org.tolist(),ct_hash=digest(ct),
                marks=marks.tolist(),verified_id=ident is not None,voxel_size_um=physical(meta,None),
                moved=int((shifts>4.).sum()),review=info)
    def preview(dest):
        dest.mkdir()
        recto.emit(dest,dec,old,mask,before,after,info)
        marker=np.asarray([info['xyz']])
        snapshot(data,marker[0],marks=marker,previous=old)(dest,proposed,mask)
        rec=read(dest/'section.json')
        return dict(z=rec['z'],edges=rec['edges'],files={p.name:sha(p)for p in sorted(dest.iterdir())})
    return record,preview

def ordering(rows):
    values=[r['review']['score']for r in rows]
    ensure(np.isfinite(values).all(),'Non-finite priority')
    return sorted(range(len(rows)),key=lambda j:(-values[j],j))

def collection(rows,order):
    records={}
    for rank,j in enumerate(order,1):
        point=rows[j]['review']['xyz']
        key=str(rank)
        records[key]=dict(uuid=str(uuid.uuid4()),name=f"{rank:02d}  "+rows[j]['label'],color=[.99,.46,.08],
                    points={key:dict(p=point,creation_time=0,wind_a=None)},metadata=dict(winding_is_absolute=False))
    return dict(vc_pointcollections_json_version='1',collections=records)

def gallery(folder,volume,rows,selected):
    tiles=[]
    for rank,j in enumerate(selected,1):
        path=f'{rank:03d}'
        row=rows[j];entry=row['review'];section=row['section']
        xyz=', '.join(f'{v:.1f}' for v in entry['xyz'])
        msg='Keep current points'if not entry['eligible']else ('Inspect before editing'if entry['score']>0 else 'No predicted net gain')
        warns=[]if row['verified_id']else ['No volume ID in source']
        if not section['edges']:warns.append('No proposed intersection in this plane')
        if not entry['eligible']:warns.append('Would remove supported points')
        line=escape(' / '.join(warns))
        tiles.append(f"""<article>
<header><span>{rank:02d}</span><h2>{escape(row['label'])}</h2></header>
<button type="button" aria-pressed="false" aria-label="Toggle the raw image for strip {rank}">
<img data-src="{path}/xy.png" src="{path}/xy-overlay.png" alt="Native XY at Z {section['z']}"></button>
<div class="meta"><strong>{msg}</strong> · {entry['score']:+.1f} expected change
<p>Source XYZ &nbsp; {xyz}<br>{row['moved']:,} of {entry['supported']:,} points would move over 4 voxels</p>
<em>{line}</em>
<a href="{path}/xy.png">XY {section['z']}</a> &nbsp; <a href="{path}/texture.png">Surface</a> &nbsp;
<a href="{path}/review.json">Measurements</a></div></article>""")
    page="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Surface review</title>
<style>
*{box-sizing:border-box}body{background:#10151a;color:#e8eef1;margin:3vw auto;max-width:1400px;padding:0 3vw;font:16px/1.55 system-ui}
h1,h2{letter-spacing:-.03em;margin:0;font-weight:570}header{display:flex;align-items:center;gap:1em;padding:14px 18px}
h2{font-size:18px;overflow-wrap:anywhere}header span{font-variant-numeric:tabular-nums;color:#93afbc}
p{color:#b5c4ce;max-width:80ch}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(354px,100%),1fr));gap:16px}
article{background:#202933;border-radius:12px;overflow:hidden}
button{padding:0;border:none;width:100%;cursor:pointer;background:#090d11}button:focus-visible{outline:3px solid #ffe084}
img{width:100%;display:block;aspect-ratio:1;object-fit:contain;image-rendering:pixelated}
.meta{padding:14px 18px;font-size:14px;font-variant-numeric:tabular-nums}
a,.proposed{color:#74f5d6}em,.old{color:#ffae88}em:not(:empty){display:block;margin:0 0 14px;font-style:normal}
</style><body><h1>Review on volume """+escape(volume)+"""</h1>
<p>Click a slice to hide or restore the intersections. <span class="old">Orange shows the source.</span>
<span class="proposed">Green shows the proposed surface.</span> Blue marks missing CT.
Inspect each location in adjacent slices in VC3D. The ordering estimates the net change in supported points within four voxels.
It cannot establish winding identity. No source was changed.</p><p>
<a href="review-points.json">VC3D points</a> &nbsp; <a href="ranking.json">Full ranking</a></p>
<main>"""+''.join(tiles)+"""</main><script>
for(const b of document.querySelectorAll('button'))b.onclick=()=>{
 const i=b.querySelector('img'),a=i.getAttribute('src')
 i.setAttribute('src',i.dataset.src)
 i.dataset.src=a
 b.setAttribute('aria-pressed',String(b.getAttribute('aria-pressed')==='false'))
}
</script></body></html>"""
    with (folder/'index.html').open('x',encoding='utf8')as f:f.write(page)

def run(a,device):
    start=time.perf_counter()
    src=sha(a.list)
    volume,rows=plan(a.list)
    ensure(1<=a.limit<=len(rows),'Limit must fit the supplied list')
    model=recto.load(device)
    entries=[score(a.list,volume,r,model)[0] for r in rows]
    rank=ordering(entries)
    chosen=rank[:a.limit]
    temp=outdir(a.out)
    for idx,j in enumerate(chosen,1):
        rec,preview=score(a.list,volume,rows[j],model)
        ensure(rec==entries[j],'Changed proposal during review')
        rec['section']=preview(temp/f'{idx:03d}')
        entries[j]=rec
    ensure(src==sha(a.list),'List changed during review')
    result=dict(command='queue',volume=volume,manifest_hash=src,device=device,weights=sha(recto.MODEL),
                ranking=rank,selected=chosen,items=entries,review_only=True,index_base=0)
    save(temp/'review-points.json',collection(entries,chosen))
    save(temp/'ranking.json',result)
    gallery(temp,volume,entries,chosen)
    ensure(read(temp/'ranking.json')==result,'Ranking readback')
    commit(temp,a.out)
    return dict(command='queue',volume=volume,strips=len(rows),selected=chosen,seconds=time.perf_counter()-start,
                review_only=True,report='index.html')
