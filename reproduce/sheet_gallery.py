"""Build an offline, local gallery of every whole-sheet comparison. No automatic upload."""
from pathlib import Path
import argparse,sys,json,csv,shutil
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent),str(D.parent/'core14'),str(D.parent/'legacy13')]
import sheet_scores as ev,sheet_measure as sm,sheet_assets as src
from sheet_scores import sha,check,read,save,np,ARMS
import inspect14,compare14
from io14 import outdir,commit
from PIL import Image

OFFSETS=(-96,-72,-48,-32,-16,-8,0,8,16,32,48,72,96)
def render_masked(gray,valid,span):
    result=np.zeros(gray.shape,dtype='u1')
    result[valid]=np.clip(1+(gray[valid].astype(float)-span[0])*(254./max(1.,span[1]-span[0])),1,255).astype('u1')
    image=Image.fromarray(result)
    image.info['transparency']=0
    return image
def xy(g,z,origin):
    # Intersect absolute XYZ before shifting to the local frame. Clip only at draw time.
    lines=inspect14.section(g+origin,z+origin[2])-origin[:2]
    return ((lines+.5)*16.).round().astype(int).reshape(-1).tolist()
def common(hits,ct,fields,ref):
    center=np.array(ref.shape[:2])//2
    ok=np.isfinite(ref).all(-1)
    q,n,_,valid,_=compare14.sample_grid(ref,ok,np.zeros_like(ok),2.,center,384)
    valid&=sm.inside(q,ct.shape)
    points=q[valid];normals=n[valid]
    out={}
    for m,(g,f)in fields.items():
        h=hits(*sm.surface(g,f),points,normals)
        # Retain large discrepancies. Exclude missing or multiply intersected rays.
        data=np.zeros_like(q)
        seen=valid.copy()
        seen[valid]=h.unique
        data[seen]=points[h.unique]+h.near[h.unique,None]*normals[h.unique]
        out[m]=inspect14.sample((ct,np.zeros(3,int),None),data,seen)
    out['A']=inspect14.sample((ct,np.zeros(3,int),None),q,valid)
    return out
def map_picture(ref,stats):
    # Corresponding A-cell centers. Common rows and columns across solvers.
    status=np.zeros(ref.shape,'u1')
    pos=ref.index
    status.flat[pos]=1
    for key,bit in [('present',2),('seen',3),('extreme',4),('good',5),('contact',6)]:
        status.flat[pos[stats[key]]]=bit
    h,w=np.asarray(status.shape)//2
    image=Image.fromarray(status,mode='P')
    colors=['152b35','495a66','9e7bb3','bcab87','ef9851','39bea0','ff5f72']
    image.putpalette([int(t[j:j+2],16)for t in colors for j in (0,2,4)])
    return image.crop((int(w)-96,int(h)-96,int(w)+96,int(h)+96)).resize((384,384),Image.Resampling.NEAREST)
def encode(path,var,value):
    raw=json.dumps(value,ensure_ascii=True,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    with path.open('x',encoding='utf8')as f:f.write(var+'='+raw+';\n')
def export_one(a,folder,hits,row,desc,stats,expected):
    ct=src.cut(a.root,row)
    uid=row['id']
    marks=np.asarray(row['marks'])
    origin=np.asarray(row['origin'])
    ctx=dict(id=uid,roll=row['roll'],key=desc['key'],scan=row['scan'],other=desc['shadow'],
             pitch=row['pitch'],origin=row['origin'],marks=row['marks'],axis=desc['axis'],
             side=row.get('side',448),panels={})
    for m,s in stats.items():
        val=expected['metrics']['all']['methods'][m]
        ctx['panels'][m]=dict(done=s['finished'],mesh=s['trace_ok'],read=s['render_ok'],mode=s.get('detail',{}).get('mode','missing'),
                    why=s.get('failure',''),**{name:val[name] for name in ('good','largest','contact','seen','extreme','shared_good')})
    ctx['total']=expected['metrics']['all']['total']
    if ct is None:
        ctx['absent']=True
        return ctx
    primary,other=src.reference(a.root,row,desc)
    fields={m:ev.output(a.root,row,stats[m])for m in ARMS}
    actual,ref,classified=sm.compare(hits,primary,other,desc['axis'],row['pitch'],ct.shape,176,96,fields,False)
    check(actual==expected['metrics'],'Gallery requires original scores')
    for m in ARMS:
        map_picture(ref,classified[m]).save(folder/(m+'-map.png'))
    layers=common(hits,ct,fields,primary)
    native={}
    for m,v in stats.items():
        if not v['trace_ok']:continue
        p=a.root/'trial'/row['roll']/m/str(uid)/'window/native.npz'
        check(sha(p)==v['files']['window/native.npz'],'Native texture changed')
        with np.load(p,allow_pickle=False)as z:
            native[m]=(z['ct'][12],z['valid'])
            check(native[m][0].shape==(384,384),'Texture dimensions')
    span=compare14.window(list(layers.values())+list(native.values()))
    ctx['contrast']=span
    for name,views in [('native',native),('common',layers)]:
        for k,(gray,valid)in views.items():
            render_masked(gray,valid,span).save(folder/(k+'-'+name+'.png'),compress_level=3)
    center=int(np.rint(marks[:,2].mean()))-int(origin[2])
    planes=[center+i for i in OFFSETS if 0<=center+i<len(ct)]
    span=compare14.window([(ct[z],ct[z]>0)for z in planes])
    ctx.update(z=planes,center=center,xy_contrast=span)
    meshes={m:v[0]for m,v in fields.items()}
    meshes['A']=primary
    if other is not None:meshes['B']=other
    lines={}
    for z in planes:
        ix=np.clip((ct[z].astype(float)-span[0])*255/max(1.,span[1]-span[0]),0,255)
        Image.fromarray(ix.astype('u1')).save(folder/(str(z)+'.png'),compress_level=2)
        lines[z]={m:xy(v,z,origin)for m,v in meshes.items()}
    encode(folder/'curves.js','window.SECTIONS['+str(uid)+']',lines)
    return ctx
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',action='store_true')
    for k in ('root','library','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if a.replay:src.use_replay()
    cases=src.registry()
    records=ev.records(a.root,cases)
    other=read(src.REF)['sites']
    hits=sm.Hits(a.library)
    root=a.out
    root.mkdir(exist_ok=True,parents=True)
    study=read(a.root/'score/summary.json')
    check(sha(a.root/'score/config.json')==study['config'],'Changed scores')
    code=sha(Path(__file__))
    cfg=dict(code=code,score=sha(a.root/'score/summary.json'),replay=a.replay,predictions=sha(a.root/'trial/sealed.json'))
    save(root/'source.json',cfg)
    rows=[]
    for name in src.KEYS:
        for row in cases[name]:
            uid=row['id'];folder=root/str(uid)
            check(uid==len(rows),'Case order')
            result=a.root/'score'/(str(uid)+'.json')
            check(study['sites'][str(uid)]==sha(result),'Unmatched result')
            if not folder.exists():
                tmp=outdir(folder)
                data=export_one(a,tmp,hits,row,other[str(uid)],records[uid],read(result))
                files={p.name:sha(p)for p in tmp.iterdir()if p.is_file()}
                save(tmp/'proof.json',dict(item=data,files=files))
                commit(tmp,folder)
            d=read(folder/'proof.json')
            check(d['item']['id']==uid and all(sha(folder/k)==v for k,v in d['files'].items()),'Gallery item changed')
            rows.append(d['item'])
            print(name,uid,len(d['files']),flush=True)
    check(len(rows)==len(study['sites']) and len(rows),'Missing image')
    if not (root/'cases.js').exists():encode(root/'cases.js','window.CASES',rows)
    with (root/'cases.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        header=['done','mesh','read','mode','good','largest','contact','seen','extreme','shared_good','why']
        writer.writerow(['id','scan','region','arm']+header)
        for r in rows:
            for m in ARMS:writer.writerow([r['id'],r['roll'],r['key'],m]+[r['panels'][m][k]for k in header])
    shutil.copyfile(D/'sheet_view.html',root/'index.html')
    print('Gallery complete',len(rows))
if __name__=='__main__':main()
