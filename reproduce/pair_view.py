"""Generate a shared XY section and native texture comparisons from local CT and TIFXYZ data."""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs import *
from io14 import read_mesh,ct_input,save,outdir,commit
from inspect14 import xy_crop,gray,sample,section
from PIL import Image,ImageDraw
PALETTE=['#ffa543','#60c4ff','#20e9b0','#ee84e1']
def project(candidates,level,xy0,sz,color,scale=3):
    lines=section(candidates,level)
    size=tuple(int(v*scale)for v in sz)
    canvas=Image.new('RGBA',size)
    draw=ImageDraw.Draw(canvas)
    for p in (lines-xy0+.5)*scale:
        draw.line([tuple(v)for v in p],fill=color,width=max(2,round(scale*.95)))
    return canvas,int(len(lines))
def render(data,meshes,point,dest,size=360,scale=3):
    require(1<=len(meshes)<=len(PALETTE),'One to four surfaces')
    ct,org,v=data
    h,mask,xy,z=xy_crop(ct,org,np.asarray(point),size,v)
    require(mask.any(),'Empty cross section')
    raw=gray(h,mask)
    raw.save(dest/'raw.png')
    fused=raw.resize((raw.width*scale,raw.height*scale),Image.Resampling.NEAREST).convert('RGBA')
    out=dict(z=z,start_xy=xy.tolist(),width=raw.width,height=raw.height,scale=scale,series=[],query=list(map(float,point)))
    allplanes=[];values=[]
    for g in meshes:
        require(g.ndim==3 and g.shape[-1]==3 and g.size<36000000,'Need a local H x W x XYZ surface')
        texture,m=sample(data,g,(np.isfinite(g)&(g>=0)).all(-1))
        allplanes.append((texture,m))
        values.append(texture[m])
    values=np.concatenate(values)
    require(len(values)>0,'No texture samples inside the CT')
    span=np.percentile(values,[.5,99.5])
    out['intensity_window']=span.tolist()
    for i,(g,(t,m))in enumerate(zip(meshes,allplanes)):
        gray(t,m,span).save(dest/f'texture-{i}.png')
        alpha,n=project(g,z,xy,raw.size,PALETTE[i],scale)
        alpha.save(dest/f'lines-{i}.png')
        fused.alpha_composite(alpha)
        out['series'].append(dict(nodes=int(m.sum()),segments=n,color=PALETTE[i],shape=list(m.shape)))
    fused.convert('RGB').save(dest/'overlay.png')
    save(dest/'section.json',out)
    return out
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ct',required=True,type=Path)
    s=cli.add_mutually_exclusive_group()
    s.add_argument('--origin',type=int,nargs=3)
    s.add_argument('--bounds',type=int,nargs=6)
    cli.add_argument('--point',type=float,nargs=3,required=True,help='One common measurement in absolute XYZ')
    cli.add_argument('--mesh',type=Path,action='append',required=True,help='Repeat for another surface in the same frame')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--size',type=int,default=360)
    a=cli.parse_args()
    require(32<=a.size<=1600,'Choose a small section')
    inp=ct_input(a.ct,a.origin,a.bounds,256 if a.ct.suffix=='.json'else None)
    shapes=[read_mesh(path)[0]for path in a.mesh]
    d=outdir(a.out)
    print(render(inp,shapes,a.point,d,a.size))
    if hasattr(inp[0],'verify'):inp[0].verify()
    commit(d,a.out)
