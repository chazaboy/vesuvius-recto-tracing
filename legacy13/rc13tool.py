"""RC13 offline surface proposals and versioned VC3D overlays. All outputs are new."""
from pathlib import Path
import sys
BASE=Path(__file__).resolve().parent
sys.path[:0]=[str(BASE),str(BASE/'upstream')]
import argparse, hashlib, json
import numpy as np
from scipy import ndimage as nd
from inkrefresh.io import load_mesh, Volume, digest
from inkrefresh.core import View
from inkrefresh.continuous import ContinuousSession
from vc3d_link.projection import Projection, verify_volume
from demand13 import DemandReader
from bank13 import proposal

class M7:
    def __init__(self,raw,origin):
        if raw.dtype!=np.uint8 or raw.ndim!=3 or min(raw.shape)<2:raise ValueError('Expected ZYX uint8 binary mask')
        self.raw=raw
        self.origin=np.array(origin,dtype='i8')
    def at(self,xyz):
        q=np.moveaxis((xyz.astype('f8')/4-self.origin)[...,::-1],-1,0)
        return nd.map_coordinates(self.raw,q,order=1,prefilter=False,mode='constant',cval=np.nan,output='f4')/255

def source(path):
    g,step=load_mesh(path)
    if (Path(path)/'mask.tif').exists():
        raise ValueError('Mesh uses a separate mask. Do not infer missing positions from a semantic mask.')
    if step!=20:raise ValueError('The hole model requires 20 voxel mesh pitch')
    if not np.isfinite(g).all() or not ((g>0).all(2)|(g==-1).all(2)).all():
        raise ValueError('Need positive XYZ and (-1,-1,-1) for missing cells')
    return g,(g>0).all(2)
def propose(path,raw,origin,out,mode='rc13'):
    import patches
    from fair import enclosed
    a,v=source(path)
    if out.exists() or out.suffix!='.npz':raise ValueError('Supply a fresh patch.npz')
    field=M7(np.load(raw,mmap_mode='r',allow_pickle=False),origin)
    for z in field.raw:
        if ((z!=0)&(z!=255)).any():raise ValueError('Supply a measured binary M7 mask, values 0/255')
    h=enclosed(v)
    if mode=='rc13':b,keep,geometry_only=proposal(a.astype('f8'),v,h,field)
    else:
        b,keep=patches.repair(a.astype('f8'),v,h,field)
        geometry_only=np.zeros_like(v)
    b=b.astype('f4')
    yx=np.argwhere(keep)
    labs,n=nd.label(h)
    with out.open('xb')as f:
        np.savez(f,yx=yx,before=a[keep],after=b[keep],geometry_only=geometry_only[keep],shape=a.shape,grid_sha256=digest(a.tobytes()))
    return {'holes':n,'proposed':len(set(labs[keep])),'new_vertices':len(yx),'geometry_only':int(geometry_only.sum()),'inspection_required':True}

def write_mesh(out,g,original,receipt):
    from PIL import Image
    if out.exists() or out.suffix!='.tifxyz' or not out.stem:raise ValueError('Choose a new .tifxyz')
    out.mkdir()
    for k,ax in enumerate('xyz'):Image.fromarray(g[...,k].astype('f4')).save(out/(ax+'.tif'))
    v=(g>0).all(-1)
    meta=dict(format='tifxyz',type='seg',scale=[.05,.05],uuid=out.stem,bbox=[g[v].min(0).tolist(),g[v].max(0).tolist()])
    (out/'meta.json').write_text(json.dumps(meta),encoding='utf8')
    (out/'rc13.json').write_text(json.dumps(receipt),encoding='utf8')
    if not np.array_equal(source(out)[0],g):raise ValueError('Mesh readback failed')
    return {'sha256':digest(g.tobytes()),'source':original.name,'mesh':out.name}
def apply_one(src,patch,y,x,out):
    from fair import enclosed,geometry_check
    from collision import reject_contacts
    import patches
    a,v=source(src);labels,n=nd.label(enclosed(v))
    if not (0<=y<v.shape[0] and 0<=x<v.shape[1] and labels[y,x]):raise ValueError('Select one enclosed gap')
    include=labels==labels[y,x]
    with np.load(patch,allow_pickle=False)as f:
        if str(f['grid_sha256'])!=digest(a.tobytes())or not np.array_equal(f['shape'],a.shape):raise ValueError('wrong source')
        yx=f['yx']
        if yx.dtype.kind not in 'iu' or yx.ndim!=2 or yx.shape[1]!=2 or (yx<0).any() or (yx>=v.shape).any():raise ValueError('invalid coordinates')
        q=include[tuple(yx.T)]
        if q.sum()!=include.sum():raise ValueError('no complete proposal here')
        before=f['before'][q]; after=f['after'][q]
        kind='geometry alone' if 'geometry_only' in f and f['geometry_only'][q].any() else 'M7 or legacy'
        yx=yx[q]
    if before.shape!=after.shape or after.shape!=(len(yx),3) or not (after>0).all():raise ValueError('invalid proposal')
    b=patches.apply(a,yx,before,after)
    if not np.isfinite(b).all()or geometry_check(b,v,include)[1]or reject_contacts(b,v,include)[1]:
        raise ValueError('unsafe geometry')
    receipt=dict(status='candidate only',evidence=kind,original=digest(a.tobytes()),result=digest(b.tobytes()),yx=yx.tolist(),before=before.tolist(),after=b[tuple(yx.T)].tolist())
    return write_mesh(out,b,src,receipt)
def revert(src,out):
    import patches
    a,v=source(src)
    q=json.loads((src/'rc13.json').read_bytes())
    if q['result']!=digest(a.tobytes()):raise ValueError('mesh has changed since preview')
    b=patches.apply(a,np.asarray(q['yx']),np.asarray(q['before'],dtype='f4'),np.asarray(q['after'],dtype='f4'),reverse=True)
    if digest(b.tobytes())!=q['original']:raise ValueError('rollback digest failed')
    return write_mesh(out,b,src,dict(status='restored coordinates',original=q['original']))
def run_overlay(args):
    from reader.frozen_reader import ReaderV3
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    reader=ReaderV3(args.weights,device=args.device)
    if args.mode=='D6':
        from depth12 import Preview
        branch=Preview(reader,'D6')
    else:branch=reader if args.mode=='rc11' else DemandReader(reader,args.mode)
    vol=Volume(args.ct,cache_mib=768)
    meta=dict(zip(('slices','height','width'),map(int,vol.shape)))
    meta.update(uuid=args.volume_id,voxelsize=args.pitch)
    proj=Projection();engine=None
    if min(args.roi[2:])<384 or not 8<=args.pitch<=10:raise ValueError('Need a >=384 px ROI and an 8-10 um scan')
    args.out.mkdir()
    for j,src in enumerate(args.mesh):
        g,step=load_mesh(src)
        grid=digest(g.tobytes())
        view=View(*args.roi,step,radius=8 if args.mode=='rc11' else 10,direction=args.direction)
        if engine is None:engine=ContinuousSession(vol,view,branch,allow_partial=True)
        elif engine.view!=view:raise ValueError('new chart scale')
        fired=getattr(branch,'fired',0); calls=getattr(branch,'calls',0)
        stats=engine.update(g)
        stats['refined_windows']=getattr(branch,'fired',0)-fired
        stats['forward_calls']=stats['forwards'] if args.mode=='rc11' else branch.calls-calls
        if not engine.ink_valid.any():raise ValueError('No fully supported 384x384 ink window')
        uid=f'{args.out.name}_{j:03d}_{args.mode}'
        dst=args.out/(uid+'.zarr')
        proof=proj.write(dst,g,view,engine.ink,engine.ink_valid,meta,uid)
        verify_volume(vol)
        if grid!=digest(load_mesh(src)[0].tobytes()):raise ValueError('surface changed, reject result')
        np.savez(args.out/(uid+'.npz'),score=engine.ink,coverage=engine.ink_valid)
        receipt=dict(snapshot=grid,ct=args.volume_id,model=reader.weight_sha256,algorithm=args.mode,stats=stats,
                     overlay=proof['chunks_sha256'],map=proof['score_sha256'],recommended_for_review_only=True)
        with (args.out/(uid+'.accepted.json')).open('x')as fp:json.dump(receipt,fp)
        print(uid,stats['forwards'],int(engine.ink_valid.sum()),flush=True)
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest='command',required=True)
    for name in ['propose','apply','undo','preview']:
        p=commands.add_parser(name)
        if name!='preview':p.add_argument('mesh',type=Path)
        if name=='propose':
            p.add_argument('m7',type=Path)
            p.add_argument('--mode',choices=['rc12','rc13'],default='rc13')
            p.add_argument('--origin',nargs=3,type=int,required=True,metavar=('X','Y','Z'))
        if name=='apply':
            p.add_argument('patch',type=Path)
            p.add_argument('yx',type=int,nargs=2)
        if name=='preview':
            p.add_argument('ct',type=Path)
            p.add_argument('weights',type=Path)
            p.add_argument('--volume-id',required=True)
            p.add_argument('--pitch',required=True,type=float)
            p.add_argument('--mesh',type=Path,nargs='+',required=True)
            p.add_argument('--roi',nargs=4,type=int,required=True)
            p.add_argument('--direction',type=int,choices=[-1,1],required=True)
            p.add_argument('--mode',choices=['rc11','D3o','D6','D6_v2','rc12','rc13'],default='rc11')
            p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
        p.add_argument('--out',type=Path,required=True)
    a=cli.parse_args()
    if a.command=='propose':print(propose(a.mesh,a.m7,a.origin,a.out,a.mode))
    if a.command=='apply':print(apply_one(a.mesh,a.patch,*a.yx,a.out))
    if a.command=='undo':print(revert(a.mesh,a.out))
    if a.command=='preview':run_overlay(a)
if __name__=='__main__':main()
