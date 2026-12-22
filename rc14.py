"""Trace from a local CT, inspect a change, or revisit an uncertain signal. All commands are offline."""
from pathlib import Path
import argparse,json,sys
BASE=Path(__file__).resolve().parent
sys.path[:0]=[str(BASE),str(BASE/'core14'),str(BASE/'legacy13'),str(BASE/'legacy13/upstream')]
def parser():
    p=argparse.ArgumentParser(description=__doc__)
    ops=p.add_subparsers(dest='cmd',required=True)
    def command(name,help,*,ct=False,device=False):
        q=ops.add_parser(name,help=help,description=help)
        q.add_argument('--out',required=True,type=Path,help='Fresh destination directory')
        if ct:
            q.add_argument('--ct',type=Path,required=name!='fill',help='Level-0 Zarr v2 array, local JSON chunk index, NPY or NPZ (ZYX, uint8)')
            group=q.add_mutually_exclusive_group()
            group.add_argument('--origin',nargs=3,type=int,metavar=('X','Y','Z'),help='Absolute XYZ of array element [0,0,0]')
            group.add_argument('--bounds',nargs=6,type=int,metavar=('X0','Y0','Z0','X1','Y1','Z1'),help='Zarr crop with exclusive upper bounds')
            if name!='fiber':q.add_argument('--um',type=float,help='Voxel size in micrometres, required when absent in source for CT-based adjustment or recheck')
            if name in ('trace','recheck','follow','panorama','revisit','grow','project','compare'):q.add_argument('--cache-mib',type=int,help='Bound the raw block cache for a sparse JSON region (4 to 4096 MiB)')
        if device or ct:
            q.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
            q.add_argument('--threads',type=int,default=4)
        if name in ('recheck','restore','fill','undo','redo','panorama','review','revise','revisit'):q.add_argument('--mesh',required=True,type=Path,help='Source TIFXYZ directory')
        if name in ('trace','fiber','follow','link','review','revise'):q.add_argument('--marks',required=True,type=Path,help='Ordered absolute XYZ points')
        if name in ('trace','follow','review','revise'):
            q.add_argument('--collection',help='VC3D point collection name, UUID or numeric ID, in ascending point order')
        if name in ('trace','follow'):
            q.add_argument('--volume',help='Register each new grid with this level-zero VC3D volume ID')
        return q
    t=command('trace','Extend a guide on raw CT and export TIFXYZ plus native XY intersections.',ct=True)
    c=command('compare','Compare up to four local TIFXYZ grids in one offline page with native CT and exportable VC3D points.',ct=True)
    c.add_argument('--meshes',type=Path,nargs='+',required=True,help='One to four TIFXYZ directories')
    c.add_argument('--names',nargs='+',help='One short label per mesh')
    c.add_argument('--volume',required=True,help='Level-zero scan ID for these CT data')
    c.add_argument('--xyz',nargs=3,type=float,required=True,metavar=('X','Y','Z'),help='Native XYZ focus point')
    c.add_argument('--size',type=int,default=384,help='Window size in nominal native voxels (even, 96 to 512)')
    c.add_argument('--slices',type=int,default=33,help='Number of stored XY slices (odd, 1 to 65)')
    c.add_argument('--interval',type=int,default=4,help='Slice spacing in native voxels (1 to 32)')
    c.add_argument('--allow-unregistered',action='store_true',help='Supply the volume ID for meshes that have none. Never override a conflicting registration.')
    b=command('grow','Expand from four ordered clicks using intersecting paths. Export TIFXYZ, review flags and a CT window.',ct=True)
    b.add_argument('--marks',required=True,type=Path,help='VC3D collection, absolute XYZ JSON or CSV. Four marks spaced about 16 voxels apart.')
    b.add_argument('--volume',required=True,help='VC3D volume ID')
    b.add_argument('--collection',help='Point collection ID, name or UUID')
    b.add_argument('--width',type=int,default=192,help='Half-width in native voxels, multiples of 16 from 48 to 768')
    b.add_argument('--weights',type=Path,help='Optional pinned numeric V3 weights or a model manifest')
    h=command('project','Propose a reversible edit on an existing two-voxel TIFXYZ using a registered grow result.',ct=True)
    h.add_argument('--mesh',type=Path,required=True,help='Existing TIFXYZ with a level-zero volume ID')
    h.add_argument('--proposal',type=Path,required=True,help='The surface.tifxyz directory from a four-click grow run on the intended sheet')
    s=command('scatter','Unfold one sheet across overlapping CT tiles from dispersed marks. Requires the pinned Scroll Layers checkout.',ct=True)
    s.add_argument('--marks',type=Path,required=True,help='VC3D point collections JSON, absolute XYZ JSON or X,Y,Z CSV')
    s.add_argument('--collection',help='Point collection ID, name or UUID. Required when several are present.')
    s.add_argument('--volume',required=True,help='VC3D volume ID at scale one')
    s.add_argument('--layers',required=True,type=Path,help='Local root of Scroll Layers, revision 3b4d5b3')
    s.add_argument('--weights',type=Path,help='Optional Reader V4 path manifest for a registered ink image')
    s.add_argument('--jobs',type=int,choices=range(1,5),default=3,help='Simultaneous CT tiles')
    s.add_argument('--margin',type=int,default=64,help='Requested margin around the marks in native voxels')
    s.add_argument('--profile',choices=('off','full','half'),default='off',help='Use pinned Ink Slope by default. Full peak and half mean are research controls that lost on large panels.')
    batch=command('queue','Rank four-mark strips on one scan and export a review page with VC3D points. No source edits.',device=True)
    batch.add_argument('--list',type=Path,required=True,help='JSON manifest containing one volume and a list of strips')
    batch.add_argument('--limit',type=int,required=True,help='Number to illustrate for review, 1 through the list length')
    review=command('review','Check a regular ±64 four-mark TIFXYZ for a possible wrong layer. Leaves the surface untouched.',ct=True)
    edit=command('revise','Propose a reversible replacement for a regular ±64 four-mark TIFXYZ.',ct=True)
    for q in [review,edit]:
        q.add_argument('--mode',choices=('legacy','recto'),default='legacy',help='Preserve the earlier review policy or use the new guide-conditioned recto model')
    edit.add_argument('--rapid',action='store_true',help='Optional Numba sampler')
    t.add_argument('--mode',choices=['front','patch','strip','wide','recto'],default='front',help='Advancing front, short rays, overlapping strips, wide 31-region model, or wide recto-depth model')
    t.add_argument('--half-width',type=int,help='Transverse extent per side in voxels. Default 96 in steps of 16. Fixed at 24 for patch or 64 for wide.')
    t.add_argument('--core',action='store_true',help='Experimental profile correction on a complete 256 cubed CUDA crop, front only')
    t.add_argument('--matched',action='store_true',help='Use the alternative model fitted to 31 training regions')
    t.add_argument('--rapid',action='store_true',help='Optional Numba sampler for --mode wide. First call includes compilation.')
    h=command('follow','Grow orthogonally from four marks and return a longer estimate along the same sheet.',ct=True)
    h.add_argument('--mode',choices=('cross','anchored','path','texture','density','appearance','joint','recto','recto-ct','recto-presence','recto-axis'),default='cross',help='The recto variants retain all four marks, with optional CT, presence or direction profiles.')
    h.add_argument('--half-width',type=int,help='Longitudinal half width, 48 to 512 in steps of 16. Default 176, fixed 128 for density, appearance and joint.')
    h.add_argument('--sd2',type=Path,help='Verified Lasagna 128 SD2 checkpoint for appearance or joint')
    h.add_argument('--villa',type=Path,help='Local VILLA root containing the five pinned Python sources')
    u=command('walk','Estimate 1024 native voxels from two directed clicks on five measured XY track sections.')
    u.add_argument('--sections',type=Path,required=True,help='Local five-plane ScrollJoin NPZ at eight-voxel pitch')
    u.add_argument('--marks',type=Path,required=True,help='JSON of two ordered XYZ points in the central section, or N such pairs')
    u.add_argument('--observed',action='store_true',help='Snap to an observed center-plane chord. Preserve an existing sufficiently long trace.')
    u=command('panorama','Sample 21 native planes across a measured TIFXYZ, optionally in both orders with four Readers.',ct=True)
    u.add_argument('--yx',nargs=2,type=float,metavar=('ROW','COL'),help='Continuous mesh coordinates at the output center')
    u.add_argument('--shape',nargs=2,type=int,metavar=('HEIGHT','WIDTH'),default=[896,896],help='Output pixels at native pitch. Multiples of 128, minimum 384')
    u.add_argument('--weights',type=Path,help='Optional Reader folder or JSON manifest')
    u=command('fill','Propose one enclosed gap repair with a reversible patch.',ct=True)
    u.add_argument('--yx',nargs=2,type=int,required=True,metavar=('ROW','COL'),help='Missing node, zero-based')
    u.add_argument('--rule',choices=['auto','geometry','unbounded','tensor'],default='auto',help='Geometry uses Tifxyz Infill only. Tensor adds native CT alignment at pitch 4. Unbounded is for ablation.')
    u=command('restore','Repair a 20-voxel grid and reslice its dense local surface in one run.',ct=True)
    u.add_argument('--yx',nargs=2,type=int,required=True,metavar=('ROW','COL'),help='Missing node in an enclosed gap with surrounding context')
    u.add_argument('--rule',choices=['auto','geometry'],default='auto')
    u.add_argument('--weights',type=Path,help='Optional local four-Reader directory or manifest')
    for name in ['undo','redo']:command(name,'Restore '+('source'if name=='undo'else'adjusted')+' XYZ into a new copy using the receipt.')
    command('fiber','Follow one or more three-point fiber starts (~5 voxel spacing) independently.',ct=True)
    u=command('link','Fit fibers from two clicks. Give three for a manual correction. Use absolute working XYZ, 32 to 154 voxels per span. Native 7.91 um or exploratory 9.6 um.',ct=True)
    u.add_argument('--base-step',type=int,choices=[1,4],default=1,help='For VC3D export, number of level-zero voxels per working voxel. Use 4 with the level-two controls.')
    u.add_argument('--space',help='Exact level-zero coordinate frame. If supplied, also write VC3D geometry JSON.')
    u=command('revisit','Find suspected strokes and retrace each location from two separate four-mark guides.',ct=True)
    u.add_argument('--weights',type=Path,required=True,help='V3 model folder or path manifest, or the verified converted V3 NPZ')
    u.add_argument('--yx',type=float,nargs=2,metavar=('ROW','COL'),help='Window center on the source grid. By default use the chart center')
    u.add_argument('--focus',type=int,nargs=2,metavar=('Y','X'),help='Instead check one specified pixel in the 384-square render')
    u.add_argument('--supplement',type=Path,help='Optional complete local CT index or NPZ for the new guides only')
    u=command('recheck','Retrace from four distant guides around one suspected stroke.',ct=True)
    u.add_argument('--yx',nargs=2,type=float,required=True,metavar=('ROW','COL'),help='Continuous mesh indices, zero-based')
    u.add_argument('--half-extents',type=int,nargs=2,metavar=('X','Y'),help='Optional wider review in native voxels, each extent a multiple of 16')
    approaches=u.add_mutually_exclusive_group()
    approaches.add_argument('--arc',action='store_true',help='Experimental column-spacing control for wide reviews. Can hurt short-track accuracy.')
    approaches.add_argument('--recto',action='store_true',help='Use the recto model on a moving frame at full precision for both traces.')
    u.add_argument('--adaptive',action='store_true',help='Select up to four disjoint guides from measured support, including oblique views. No Reader scores are used.')
    u.add_argument('--weights',type=Path,help='Optional Reader checkpoint directory or JSON manifest for order and offset checks')
    u=command('ordered','Score complete 17-plane stacks in a known reading order. Experimental overlap weighting.',device=True)
    u.add_argument('--weights',type=Path,required=True,help='Local Reader checkpoint directory or JSON manifest')
    u.add_argument('--seconds',type=float,default=60.,help='Planning budget per invocation, not a hard deadline')
    select=u.add_mutually_exclusive_group()
    select.add_argument('--uniform',action='store_true',help='Always average four Readers equally')
    select.add_argument('--agreement',action='store_true',help='Experimental overlap weighting, disabled by default')
    select.add_argument('--progressive',action='store_true',help='First cover the whole input, then add Readers within the requested warm budget')
    u.add_argument('stacks',type=Path,nargs='+',help='Native NPY arrays (17,H,W), uint8. No missing-data masks.')
    q=command('calibrate','Select a Reader plan from separately marked tiles of the same material.',device=True)
    q.add_argument('--weights',type=Path,required=True)
    q.add_argument('tiles',type=Path,nargs='+',help='NPZ with ct, valid, ink, judged and a scalar group name')
    u=command('rank','Rank observed CT windows with budget-based Reader selection.',device=True)
    u.add_argument('--weights',type=Path,required=True,help='Local directory or JSON manifest of Reader checkpoints')
    u.add_argument('--seconds',type=float,default=5.,help='Planning budget over all windows. Does not interrupt running jobs.')
    group=u.add_mutually_exclusive_group()
    group.add_argument('--full',action='store_true',help='Measure four readers in both orders')
    group.add_argument('--auto-order',action='store_true',help='Choose order on one consistently oriented chart. Keep both central checks. No time limit.')
    group.add_argument('--auto-depth',action='store_true',help='Choose order and Reader offsets on one chart. No time limit.')
    group.add_argument('--v3',action='store_true',help='Only V3 in both orders')
    group.add_argument('--stable',action='store_true',help='Use measured whole Reader passes for both depth orders')
    group.add_argument('--orient',action='store_true',help='Pilot one uniformly oriented chart, then average four Readers in the supported order(s). No time limit.')
    group.add_argument('--orient-argus',action='store_true',help='Use two-Reader order pilots, then Argus on the supported order(s). No time limit.')
    group.add_argument('--policy',type=Path,help='A separate calibration policy.json for this material')
    group.add_argument('--progressive',action='store_true',help='Cover both orders then allocate additional Readers using elapsed warm time')
    u.add_argument('tiles',type=Path,nargs='+',help='NPZ tiles with ct (21,384,384), valid (384,384)')
    pick=command('select','Choose the reading order and model weights on one source chart. Use registered 21 x 384 x 384 tiles.',device=True)
    pick.add_argument('--weights',type=Path,required=True,help='Four Reader checkpoints or path manifest')
    pick.add_argument('--finals',type=Path,help='Two official VILLA final seeds')
    pick.add_argument('--transfer',type=Path,help='Three official VILLA scan-transfer seeds')
    pick.add_argument('--tiles',type=Path,nargs='+',required=True,help='NPZ windows, each containing ct and valid')
    pick.add_argument('--method',choices=['selected','adaptive','constant','order','equal'],default='selected',help='Use the frozen choice. Other options are comparison controls.')
    u=command('transfer','Run the three public scan-transfer seeds with spatial mirrors. Use one uniformly oriented chart.',device=True)
    u.add_argument('--models',type=Path,required=True,help='Directory with the three production checkpoints')
    u.add_argument('--window',choices=('whole','flat','measured','global'),default='whole',
                   help='Whole tile, 128-pixel VILLA-style sliding windows, or diagnostic variants with per-patch measured-only normalization or global normalization')
    u.add_argument('--plain',action='store_true',help='Disable spatial mirrors')
    u.add_argument('--pilot-weights',type=Path,help='Optional V3 and Argus pilot weights. If omitted, run both orders.')
    u.add_argument('tiles',type=Path,nargs='+',help='21-plane NPZ tiles with ct and valid')
    u=command('screen','Return threshold crossings of the four-Reader mean with conservative early termination.',device=True)
    u.add_argument('--weights',type=Path,required=True)
    u.add_argument('--cutoff',type=float,default=.8)
    u.add_argument('--batch-size',type=int,default=8,help='Tiles to schedule together (1 to 16). Reader batches always contain two items.')
    u.add_argument('tiles',type=Path,nargs='+')
    return p
def main(a):
    if a.cmd not in ('trace','follow')or a.volume is None:return dispatch(a)
    from io14 import ensure,_legacy_meta
    ensure(a.volume.strip()==a.volume and 0<len(a.volume)<=128 and a.volume.isprintable()
           and '/'not in a.volume and chr(92)not in a.volume,'Invalid level-zero volume ID')
    # Use the same scoped registration mechanism as the existing revision writer.
    meta=dict(volume=a.volume,coordinates=dict(volume_uuid=a.volume,scale_factor=1.))
    token=_legacy_meta.set(meta)
    try:return dispatch(a)
    finally:_legacy_meta.reset(token)
def dispatch(a):
    from io14 import ensure,ct_input
    ensure(not a.out.exists()and not a.out.is_symlink(),'Specify an unused output path')
    if a.cmd in ('undo','redo'):
        from mesh_change14 import reverse
        return reverse(a.mesh,a.out,a.cmd=='redo')
    if a.cmd=='walk':
        from route14 import command
        return command(a.sections,a.marks,a.out,a.observed)
    import torch
    device=('cuda'if torch.cuda.is_available()else'cpu')if a.device=='auto'else a.device
    ensure(device=='cpu'or torch.cuda.is_available(),'No CUDA device available')
    ensure(1<=a.threads<=128,'Choose 1 to 128 threads')
    torch.set_num_threads(a.threads)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    if a.cmd=='queue':
        from queue14 import run
        return run(a,device)
    if a.cmd=='calibrate':
        from calibrate14 import calibration
        return calibration(a.tiles,a.weights,a.out,device)
    if a.cmd=='select':
        from family_select import run
        return run(a,device)
    if a.cmd=='rank'and (a.auto_order or a.auto_depth):
        from automatic14 import run
        return run(a.tiles,a.weights,a.out,device,a.auto_order)
    if a.cmd=='rank'and (a.orient or a.orient_argus):
        from orient14 import run
        return run(a.tiles,a.weights,a.out,device,a.orient_argus)
    if a.cmd=='rank'and a.policy:
        from calibrate14 import run
        return run(a.policy,a.tiles,a.weights,a.out,device,a.seconds)
    if a.cmd=='rank'and a.stable:
        from stable14 import run
        return run(a.tiles,a.weights,a.out,device,a.seconds)
    if a.cmd in ('ordered','rank')and a.progressive:
        from budget14 import run
        return run(a.stacks if a.cmd=='ordered'else a.tiles,a.weights,a.out,device,a.seconds,a.cmd=='ordered')
    if a.cmd=='ordered':
        from ordered14 import run
        return run(a.stacks,a.weights,a.out,device,a.seconds,a.uniform,a.agreement)
    if a.cmd=='rank':
        from ink14 import rank
        return rank(a.tiles,a.weights,a.out,device,a.seconds,a.full,a.v3)
    if a.cmd=='screen':
        from screen14 import files_cmd
        return files_cmd(a.tiles,a.weights,a.out,device,a.cutoff,a.batch_size)
    if a.cmd=='transfer':
        from transfer14 import run
        return run(a.tiles,a.models,a.out,device,a.pilot_weights,a.window,not a.plain)
    import geometry14 as g
    if a.cmd in ('trace','follow','review','revise'):
        from scatter_action import points
        guide=points(a.marks,a.collection)
    if a.ct is None:
        ensure(a.cmd=='fill'and a.rule=='geometry'and a.origin is None and a.bounds is None,'Provide --ct or explicitly select --rule geometry')
        data=None
    else:
        if a.cmd=='trace'and a.cache_mib is not None:
            ensure(a.mode=='front'and not a.core,'The block cache is for plain advancing fronts and rechecks')
        data=ct_input(a.ct,a.origin,a.bounds,getattr(a,'cache_mib',None))
    if a.cmd=='fill':return g.fill(data,a.mesh,a.yx,a.out,device,a.um,a.rule)
    if a.cmd=='grow':
        from expand14 import command
        return command(data,a,device)
    if a.cmd=='project':
        from mesh_change14 import run
        return run(data,a)
    if a.cmd=='compare':
        from compare14 import run
        return run(data,a)
    if a.cmd=='scatter':
        from scatter_action import command
        return command(data,a,device)
    if a.cmd in ('trace','review','revise') and a.mode=='recto':
        from recto_action import command
        ensure(not getattr(a,'rapid',False),'The recto model has its own sampler. Omit --rapid.')
        if a.cmd=='trace':
            ensure(not a.core and not a.matched and a.half_width in (None,64),'Recto uses a fixed ±64 span and its own weights')
        def proposal(folder):
            return command(a.cmd,data,guide,getattr(a,'mesh',None),folder,device,a.um)
        if a.cmd=='revise':
            from review_state14 import revise
            return revise(a.mesh,a.out,proposal)
        return proposal(a.out)
    if a.cmd=='review':
        from review14 import command
        return command(data,guide,a.mesh,a.out,device)
    if a.cmd=='revise':
        from revise14 import command
        from io14 import preserve_volume
        from review_state14 import revise
        with preserve_volume(a.mesh):
            return revise(a.mesh,a.out,lambda folder:command(data,guide,a.mesh,folder,device,a.rapid,a.um))
    if a.cmd=='follow':
        if a.mode.startswith('recto'):
            from along14 import command
            ensure(a.half_width in (None,128),'Longitudinal recto follows 128 voxels per side')
            return command(data,guide,a.out,device,a.um,a.mode,a.villa,a.sd2)
        profiles=a.mode in ('density','appearance','joint')
        width=(128 if profiles else 176)if a.half_width is None else a.half_width
        if profiles and a.device=='auto':device='cpu'
        return g.follow(data,guide,a.out,device,a.um,a.mode,width,a.villa,a.sd2)
    if a.cmd=='revisit':
        from revisit14 import run
        return run(data,a,device)
    if a.cmd=='panorama':
        from panorama14 import run
        return run(data,a.mesh,a.out,device,a.um,a.weights,a.shape,a.yx)
    if a.cmd=='restore':
        from restore14 import restore
        return restore(data,a.mesh,a.yx,a.out,device,a.um,a.weights,a.rule)
    if a.cmd=='fiber':return g.fiber(data,g.operators(a.marks),a.out,device)
    if a.cmd=='link':
        from paired_cli14 import run
        return run(data,g.operators(a.marks),a.out,device,a.space,a.um,a.base_step)
    if a.cmd=='trace':
        ensure(not a.core or a.mode=='front','Use --core with --mode front')
        fixed={'patch':24,'wide':64}.get(a.mode)
        width=(fixed or 96)if a.half_width is None else a.half_width
        ensure(fixed is None or width==fixed,'Incompatible half-width for this fixed-ray mode')
        return g.trace_cmd(data,guide,a.out,a.mode,width,device,a.matched or a.mode=='wide',a.core,a.um,a.rapid)
    import recheck14
    reader=None
    if a.weights:
        from ink14 import engines,checkpoints
        reader=engines(checkpoints(a.weights,['v3']),device,False)['v3']
    result=recheck14.recheck(data,a.mesh,a.yx,a.out,device,a.um,reader,a.half_extents,a.arc or a.recto,a.adaptive,recto=a.recto)
    return {k:v for k,v in result.items()if k!='views'}|{'views':[{k:v for k,v in r.items()if k!='marks'} for r in result['views']]}
if __name__=='__main__':
    args=parser().parse_args()
    try:print(json.dumps(main(args),allow_nan=False,indent=2))
    except (OSError,KeyError,ValueError,ArithmeticError,RuntimeError)as exc:
        print(f'RC14 stopped: {exc}',file=sys.stderr)
        sys.exit(2)
