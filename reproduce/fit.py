"""Train the main 51-region guide, its same-budget control, or the optional occupancy head."""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs import *
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
import rectify

def feature_model(folder):
    import fiber_setup as api
    for name,h in META['fiber'].items():
        require(sha(folder/name)==h,'Missing or changed official fiber model '+name)
    api.F=folder.resolve()
    return api.loadnet(),api.planes
def prepare(args,regions):
    panel,grow=locate(args.scroll_trace)
    from surface_spatial_data import extra_guides
    root=args.work
    if args.plain:network=None
    else:
        require(args.fiber is not None,'Supply the official segmentation checkpoint and plans in --fiber')
        network,infer=feature_model(args.fiber)
    for code in regions:
        dest=root/'charts'/code
        done=dest/'finish.json'
        if done.exists():
            prior=json.loads(done.read_bytes())
            require(prior.get('plain')==args.plain,'Use a separate folder for the no-fiber run')
            for k,h in prior['hashes'].items():require(sha(dest/k)==h,'Prepared chart mismatch')
            continue
        dest.mkdir(parents=True,exist_ok=True)
        ct=cube(args.cubes,code,'volume',args.fetch);label=cube(args.cubes,code,'mask',args.fetch)
        f=infer(network,ct)if network is not None else None
        if args.prior:
            store=root/'fcache'/(code+'.npy');store.parent.mkdir(exist_ok=True)
            if not store.exists():
                with store.open('xb')as fp:np.save(fp,f)
            require(np.array_equal(np.load(store,allow_pickle=False),f),'Prepared feature mismatch')
        guides=[*panel.guides(label),*extra_guides(label)]
        files={}
        for j,(key,rail)in enumerate(guides):
            profile,g,_,n=grow.grow(ct,rail,24,2,comparisons=True)
            x=rectify.raw(ct,f,g,n);z=rectify.guides(rail,g,n,profile)
            raw=panel.labels_at(label,g[...,None,:]+np.arange(-32,33)[:,None]*n)
            y=np.where(raw==key,2,np.where(raw>0,1,np.where(raw==0,0,-1))).astype('i1')
            path=dest/f'{j:03}.npz'
            if not path.exists():
                with path.open('xb')as fp:np.savez(fp,x=x,y=y,z=z)
            with np.load(path,allow_pickle=False)as u:require(all(np.array_equal(u[k],v)for k,v in [('x',x),('y',y),('z',z)]),'Chart changed')
            files[path.name]=sha(path)
            if args.probe:break
        note(done,dict(region=code,charts=len(files),plain=args.plain,hashes=files,probe=args.probe))
        print(code,len(files),flush=True)

def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    groups=check()
    require(not(args.prior and args.plain),'Choose a single recipe')
    require(torch.cuda.is_available(),'Training requires CUDA')
    regions=(groups['original31']if args.plain else groups['added20']if args.prior else groups['added20']+groups['original31'])
    if args.probe:regions=regions[:1]
    if args.stage in ('prepare','both'):
        prepare(args,regions)
        if args.stage=='prepare':return
    n=0
    for code in regions:
        d=args.work/'charts'/code
        record=json.loads((d/'finish.json').read_bytes())
        require(args.plain==record['plain']and args.probe==record['probe'],'Use a new training directory')
        require(set(p.name for p in d.glob('*.npz'))==set(record['hashes']),'Unexpected charts')
        for name,h in record['hashes'].items():require(sha(d/name)==h,'Changed chart')
        n+=record['charts']
    if not (args.plain or args.prior or args.probe):require(n==7424,'Wrong training cohort')
    if args.prior:
        locate(args.scroll_trace)
        import occupancy_fit
        occupancy_fit.run(args.work,args.cubes,regions,1 if args.probe else 2000)
    else:
        import guide_fit
        guide_fit.D=args.work;guide_fit.sets=regions
        guide_fit.train(1 if args.probe else 16000)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cubes',type=Path,required=True)
    p.add_argument('--scroll-trace',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--fiber',type=Path)
    p.add_argument('--stage',choices=['prepare','train','both'],default='both')
    p.add_argument('--plain',action='store_true',help='Use only 31 training cubes with two auxiliary channels zeroed')
    p.add_argument('--prior',action='store_true',help='Train the optional occupancy head using the 20 development cubes')
    p.add_argument('--fetch',action='store_true',help='Explicitly allow downloading missing public NRRDs after accepting the data terms')
    p.add_argument('--probe',action='store_true',help='Check a single chart and a single update. Not for deployment.')
    run(p.parse_args())
