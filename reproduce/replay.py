"""Reproduce the four-mark comparison from native NRRDs and a local Scroll Trace checkout."""
from pathlib import Path
import sys,argparse,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs import *
import torch
import sheet,guidenet

def marks(args,groups,panel):
    for k in groups:
        a=cube(args.cubes,k,'mask',args.fetch)
        lines=np.stack([q for _,q in panel.guides(a)])
        with (args.out/(k+'-marks.npy')).open('xb')as f:np.save(f,lines)

@torch.inference_mode()
def predict(args,groups,grow):
    names=['plain31'if args.matched else'native-guide']
    if args.both:names=['native-guide','plain31']
    models={key:guidenet.load(BASE/'core14'/key/'guide-16000.npz',args.device)for key in names}
    if args.with_v5:
        import surface_spatial as upstream
        import cv2
        cv2.setNumThreads(1)
        fixed=upstream.fitted()
        cfg=upstream.configuration()
    hashes={}
    for k in groups:
        ct=cube(args.cubes,k,'volume',args.fetch)
        seed=np.load(args.out/(k+'-marks.npy'),allow_pickle=False)
        data={}
        start=time.perf_counter()
        for j,rail in enumerate(seed):
            for key,net in models.items():
                # The independent 31-cube sensitivity run used cuDNN TF32.
                # The primary model and the upstream CPU reference did not.
                torch.backends.cudnn.allow_tf32=(key=='plain31' and not args.full_precision)
                try:data[key+str(j)]=sheet.trace(ct,rail,net,cost=16.)
                finally:torch.backends.cudnn.allow_tf32=False
            if args.with_v5:
                profile,b,_,n=grow.grow(ct,rail,24,2,comparisons=True)
                data['v5'+str(j)]=upstream.track_surface(ct,profile,b,n,24,2,model=fixed,decoder=cfg)
        p=args.out/(k+'.npz')
        with p.open('xb')as f:np.savez(f,**data)
        hashes[k]=sha(p)
        print(k,len(seed),'guides',round(time.perf_counter()-start,2),'s',flush=True)
    note(args.out/'predictions.json',dict(hashes=hashes,arms=names+(['v5']if args.with_v5 else[]),device=args.device,
         matched_tf32=args.device=='cuda'and 'plain31'in names and not args.full_precision))

def grade(args,groups,panel,grow):
    checks=json.loads((args.out/'predictions.json').read_text(encoding='utf8'))
    cols=['target','other','unlabeled','outside']
    counts={key:[]for key in checks['arms']}
    for k in groups:
        p=args.out/(k+'.npz')
        require(sha(p)==checks['hashes'][k],'Prediction integrity error')
        ct=cube(args.cubes,k,'volume')
        labels=cube(args.cubes,k,'mask')
        seed=np.load(args.out/(k+'-marks.npy'),allow_pickle=False)
        rows={key:np.zeros(4,'i8')for key in checks['arms']}
        with np.load(p,allow_pickle=False)as z:
            for j,(sheet_id,rail)in enumerate(panel.guides(labels)):
                require(np.array_equal(rail,seed[j]),'Guide mismatch')
                b,n=grow.seed_grid(ct,rail,24,2)
                keep=panel.eligible_rays(labels,sheet_id,b,n)
                for key in checks['arms']:
                    xyz=z[key+str(j)]
                    require(xyz.shape==b.shape,'Different ray count')
                    v=panel.labels_at(labels,xyz)[keep]
                    rows[key]+=np.array([(v==sheet_id).sum(),((v>0)&(v!=sheet_id)).sum(),(v==0).sum(),(v<0).sum()])
            require(j+1==len(seed),'Omitted guide')
        for key,s in rows.items():counts[key].append(dict(cube=k,guides=len(seed),**dict(zip(cols,s.tolist()))))
    result={}
    for name,items in counts.items():
        totals={k:sum(x[k]for x in items)for k in ['guides',*cols]}
        totals['rays']=sum(totals[k]for k in cols)
        if len(groups)==13:require(totals['guides']==831 and totals['rays']==569337,'Incomplete manifest')
        result[name]=dict(total=totals,by_cube=items)
        print(name,totals)
    note(args.out/'results.json',result)
def run(a):
    groups=check()['test']
    if a.first:groups=groups[:1]
    panel,grow=locate(a.scroll_trace)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not a.score_only:
        a.out.mkdir(parents=True)
        marks(a,groups,panel)
        predict(a,groups,grow)
    grade(a,groups,panel,grow)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cubes',type=Path,required=True)
    cli.add_argument('--scroll-trace',type=Path,required=True)
    cli.add_argument('--fetch',action='store_true',help='Explicitly allow downloading missing public NRRDs after accepting the data terms')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--with-v5',action='store_true',help='Also run the upstream CPU v5 predictor in this checkout')
    cli.add_argument('--full-precision',action='store_true',help='Disable TF32 also for the secondary 31-cube sensitivity model')
    cli.add_argument('--score-only',action='store_true',help='Score a sealed predictions folder with no results.json')
    cli.add_argument('--first',action='store_true',help='Quick check using one out of 13 test cubes')
    group=cli.add_mutually_exclusive_group()
    group.add_argument('--matched',action='store_true')
    group.add_argument('--both',action='store_true')
    cli.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    run(cli.parse_args())
