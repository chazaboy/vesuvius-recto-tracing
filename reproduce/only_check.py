"""Verify identical training samples and stochastic augmentations in the two extra training runs."""
from pathlib import Path
import sys,argparse,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import only_fit as direct,axiswide_fit as mix
from only_fit import torch,np,base,guidenet,read,sha,require,lock,BASE
def record(rng,pack,bank,ds):
    n=len(pack[2])
    if bank is not None:
        mix.batch(pack,bank,rng,np.array([0,n-1]),mode='axis')
    else:direct.batch(pack,rng,np.array([0,n-1]),True)
    net=guidenet.load(BASE/'core14/wide-5200.npz','cuda').train().requires_grad_(True)
    result=[]
    for i in range(12):
        idx=rng.integers(n,size=2)
        x,z,y=direct.batch(pack,rng,idx)if bank is None else mix.batch(pack,bank,rng,idx)
        if bank is None:require(not x[:,1:].any(),'Unexpected fiber channel')
        result.append(dict(ids=idx.tolist(),first=[hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()for t in (x[:,0],z,y)]))
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('scroll-trace','cubes','work','out','fit'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.fetch=a.probe=False
    direct.device_setup()
    seed=231422
    torch.manual_seed(seed)
    pack=base.bank(a)
    base.test_bank(pack,a)
    s=torch.cuda.get_rng_state()
    fields=mix.arrange(a,31)
    require(torch.equal(s,torch.cuda.get_rng_state()),'RNG changed during data transfer')
    left=record(np.random.default_rng(seed),pack,fields,False)
    torch.cuda.set_rng_state(s)
    right=record(np.random.default_rng(seed),pack,None,True)
    require(left==right and left[0]==read(a.fit/'train/first.json'),'Mismatched training data')
    lock(a.fit/'match.json',dict(first=left,records=[sha(p/'train/config.json')for p in [a.out,a.fit]],check=sha(Path(__file__))))
    print('First 24 nominal guides, cropped CT and conditioning tensors matched exactly.')
if __name__=='__main__':main()
