"""Stream a protected local mesh to the optional external VILLA helper. No download."""
import subprocess,os,struct,sys
from pathlib import Path
import numpy as np
class Solver:
    def __init__(self,path,variant,bin_dir=None):
        if variant not in ('Koiter','Inpaint'):raise ValueError('Unknown variant')
        self.variant=variant
        p=Path(path).resolve(strict=True)
        if not p.is_file():raise ValueError('Compile the trusted local helper first')
        env=os.environ.copy()
        if bin_dir is not None:
            env['PATH']=str(Path(bin_dir).resolve(strict=True))+os.pathsep+env['PATH']
        env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        self.worker=subprocess.Popen([str(p),variant],stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=p.parent,env=env)
    def read(self,n):
        x=self.worker.stdout.read(n)
        if len(x)!=n:raise OSError('Incomplete reply, exit code '+str(self.worker.poll()))
        return x
    def solve(self,grid,mask,data=None):
        if sys.byteorder!='little':raise ValueError('Use a little-endian host')
        g=np.require(grid,dtype='<f4',requirements=['C'])
        if not (g.ndim==3 and g.shape[2]==3 and min(g.shape[:2])>=3 and max(g.shape[:2])<=256
           and np.isfinite(g).all()and np.all(g[mask]==-1)and np.all(g[~mask]>0)):
            raise ValueError('Expected positive XYZ, explicit -1 holes and dimensions 3..256')
        self.worker.stdin.write(struct.pack('<ii',*g.shape[:2])+g.tobytes())
        self.worker.stdin.flush()
        count=struct.unpack('<i',self.read(4))[0]
        out=np.frombuffer(self.read(g.nbytes),'<f4').reshape(g.shape)
        if not np.array_equal(out[~mask],g[~mask])or not np.isfinite(out).all():
            raise ArithmeticError('Edited bank or nonfinite output')
        if count!=int(mask.sum()):return
        if (out<=0).any():raise ArithmeticError('Invalid measurement')
        return out.copy()
    def close(self):
        self.worker.stdin.close()
        result=self.worker.wait(timeout=12)
        self.worker.stdout.close()
        if result:raise RuntimeError('Helper exited '+str(result))
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
def check(path,bin_dir):
    y,x=np.indices((61,61),dtype='f4')
    mask=(abs(x-30)<20)&(abs(y-30)<20)
    for mode in ('Inpaint','Koiter'):
        with Solver(path,mode,bin_dir)as solve:
            for curve in (0.,.001):
                g=np.stack([50+x*4,270+y*4,300+curve*((x-30)*4)**2],axis=2)
                original=g.copy();g[mask]=-1
                out=solve.solve(g,mask)
                if out is None:raise ArithmeticError('Rejected synthetic example')
                d=np.linalg.norm(out-original,axis=-1)
                print(mode,'plane'if not curve else 'curved','worst',float(d.max()),flush=True)
                if curve==0 and d.max()>.5:raise ArithmeticError('Plane error')
            g=original.copy();edge=x==0;g[edge]=-1
            if solve.solve(g,edge)is not None:raise ArithmeticError('Extrapolated an open edge')
            tiny=original[21:40,21:40].copy()
            m=mask[21:40,21:40].copy()
            m[:]=False
            m[5:14,5:14]=True
            tiny[m]=-1.
            test=solve.solve(tiny,m)
            if (test is None)!=(mode=='Koiter'):raise ArithmeticError('Unexpected seven-cell margin behavior')
if __name__=='__main__':check(sys.argv[1],sys.argv[2]if len(sys.argv)>2 else None)
