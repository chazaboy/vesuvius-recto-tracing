"""Reproject the most recent local probability field onto the initial lattice."""
import numpy as np
from scipy import ndimage as nd
from tracking import local_peak
from span14 import DEPTH
import sheet

class Field:
    def __init__(self,g):
        self.local=np.zeros((*g.shape[:2],129,2),'f4')
        self.observed=np.zeros(self.local.shape[:-1],bool)
    def __call__(self,rows,shift,p,ok):
        # A local normal sample k corresponds to global shift + k - 24.
        j=np.floor(shift).astype(int)
        k=(j+40)[...,None]+np.arange(50)
        seen=(k>=0)&(k<129)
        d=(shift-j)[...,None,None]
        data=np.zeros((*k.shape,2),'f4')
        prob=p[...,1:]*ok[...,None]
        data[:,:,:-1]=prob*(1-d)
        data[:,:,1:]+=prob*d
        self.local[rows]=0
        self.observed[rows]=False
        r,c,z=np.nonzero(seen)
        idx=(np.asarray(rows)[r],c,k[r,c,z])
        self.local[idx]=data[r,c,z]
        self.observed[idx]=(z>=1)&(z<=48)&ok[r,c,(z-1).clip(0,48)]&ok[r,c,z.clip(0,48)]
def combine(field,p,z,ok,short):
    base=sheet.utility(p,2.)
    unseen=~np.isfinite(short)
    delta=DEPTH-np.nan_to_num(short)[...,None]
    prior=np.exp(-delta**2/12.).astype('f4')*(~unseen[...,None])
    l=field.local
    a=p[...,1:]
    covered=field.observed
    def peak(s):
        h=local_peak(np.where(ok,s,-100.),z)
        return np.where(ok.any(-1),h,np.nan)
    # Add only the target evidence they share. Either estimator can see a
    # competing layer. Missing local support supplies neither vote.
    m=np.minimum(l[...,1],a[...,1])
    contact=np.maximum(l[...,0],a[...,0])
    reward=np.where(covered,(m-contact),0.)
    energy=base+nd.gaussian_filter(reward,(.4,.6,.65))+.5*prior
    return peak(energy)
