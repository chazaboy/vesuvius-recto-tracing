"""Original RC12 symmetric CT seam rule."""
import numpy as np
def choose(rays,candidates,measured):
    # Compare CT along each candidate edge and compromise between CT support
    # and excess stretch. All costs are symmetric in proposal name.
    h,l=candidates.shape[:2]
    views=candidates.reshape(-1,2,3)
    cells=np.arange(h*l).reshape(h,l)
    aa=np.r_[cells[:,:-1].ravel(),cells[:-1].ravel()]
    bb=np.r_[cells[:,1:].ravel(),cells[1:].ravel()]
    good=measured.ravel()[aa]&measured.ravel()[bb]
    aa,bb=aa[good],bb[good]
    p=views[aa,:,None]; q=views[bb,None,:]
    t=np.linspace(.1,.9,9)[None,None,None,:,None]
    pix,seen=rays(p[...,None,:]*(1-t)+q[...,None,:]*t)
    good=seen.all((1,2,3))
    delta=np.linalg.norm(p-q,axis=-1)
    length=np.min(delta,(1,2),keepdims=True)
    stretch=np.clip((delta-length)/4,0,3)
    dark=np.maximum(100.-pix.astype(float),0).mean(-1)/32.
    jump=np.mean(abs(np.diff(pix.astype(float),axis=-1)),axis=-1)/32.
    cost=(stretch+dark+.5*jump)[good]
    aa,bb=aa[good],bb[good]
    i=np.r_[aa,bb];j=np.r_[bb,aa]
    edges=np.concatenate((cost,cost.transpose(0,2,1)))
    reverse=np.r_[np.arange(len(aa),len(i)),np.arange(len(aa))]
    msg=np.zeros((len(i),2))
    for _ in range(18):
        total=np.zeros((h*l,2))
        np.add.at(total,j,msg)
        send=(total[i]-msg[reverse])[:,:,None]+edges
        a=send.min(axis=1)
        msg=.5*msg+.5*(a-a.min(axis=1,keepdims=True))
    total=np.zeros((h*l,2))
    np.add.at(total,j,msg)
    return (total[:,0]-total[:,1]).reshape(h,l)
