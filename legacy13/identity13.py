"""Fixed two-head evidence review for common normal rays. No ground truth here."""
import numpy as np
from scipy import ndimage as nd

def resolve(c0,c1,r0,r1,depths,valid):
    """Merge v4/v5 classes, return continuity diagnostics before thresholding.
    c0,c1: target/foreign predictions with trailing (Z,3); r0/r1 are
    single-model offsets, depths are the proposed offsets after pooling.
    Each approach is an estimate; neither constitutes an independent label.
    """
    index=np.rint(depths).astype(int)+c0.shape[-2]//2
    ix=np.clip(index,0,c0.shape[-2]-1)
    y,x=np.indices(ix.shape)
    p0=c0[y,x,ix];p1=c1[y,x,ix]
    # Check the two surface directions separately, without wrapping edges.
    field=np.where(valid,depths,np.nan)
    field=np.pad(field,2,mode='edge')
    center=field[2:-2,2:-2]
    across=abs(center-(field[2:-2,:-4]+field[2:-2,4:])*.5)
    along=abs(center-(field[:-4,2:-2]+field[4:,2:-2])*.5)
    bend=np.maximum(np.nan_to_num(across,nan=4.),np.nan_to_num(along,nan=4.))
    mismatch=abs(r0-r1)
    cross=np.maximum(p0[...,1],p1[...,1])
    strength=np.minimum(p0[...,2],p1[...,2])
    # No hidden reference grid enters these conservative, label-free checks.
    fragile=(mismatch>4)|(bend>3)|(cross>.10)|(strength<.25)
    accepted=valid&~fragile
    return accepted,np.where(valid,fragile,False),np.where(valid,strength-cross,-1.)

def compare(proposals,safe,geometry,where):
    """Make a rollback-safe subset when an existing proposal already agrees."""
    if proposals.shape!=geometry.shape or geometry.shape[-1]!=3 or where.shape!=proposals.shape[:2]:
        raise ValueError('grid mismatch')
    if not np.isfinite(proposals[safe]).all():raise ValueError('missing proposed position')
    return np.where((safe&where)[...,None],proposals,geometry)
