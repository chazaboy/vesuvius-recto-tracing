"""Masked robust normalization for a zero-reserved native uint8 network stack."""
import numpy as np


def normalize(stack, mode="profile"):
    """Scale measured samples only. Absent sites use a neutral network input.

    The padding is temporary, never a CT observation or a prediction target.
    A site must either be measured at every depth or absent at every depth.
    """
    if (stack.dtype != np.uint8 or stack.ndim != 3 or min(stack.shape) < 1
            or mode not in ("profile","zero")):
        raise ValueError("Expected a nonempty native uint8 depth stack and a supported mode")
    bins = np.stack([np.bincount(z.ravel(),minlength=256) for z in stack])
    if np.any(bins[:,0] != bins[0,0]) or (bins[0,0] and np.any((stack==0) != (stack[:1]==0))):
        raise ValueError("Use a common measurement mask for all layers")
    bins[:,0] = 0
    count = bins.sum(0)
    cdf = np.cumsum(count)
    size = int(cdf[-1])
    if not size:
        raise ValueError("No measured samples")
    def percentile(q):
        pos=(size-1)*q
        k=int(pos)
        return np.float32((1-(pos-k))*cdf.searchsorted(k,'right')+(pos-k)*cdf.searchsorted(k+1,'right'))
    lo,center,hi = [percentile(b) for b in (.01,.5,.99)]
    lut = np.clip(np.arange(256,dtype='f4'), lo, hi)-center
    ix = np.argsort(np.abs(lut))
    median = np.cumsum(count[ix]).searchsorted([(size-1)//2,size//2],'right')
    scale = np.float32(np.mean(np.abs(lut[ix[median]]))*np.float32(1.4826))
    if scale < 1.e-6:
        values=np.arange(256,dtype='f8')
        scale=np.float32(np.sqrt(count@((values-(count@values)/size)**2)/size))
        if scale < 1.e-6:
            scale = np.float32(1.)
    lut /= scale
    out = np.empty(stack.shape,'f4')
    for k,layer in enumerate(stack):
        if mode=="profile":
            # Use the lower median of measured normalized features for each plane.
            middle = np.searchsorted(bins[k].cumsum(), (size//len(stack)-1)//2, 'right')
            lut[0] = lut[middle]
        else:
            lut[0] = 0.
        out[k] = lut[layer]
    return out
