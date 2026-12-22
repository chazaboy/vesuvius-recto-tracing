import numpy as np
from baseline12 import _field, _check, views, prepare_native_21


def _side(a, shift, aligned, step):
    """Match float32(z+(shift+step)) even when float32((z+step)+shift) differs.

    The interpolation expression is from wakotow's MIT-licensed
    damp/scripts/zalign_native9.py. The sparse correction and re-use are local.
    """
    from zalign.resample import centered_slice
    z0, _ = centered_slice(a.shape[0], 21)
    n = a.shape[0] - 1
    moved = shift + np.float32(step)
    result = aligned[2+step:19+step].copy()
    for i in range(17):
        z = z0 + 2 + i
        new = np.float32(z) + moved
        old = np.float32(z + step) + shift
        rows, cols = np.nonzero(new != old)
        if not len(rows):
            continue
        zz = np.clip(new[rows, cols], 0., float(n))
        zi = np.floor(zz).astype(np.int64)
        t = (zz - zi).astype(np.float32)
        p0, p1, p2, p3 = (a[np.clip(zi + j, 0, n), rows, cols].astype(np.float32)
                          for j in (-1,0,1,2))
        v = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t * t)
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t * t * t)
        )
        result[i, rows, cols] = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    return result


def fast_views(vol, mode='D3o', *, native=True, out_z=17):
    """Optimized but byte-identical native input generation, verified separately.
    Returns views into the input where possible. Callers must not mutate them.
    """
    a = np.asarray(vol)
    _check(a, mode, native, out_z)
    if not native or out_z != 17 or mode not in ('D3o','D6','D6_v2'):
        return views(a, mode, native=native, out_z=out_z)
    from zalign.resample import centered_slice
    z0, _ = centered_slice(a.shape[0], 21)
    plain = tuple(np.ascontiguousarray(a[z0+i:z0+i+17]) for i in (1,2,3))
    if mode == 'D3o':
        return plain
    local = _field(a, True, mode == 'D6_v2')
    aligned = prepare_native_21(a, local)
    return plain + (_side(a,local,aligned,-1), aligned[2:19],
                    _side(a,local,aligned,+1))
