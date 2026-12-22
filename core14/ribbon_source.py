"""From ScrollJoin b14ab90. See SCROLLJOIN-MIT.txt. Only the walk limit is extended."""

import numpy as np

from scipy.spatial import cKDTree

STEP=4

LENGTH=1072

MODES=('center','flat','ribbon')

def unpack_slab(s):
    """Validate the packed layout before using counts to partition tracks."""
    try:
        z, counts, lens, keys, yx = (np.asarray(s[name])
                                     for name in ('z', 'counts', 'lengths', 'keys', 'yx'))
    except KeyError as exc:
        raise ValueError('Missing packed slab field') from exc
    if any(a.dtype.kind not in 'iu' for a in (z, counts, lens, keys, yx)):
        raise ValueError('Expected integer slab arrays')
    if z.shape != (5,) or counts.shape != (5,) or not (z[1:] > z[:-1]).all():
        raise ValueError('Expected five ordered planes')
    # Negative counts can overlap slices even when their sum looks correct.
    # Sum as Python integers to avoid wraparound from a malformed uint64 array.
    if (lens.ndim != 1 or keys.shape != lens.shape or yx.ndim != 2 or yx.shape[1] != 2
            or np.any(counts < 0) or np.any(lens < 2)
            or sum(map(int, counts)) != len(lens) or sum(map(int, lens)) != len(yx)):
        raise ValueError('Corrupted slab')
    lens = lens.astype(np.intp, copy=False)
    pts = np.cumsum(yx, axis=0, dtype=np.int64)
    ends = np.cumsum(lens)
    starts = ends - lens
    pts -= np.repeat(pts[starts] - yx[starts].astype(np.int64), lens, axis=0)
    tracks = np.split(pts, ends[:-1])
    edges = np.r_[0, np.cumsum(counts, dtype=np.intp)]
    return [(int(depth), tracks[i:j], keys[i:j]) for depth, i, j in zip(z, edges[:-1], edges[1:])]

def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-12)

def _dot(a, b):
    return np.sum(a*b, axis=-1)

class TraceField:
    """Index measured positions and unsigned local tangents for each plane."""

    def __init__(self, slab):
        if len(slab) != 5 or not np.all(np.diff([s[0] for s in slab]) == 8):
            raise ValueError('Expected five XY planes spaced eight voxels apart')
        self.z = int(slab[2][0])
        self.trees, self.tangents = [], []
        for _, lines, _ in slab:
            if not lines:
                raise ValueError('Empty plane')
            sizes = np.asarray([len(x) for x in lines])
            ends = np.cumsum(sizes)
            points = np.concatenate(lines).astype(float)
            row = np.repeat(np.arange(len(lines)), sizes)
            i = np.arange(len(row))
            # A chord never includes points from an adjacent trace.
            a = np.maximum(i-5, (ends-sizes)[row])
            b = np.minimum(i+5, ends[row]-1)
            self.trees.append(cKDTree(points))
            self.tangents.append(_unit(points[b]-points[a]))

    def _walk(self, tail, tip, mode):
        use = [2] if mode == 'center' else range(5)
        z = np.asarray(use, float)-2
        prior = np.exp(-.38*z*z)
        x = tip
        h = _unit(tip-tail)
        # w is displacement along the normal per eight voxels of depth.
        w = np.zeros(len(x))
        points, evidence = [x], []
        for _ in range(LENGTH//STEP):
            n = h[:, ::-1]*[-1., 1.]
            pred = x+h*STEP
            stencil = pred[:, None, :]+(w[:, None]*z)[..., None]*n[:, None, :]
            q, t = [], []
            for j, plane in enumerate(use):
                tree = self.trees[plane]
                idx = tree.query(stencil[:, j])[1]
                q.append(tree.data[idx])
                t.append(self.tangents[plane][idx])
            delta = np.stack(q, axis=1)-stencil
            t = np.stack(t, axis=1)
            cs = _dot(t, h[:, None, :])
            sn = _dot(t, n[:, None, :])*np.where(cs < 0, -1., 1.)
            along = _dot(delta, h[:, None, :])
            offset = _dot(delta, n[:, None, :])-sn*along
            agree = np.exp(-.5*((along/3.)**2+(sn/.26)**2)) * (np.abs(cs) > 1.e-6)
            weight = agree*np.exp(-.5*(offset/2.8)**2)*prior
            mass = weight.sum(1)
            f = (weight*offset).sum(1)
            if mode == 'ribbon':
                # Weighted ridge fit offset ~ move + z * change_in_tilt.
                b = weight@z
                c = weight@(z*z)+1.2
                g = (weight*offset)@z
                move = (f-b*g/c)/(mass+1.-b*b/c)
                w = .98*w+.5*(g-b*move)/c
            else:
                move = f/(mass+1.)
            # A nearby parallel layer can indicate a bend at a larger
            # distance than we allow for positional correction.
            orient = weight+.15*agree*np.exp(-.5*(offset/12.)**2)*prior
            turn = (orient*sn).sum(1)/(.25+orient.sum(1))
            h = _unit(h+turn[:, None]*n)
            x = x+STEP*_unit(pred-x+move[:, None]*n)
            points.append(x)
            evidence.append(mass)
        return np.stack(points, axis=1), np.stack(evidence, axis=1)

    def grow(self, tail, tip, mode='ribbon'):
        """Batch of N x 2 tail and tip coordinates. Return paths and review checks."""
        tail, tip = np.asarray(tail, float), np.asarray(tip, float)
        if (mode not in MODES or tip.ndim != 2 or tip.shape[1] != 2 or tail.shape != tip.shape
                or not np.isfinite([tail, tip]).all()
                or np.any(np.linalg.norm(tip-tail, axis=1) < 1.e-6)):
            raise ValueError('Expected a known mode and finite, distinct YX seed points')
        path, support = self._walk(tail, tip, mode)
        # Start over with zero tilt, using the predicted last 16 voxels only.
        back, _ = self._walk(2*path[:, -1]-path[:, -5], path[:, -1], mode)
        reverse = np.linalg.norm(path-back[:, ::-1], axis=2).max(1)
        weakest = np.lib.stride_tricks.sliding_window_view(support, 8, axis=1).mean(2).min(1)
        return path, reverse, weakest
