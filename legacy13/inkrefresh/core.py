"""Incremental rendering on a fixed, dense UV raster. No model weights or global caches."""
from dataclasses import dataclass
from itertools import product
import math
import numpy as np
from scipy.ndimage import map_coordinates
from .io import need


@dataclass(frozen=True)
class View:
    x: int
    y: int
    width: int
    height: int
    step: int
    radius: int = 8
    direction: int = 1
    pitch: float = 1.
    offset: float = 0.

    def __post_init__(self):
        fields = (self.x, self.y, self.width, self.height, self.step, self.radius)
        need(all(type(i) is int for i in fields), "Use integer native UV coordinates")
        need(min(self.x, self.y, self.radius) >= 0 and min(self.width, self.height, self.step) > 0
             and self.direction in (1, -1) and 0 < self.pitch < 1e5 and math.isfinite(self.offset)
             and self.radius <= 1024, "Invalid view")

    @property
    def depths(self):
        return self.direction * (self.offset + np.arange(-self.radius, self.radius+1) * self.pitch)


def crop(mesh, view):
    need(mesh.ndim == 3 and mesh.shape[2] == 3 and mesh.dtype.kind == "f", "Expected H,W,3 float mesh")
    h, w = mesh.shape[:2]
    k = view.step
    x1, y1 = view.x + view.width - 1, view.y + view.height - 1
    need(x1 <= (w-1)*k and y1 <= (h-1)*k, "View outside chart")
    left, top = max(view.x//k - 1, 0), max(view.y//k - 1, 0)
    g = mesh[top:(y1+k-1)//k+2, left:(x1+k-1)//k+2].astype("f8", copy=True)
    g[~np.isfinite(g).all(-1) | (g <= 0).any(-1)] = 0.
    return g, left, top


def dependencies(view, changed, left, top):
    """Union of the five *open* tent supports of each modified mesh knot.

    At an integer grid coordinate an adjacent knot has zero weight. Marking only
    center samples is insufficient: the normal uses four shifted evaluations.
    """
    s = view.step
    mask = np.zeros((view.height, view.width), bool)
    if not changed.any():
        return mask
    if changed.sum() > max(64, changed.size // 12):
        # Dense path: interpolate the Boolean field, never round it to uint8.
        yy, xx = np.indices(mask.shape)
        for du, dv in ((0,0), (s,0), (-s,0), (0,s), (0,-s)):
            p = ((yy+view.y+dv)/s-top, (xx+view.x+du)/s-left)
            mask |= map_coordinates(changed, p, output="f8", order=1,
                                    mode="grid-constant", prefilter=False) > 0
        return mask
    for j, i in zip(*np.nonzero(changed)):
        x = (i+left)*s - view.x
        y = (j+top)*s - view.y
        for u, v in ((x,y), (x+s,y), (x-s,y), (x,y+s), (x,y-s)):
            a, b = max(u-s+1, 0), max(v-s+1, 0)
            if a < u+s and b < v+s:
                mask[b:v+s, a:u+s] = True
    return mask


def geometry(g, view, left, top, x, y):
    s = view.step
    x, y = x + view.x, y + view.y
    missing = g[..., 0] == 0
    holes = missing.any()
    ok = np.ones(x.size, bool)

    def at(u, v):
        row, col = v / s - top, u / s - left
        ok[:] &= (row >= 0) & (col >= 0) & (row <= g.shape[0]-1) & (col <= g.shape[1]-1)
        q = np.array((row, col))
        if holes:
            ok[:] &= map_coordinates(missing, q, order=1, output="f8", prefilter=False) == 0
        return np.stack([map_coordinates(a, q, order=1, prefilter=False)
                         for a in g.transpose(2,0,1)], axis=1)

    pos = at(x, y)
    du = (at(x+s, y)-at(x-s, y)) / (2*s)
    dv = (at(x, y+s)-at(x, y-s)) / (2*s)
    normal = np.cross(du, dv)
    area = np.sqrt((normal**2).sum(1))
    ok &= area > .005
    normal /= np.maximum(1e-10, area)[:, None]
    return pos, normal, ok


def sample(provider, pos, normal, depths):
    """Read bounded XYZ footprints, splitting folded or widely separated surfaces."""
    ends = pos[None] + depths[[0, -1], None, None]*normal
    low = np.floor(ends.min((0,1))[::-1]).astype("i8")
    high = np.floor(ends.max((0,1))[::-1]).astype("i8")+2
    need(np.all(low >= 0) and np.all(high <= provider.shape), "Ray outside CT")
    if math.prod(map(int, high-low)) > 12_000_000 or pos.shape[0]*len(depths) > 600000:
        if len(pos) == 1:
            need(len(depths) > 1, "Unbounded CT footprint")
            return np.concatenate([sample(provider, pos, normal, d) for d in np.array_split(depths, 2)])
        order = np.argsort(pos[:, np.ptp(pos, axis=0).argmax()])
        out = np.empty((len(depths),len(pos)), "u1")
        for ids in np.array_split(order, 2):
            out[:, ids] = sample(provider, pos[ids], normal[ids], depths)
        return out
    data, seen = provider.read_zyx(low, high)
    need(data.dtype == np.uint8 and data.shape == tuple(high-low) and
         seen.shape == data.shape and seen.dtype == bool, "Invalid brick provider")
    q = np.moveaxis((pos + depths[:,None,None]*normal)[..., ::-1] - low, -1, 0)
    if not seen.all():
        base = np.floor(q).astype("i8")
        for offsets in product((0,1), repeat=3):
            indices = tuple(a+i for a,i in zip(base, offsets))
            need(seen[indices].all(), "Missing CT corner. Supply the native chunks, never fill with air.")
    return map_coordinates(data, q, order=1, output="u1", prefilter=False)


def regions(mask, block):
    h, w = mask.shape
    for y in range(0, h, block):
        for x in range(0, w, block):
            jj, ii = np.nonzero(mask[y:y+block, x:x+block])
            if len(ii):
                yield jj+y, ii+x


def starts(size, window, stride):
    need(0 < stride <= window <= size, "Expected 0 < stride <= window <= canvas")
    return list(range(0, size-window, stride)) + [size-window]


class Session:
    """One immutable CT volume, one raster and one deterministic window function.

    Call update() with each complete mesh revision. Treat result arrays as read-only.
    Construct a fresh session to change the CT, reader, settings or coordinate frame.
    """
    def __init__(self, volume, view, reader=None, window=384, stride=192, block=96, reverse=False,
                 allow_partial=False):
        need(type(block) is int and 1 <= block <= 512, "Invalid CT block size")
        self.volume, self.view, self.block = volume, view, block
        self.reader, self.window, self.reverse = reader, window, reverse
        self.partial = allow_partial
        self.ink_valid = None
        self.grid = self.ink = self.slab = self.valid = self.mesh_shape = None
        self.predictions = {}
        self.windows = []
        if reader is not None:
            for y, x in product(starts(view.height, window, stride), starts(view.width, window, stride)):
                self.windows.append((slice(y,y+window),slice(x,x+window)))
            weight = np.hanning(window+2)[1:-1]
            self.weight = weight[:,None]*weight
            self.den = np.zeros((view.height,view.width), "f8")
            for box in self.windows:
                self.den[box] += self.weight

    def update(self, mesh, *, full=False, coarse=False, resample_all=False, reuse_box=False):
        v = self.view
        g, left, top = crop(mesh, v)
        first = self.grid is None
        if not first:
            need(mesh.shape == self.mesh_shape, "Chart dimensions changed. Open a new session.")
        changed = np.ones(g.shape[:2], bool) if first else np.any(self.grid != g, axis=2)
        h, w = v.height, v.width
        dirty = np.ones((h,w),bool) if first or full or resample_all else dependencies(v, changed, left, top)
        if coarse and dirty.any():
            jj, ii = np.nonzero(dirty)
            dirty[jj.min():jj.max()+1, ii.min():ii.max()+1] = True
        stat = dict(knots=int(changed.sum()), rays=int(dirty.sum()), samples=0, bytes_changed=0,
                    windows=len(self.windows), forwards=0)
        if not dirty.any():
            self.grid = g
            return stat
        # Stage changes before committing, including the model calls. On a failed read,
        # the previous surface, CT and model state remain paired.
        depths = v.depths
        if first:
            slab = np.zeros((len(depths),h,w), "u1")
            valid = np.zeros((h,w), bool)
        else:
            slab, valid = self.slab.copy(), self.valid.copy()
        for j,i in regions(dirty, self.block):
            pos, n, good = geometry(g,v,left,top,i,j)
            valid[j,i] = good
            slab[:, j[~good],i[~good]] = 0
            if good.any():
                slab[:, j[good],i[good]] = sample(self.volume,pos[good],n[good],depths)
                stat["samples"] += int(good.sum())*len(depths)
        stat["bytes_changed"] = slab.size if first else int(np.count_nonzero(slab[:,dirty] != self.slab[:,dirty]))
        pred = self.predictions.copy()
        ink, ink_valid = self.ink, self.ink_valid
        if self.reader is not None:
            need(self.partial or valid.all(), "Incomplete derivative halo or mesh hole in reader input")
            for idx, box in enumerate(self.windows):
                if self.partial and not valid[box].all():
                    pred.pop(idx, None)
                    continue
                a = slab[(slice(None),)+box]
                if not (first or full) and idx in pred:
                    if not dirty[box].any():
                        continue
                    if (not coarse or reuse_box) and np.array_equal(a, self.slab[(slice(None),)+box]):
                        continue
                result = np.asarray(self.reader((a[::-1] if self.reverse else a).copy()))
                need(result.shape == a.shape[1:] and result.dtype.kind in "fiub"
                     and np.isfinite(result).all() and np.max(result) <= np.finfo("f4").max
                     and np.min(result) >= -np.finfo("f4").max,
                     "Reader must return a real, finite H x W array within float32 range")
                pred[idx] = result.astype("f4", copy=True)
                stat["forwards"] += 1
            if first or stat["forwards"] or pred.keys()!=self.predictions.keys():
                # Same row-major summation as a fresh pass. No add/subtract drift.
                sums = np.zeros((h,w), "f8")
                weights = np.zeros((h,w), "f8") if self.partial else self.den
                for idx, box in enumerate(self.windows):
                    if idx not in pred:
                        continue
                    sums[box] += pred[idx]*self.weight
                    if self.partial:
                        weights[box] += self.weight
                ink_valid = weights > 0
                ink = np.divide(sums, weights, out=np.zeros_like(sums), where=ink_valid).astype("f4")
            stat["eligible"] = len(pred)
        for a in (slab, valid, ink, ink_valid):
            if a is not None:
                a.flags.writeable = False
        self.slab, self.valid, self.predictions, self.ink = slab, valid, pred, ink
        self.ink_valid = ink_valid
        self.grid, self.mesh_shape = g, mesh.shape
        return stat
