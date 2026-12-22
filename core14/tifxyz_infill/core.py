"""Infer a missing part of a sampled 3D sheet from the surrounding geometry."""

import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import MatrixRankWarning, splu, spsolve

NEIGHBORS = np.ones((3, 3), dtype=bool)


def valid_nodes(xyz):
    """VC surface convention. A mask supplied by the user may exclude more cells."""
    return np.isfinite(xyz).all(axis=-1) & (xyz[..., 0] != -1) & (xyz[..., 2] > 0)


@lru_cache(maxsize=8)
def patch_basis(span):
    """Orthonormal complement of affine coordinate functions on a square window."""
    i, j = np.indices((span, span), dtype=float).reshape(2, -1)
    planes = np.stack([np.ones_like(i), i, j], axis=1)
    return np.linalg.qr(planes, mode="complete")[0][:, 3:]


@dataclass
class _Response:
    """Optional diagnostics from training and one extra solve column."""

    scale: float = 0.0
    gain: float = 0.0


def precision(roi, known, span, shrink, response=None):
    """Fit shared directional statistics only on windows with every vertex known."""
    basis = patch_basis(span)
    good = sliding_window_view(known, (span, span)).all(axis=(-1, -2))
    patches = sliding_window_view(roi, (span, span), axis=(0, 1))[good]
    dimension = basis.shape[1]
    n = len(patches)
    if n < 2 * dimension:
        raise ValueError("too few donor windows")
    if shrink == 1 and response is None:
        return basis @ basis.T, n
    # Each example contains three coordinate sequences in arbitrary 3D axes.
    residuals = patches.reshape(len(patches), 3, -1) @ basis
    scales = np.linalg.norm(residuals, axis=(1, 2))
    med = np.median(scales)
    if med > 1e-11:
        residuals /= np.maximum(scales / (3 * med), 1)[:, None, None]
    residuals = residuals.reshape(-1, dimension)
    scatter = residuals.T @ residuals
    unit = np.trace(scatter) / dimension
    if response is not None:
        response.scale = span * float(np.sqrt(unit / n))
    if unit <= 1e-18 or shrink == 1:
        return basis @ basis.T, n
    cov = (1 - shrink) * scatter / unit + shrink * np.eye(dimension)
    p = basis @ np.linalg.solve(cov, basis.T)
    return 0.5 * (p + p.T), n


def kernel_from_precision(precision, span):
    """Sum the contribution of every window that touches a given vertex."""
    v, u = np.indices((span, span)).reshape(2, -1)
    size = 2 * span - 1
    offsets = v * size + u
    offsets = offsets[None, :] - offsets[:, None]
    return np.bincount(
        (offsets + size * size // 2).ravel(),
        weights=precision.ravel(),
        minlength=size * size,
    ).reshape(size, size)


def solve_stencil(roi, unknown, kernel, response=None):
    """Solve a small banded system with three right hand sides and fixed rim."""
    rad = kernel.shape[0] // 2
    y, x = np.nonzero(unknown)
    nr, nc = unknown.shape
    if y.min() < rad or x.min() < rad or y.max() >= nr - rad or x.max() >= nc - rad:
        raise ValueError("incomplete ring")
    channels = roi.shape[-1]
    valid = valid_nodes(roi) & ~unknown
    steps = np.flatnonzero(kernel)
    dy, dx = np.unravel_index(steps, kernel.shape)
    weights = kernel.ravel()[steps]
    at = (y[:, None] + dy - rad) * nc + x[:, None] + dx - rad
    ids = np.full(unknown.size, -1, dtype=np.int32)
    ids[y * nc + x] = np.arange(len(y), dtype=np.int32)
    cols = ids[at]
    rows, which = np.nonzero(cols >= 0)
    size = (len(y), len(y))
    lhs = sparse.coo_matrix(
        (weights[which], (rows, cols[rows, which])), shape=size
    ).tocsc()
    if not np.all((valid | unknown).ravel()[at]):
        raise ValueError("unmeasured ring")
    center = roi[valid].mean(axis=0)
    known = np.where(valid[:, :, None], roi - center, 0.0).reshape(-1, channels)
    rhs = -np.einsum("ijk,j->ik", known[at], weights)
    answer = _solve(lhs, rhs, unknown, response) + center
    if not np.isfinite(answer).all():
        raise ArithmeticError("nonfinite solution")
    return answer


@dataclass(frozen=True)
class Config:
    """Prior, local data support and limits for an individual hole."""

    span: int = 6
    shrink: float = 1e-5
    collar: int = 12
    max_nodes: int = 1200
    max_width: int = 72
    review: bool = False

    def __post_init__(self):
        if not 3 <= self.span <= 8 or self.collar < self.span - 1 or self.collar > 128:
            raise ValueError("Expect a span of 3 to 8 and a collar from span-1 to 128")
        if not 0 < self.shrink <= 1:
            raise ValueError("Shrink must be positive and at most one")
        if self.max_nodes < 1 or self.max_width < 1:
            raise ValueError("Capacities must be positive")


@dataclass
class Repair:
    xyz: np.ndarray
    inferred: np.ndarray
    records: list[dict]


def _linear(lhs, rhs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            x = spsolve(lhs, rhs).reshape(rhs.shape)
        except MatrixRankWarning as failure:
            raise ArithmeticError("insufficient geometric constraints") from failure
    if not np.isfinite(x).all():
        raise ArithmeticError("non-finite solution")
    return x


def _solve(lhs, rhs, unknown, response):
    """Probe how freely the gap can bend in its interior using the same factors."""
    if response is None:
        return _linear(lhs, rhs)
    depth = ndi.distance_transform_edt(unknown)[unknown]
    load = depth**2
    load /= np.linalg.norm(load)
    # Keep XYZ in its own solve so the number of columns cannot affect
    # rounding in the triangular solves, even for float64 coordinates.
    try:
        factor = splu(lhs)
    except RuntimeError as failure:
        raise ArithmeticError("insufficient geometric constraints") from failure
    result = factor.solve(rhs)
    mode = factor.solve(load)
    response.gain = float(np.sqrt(np.linalg.norm(mode)))
    if not np.isfinite(result).all() or not np.isfinite(response.gain):
        raise ArithmeticError("non-finite solution")
    return result


def _partial(roi, observed, unknown, p, span, response=None):
    """Assemble directly. Omit windows that include padding or another hole."""
    keep = sliding_window_view(unknown | observed, (span, span)).all(axis=(-2, -1))
    keep &= sliding_window_view(unknown, (span, span)).any(axis=(-2, -1))
    if not keep.any():
        raise ValueError("no supported windows")
    flat = np.arange(unknown.size, dtype=np.int32).reshape(unknown.shape)
    windows = sliding_window_view(flat, (span, span))[keep].reshape(-1, span * span)
    ids = np.full(unknown.size, -1, dtype=np.int32)
    num = int(unknown.sum())
    ids[unknown.ravel()] = np.arange(num, dtype=np.int32)
    labels = ids[windows]
    patch, local = np.nonzero(labels >= 0)
    row = labels[patch, local]
    if np.min(np.bincount(row, minlength=num)) < 2:
        raise ValueError("poor rim support")
    center = roi[observed].mean(axis=0)
    visible = np.where(observed[..., None], roi - center, 0.0).reshape(-1, 3)
    right = -(p @ visible[windows])[patch, local]
    rhs = np.zeros((num, 3))
    np.add.at(rhs, row, right)
    a, b = np.nonzero(labels[patch] >= 0)
    lhs = sparse.coo_matrix(
        (p[local[a], b], (row[a], labels[patch[a], b])), shape=(num, num)
    ).tocsc()
    return _solve(lhs, rhs, unknown, response) + center


def infer(roi, unknown, config=Config()):
    """Return coordinates in mask order together with the chosen support."""
    roi = np.asarray(roi, dtype=np.float64)
    observed = valid_nodes(roi) & ~unknown
    valid = observed | unknown
    for span in range(config.span, 2, -1):
        if span > min(unknown.shape):
            continue
        try:
            probe = _Response() if config.review else None
            p, donors = precision(roi, observed, span, config.shrink, probe)
            interior = ndi.minimum_filter(
                valid, size=2 * span - 1, mode="constant", cval=0
            )[unknown].all()
            if interior:
                answer = solve_stencil(
                    roi, unknown, kernel_from_precision(p, span), probe
                )
            else:
                answer = _partial(roi, observed, unknown, p, span, probe)
            info = dict(span=span, donors=donors, partial=not bool(interior))
            if probe is not None:
                info["sensitivity"] = probe.scale * probe.gain
            return answer, info
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
    raise ArithmeticError("insufficient support")


def quality(xyz, target):
    """Test for collapse, stretch and within-quad folds at the proposed fill."""
    lengths = []
    ring = []
    known = valid_nodes(xyz) & ~target
    for axis in (0, 1):
        a = np.moveaxis(xyz, axis, 0)
        t = np.moveaxis(target, axis, 0)
        v = np.moveaxis(known, axis, 0)
        dist = np.linalg.norm(a[1:] - a[:-1], axis=-1)
        ref = np.median(dist[v[1:] & v[:-1]]) if (v[1:] & v[:-1]).any() else 0
        if not ref > 1.0e-10:
            return dict(safe=False, reason="no positive reference spacing")
        lengths.append(dist[t[1:] | t[:-1]] / ref)
        ring.append(ref)
    edges = np.concatenate(lengths)
    a, b, c, d = xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, :-1], xyz[1:, 1:]
    cut = target[:-1, :-1] | target[1:, :-1] | target[:-1, 1:] | target[1:, 1:]
    ab = np.cross(b[cut] - a[cut], c[cut] - a[cut])
    cd = np.cross(c[cut] - d[cut], b[cut] - d[cut])
    u, v = np.linalg.norm(ab, axis=1), np.linalg.norm(cd, axis=1)
    cos = np.sum(ab * cd, axis=1) / np.maximum(1.0e-20, u * v)
    min_ratio = float(edges.min())
    max_ratio = float(edges.max())
    least_area = float(min(u.min(), v.min()) / np.prod(ring))
    least_cos = float(cos.min())
    safe = bool(
        min_ratio >= 0.5
        and max_ratio <= 1.6
        and least_area >= 0.16
        and least_cos >= 0.15
    )
    return dict(
        safe=safe,
        edge_min=min_ratio,
        edge_max=max_ratio,
        area_min=least_area,
        quad_cos_min=least_cos,
    )


def repair(xyz, config=Config(), blocked=None):
    """Propose fills, preserving the input and all observations.

    The blocked mask protects entire components touching excluded vertices.
    The original grid supplies every donor, even for closely spaced components.
    """
    xyz = np.asarray(xyz)
    if (
        xyz.ndim != 3
        or xyz.shape[-1] != 3
        or min(xyz.shape[:2]) == 0
        or xyz.dtype.kind != "f"
        or xyz.dtype.itemsize < 4
    ):
        raise ValueError(
            "a non-empty [rows, columns, 3] float32/float64 grid is required"
        )
    good = valid_nodes(xyz)
    if blocked is not None:
        blocked = np.asarray(blocked, dtype=bool)
        if blocked.shape != good.shape:
            raise ValueError("mask shape mismatch")
        good &= ~blocked
    nr, nc = good.shape
    count_map, _ = ndi.label(~good, NEIGHBORS)
    result = xyz.copy()
    filled = np.zeros_like(good)
    notes = []
    sizes = np.bincount(count_map.ravel())
    for k, area in enumerate(ndi.find_objects(count_map), 1):
        y, x = area
        if y.start == 0 or x.start == 0 or y.stop == nr or x.stop == nc:
            continue
        info = dict(
            component=k, nodes=int(sizes[k]), box=[y.start, x.start, y.stop, x.stop]
        )
        notes.append(info)
        if (
            sizes[k] > config.max_nodes
            or max(y.stop - y.start, x.stop - x.start) > config.max_width
        ):
            info["status"] = "size limit"
            continue
        if blocked is not None and np.any(blocked[area] & (count_map[area] == k)):
            info["status"] = "protected mask"
            continue
        cut = (
            slice(max(0, y.start - config.collar), min(nr, y.stop + config.collar)),
            slice(max(0, x.start - config.collar), min(nc, x.stop + config.collar)),
        )
        roi = xyz[cut].astype(np.float64, copy=True)
        roi[~good[cut]] = -1.0
        target = count_map[cut] == k
        try:
            new, stats = infer(roi, target, config)
        except ArithmeticError:
            info["status"] = "insufficient support"
            continue
        info.update(stats)
        roi[target] = new.astype(xyz.dtype)
        if not valid_nodes(roi[target]).all():
            info["status"] = "invalid coordinates"
            continue
        check = quality(roi, target)
        info.update(check)
        if not check["safe"]:
            info["status"] = "geometry check"
            continue
        result[cut][target] = roi[target]
        filled[cut][target] = True
        info["status"] = "proposed"
    if config.review:
        queue = [entry for entry in notes if entry["status"] == "proposed"]
        queue.sort(key=lambda entry: -entry["sensitivity"])
        for rank, entry in enumerate(queue, 1):
            entry["review_rank"] = rank
    return Repair(result, filled, notes)
