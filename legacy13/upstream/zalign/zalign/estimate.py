"""Estimate where the papyrus sheet sits in depth, across a surface volume.

A surface volume is a stack of layers sampled along the mesh normal, with the
mesh in the middle layer. If the mesh is a little off the sheet, the sheet sits
above or below the middle layer, and the amount changes across the segment.

This module measures that depth per region, from the CT intensity alone:

1. Average the stack over small XY blocks (nonzero voxels only).
2. Smooth the block profiles in XY and Z.
3. Find the intensity peak (the sheet) nearest the middle layer.
4. Keep the peaks that are clear (prominent) and smooth them into a field,
   then search again near that field so isolated jumps to a neighbouring
   sheet are pulled back.

No ink labels and no model output are used, so the estimate cannot learn
or invent ink.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, zoom


@dataclass
class FieldParams:
    block: int = 8            # XY block size in pixels for the profile grid
    sigma_xy: float = 1.5     # XY smoothing of profiles, in blocks
    sigma_z: float = 1.5      # Z smoothing of profiles, in layers
    search: int = 16          # first search: +- layers around the middle layer
    refine: int = 6           # second search: +- layers around the smoothed field
    sigma_field: float = 6.0  # smoothing of the field, in blocks
    min_valid: float = 0.9    # a block needs this fraction of nonzero voxels
    max_shift: int = 12       # final clamp, in layers


@dataclass
class DepthField:
    shift: np.ndarray            # (H, W) float32: sheet depth minus middle layer, in layers
    confidence: np.ndarray       # (H, W) float32 in [0, 1]
    block_peaks: np.ndarray      # (h, w) raw second-pass peaks (nan where none)
    params: FieldParams
    stats: dict = field(default_factory=dict)


def block_profiles(volume, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean of nonzero voxels per (layer, block). Returns profiles (Z,h,w) and valid fraction (h,w).

    `volume` may be any ZYX array-like (numpy or zarr); it is read one layer at a time."""
    z, H, W = volume.shape
    h, w = -(-H // block), -(-W // block)
    prof = np.zeros((z, h, w), np.float32)
    nmin = None
    for k in range(z):
        layer = np.asarray(volume[k])
        v = np.zeros((h * block, w * block), np.float32)
        v[:H, :W] = layer
        v = v.reshape(h, block, w, block)
        s = v.sum(axis=(1, 3))
        n = (v > 0).sum(axis=(1, 3))
        prof[k] = np.where(n > 0, s / np.maximum(n, 1), 0.0)
        nmin = n if nmin is None else np.minimum(nmin, n)
    valid = (nmin / float(block * block)).astype(np.float32)
    return prof, valid


def _nearest_peak(prof: np.ndarray, centre: np.ndarray, half: int) -> tuple[np.ndarray, np.ndarray]:
    """For each column, the sub-layer local maximum nearest `centre` within +-half.

    Returns peak positions (nan where none) and prominence."""
    Z = prof.shape[0]
    zz = np.arange(Z, dtype=np.float32)[:, None, None]
    lo = np.clip(np.floor(centre - half), 1, Z - 2).astype(np.int64)
    hi = np.clip(np.ceil(centre + half), 1, Z - 2).astype(np.int64)
    inner = prof[1:-1]
    is_max = (inner > prof[:-2]) & (inner >= prof[2:])
    is_max = np.concatenate([np.zeros_like(is_max[:1]), is_max, np.zeros_like(is_max[:1])], axis=0)
    inside = (zz >= lo[None]) & (zz <= hi[None])
    cand = is_max & inside
    dist = np.where(cand, np.abs(zz - centre[None]), np.inf)
    k = dist.argmin(axis=0)
    found = np.isfinite(dist.min(axis=0))
    ii, jj = np.indices(k.shape)
    y0 = prof[np.clip(k - 1, 0, Z - 1), ii, jj]
    y1 = prof[k, ii, jj]
    y2 = prof[np.clip(k + 1, 0, Z - 1), ii, jj]
    denom = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(np.abs(denom) > 1e-6, 0.5 * (y0 - y2) / denom, 0.0)
    pos = k + np.clip(off, -0.5, 0.5)
    # prominence: peak minus the lower of the two minima within +-half around it
    lo2 = np.clip(k - half, 0, Z - 1)
    hi2 = np.clip(k + half, 0, Z - 1)
    below = np.where((zz >= lo2[None]) & (zz < k[None]), prof, np.inf).min(axis=0)
    above = np.where((zz > k[None]) & (zz <= hi2[None]), prof, np.inf).min(axis=0)
    base = np.maximum(np.where(np.isfinite(below), below, y1), np.where(np.isfinite(above), above, y1))
    prom = np.maximum(y1 - base, 0.0)
    pos = np.where(found, pos, np.nan).astype(np.float32)
    prom = np.where(found, prom, 0.0).astype(np.float32)
    return pos, prom


def _smooth_weighted(values: np.ndarray, weights: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalised (weighted) Gaussian smoothing that fills gaps."""
    v = np.where(np.isfinite(values), values, 0.0) * weights
    num = gaussian_filter(v, sigma, mode="nearest")
    den = gaussian_filter(weights, sigma, mode="nearest")
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
    return out.astype(np.float32), den.astype(np.float32)


def estimate_field(volume: np.ndarray, params: FieldParams | None = None) -> DepthField:
    """Estimate the sheet depth across a ZYX uint8 surface volume."""
    p = params or FieldParams()
    Z, H, W = volume.shape
    mid = (Z - 1) / 2.0
    prof, valid = block_profiles(volume, p.block)
    ok = valid >= p.min_valid
    # smooth in XY only where data is valid (normalised so edges are not darkened)
    w = ok.astype(np.float32)
    num = gaussian_filter(prof * w[None], (p.sigma_z, p.sigma_xy, p.sigma_xy), mode="nearest")
    den = gaussian_filter(w, p.sigma_xy, mode="nearest")
    sprof = np.where(den[None] > 1e-3, num / np.maximum(den[None], 1e-3), 0.0)

    centre = np.full(ok.shape, mid, dtype=np.float32)
    pos1, prom1 = _nearest_peak(sprof, centre, p.search)
    w1 = np.where(ok & np.isfinite(pos1), prom1, 0.0).astype(np.float32)
    f1, _ = _smooth_weighted(pos1, w1, p.sigma_field)
    f1 = np.where(np.isfinite(f1), f1, mid)

    pos2, prom2 = _nearest_peak(sprof, f1, p.refine)
    w2 = np.where(ok & np.isfinite(pos2), prom2, 0.0).astype(np.float32)
    f2, den2 = _smooth_weighted(pos2, w2, p.sigma_field / 2)
    f2 = np.where(np.isfinite(f2), f2, f1)

    shift_b = np.clip(f2 - mid, -p.max_shift, p.max_shift).astype(np.float32)
    # confidence: local support of clear peaks, scaled to [0, 1]
    scale = float(np.percentile(den2[ok], 90)) if ok.any() else 1.0
    conf_b = np.clip(den2 / max(scale, 1e-6), 0, 1).astype(np.float32) * ok

    fy, fx = H / shift_b.shape[0], W / shift_b.shape[1]
    shift = zoom(shift_b, (fy, fx), order=1)[:H, :W]
    conf = zoom(conf_b, (fy, fx), order=1)[:H, :W]
    sel = shift_b[ok]
    stats = {
        "layers": int(Z),
        "middle_layer": mid,
        "blocks_valid": int(ok.sum()),
        "shift_median": float(np.median(sel)) if sel.size else 0.0,
        "shift_p10": float(np.percentile(sel, 10)) if sel.size else 0.0,
        "shift_p90": float(np.percentile(sel, 90)) if sel.size else 0.0,
        "shift_std": float(sel.std()) if sel.size else 0.0,
        "clear_peak_fraction": float((w2[ok] > 0).mean()) if ok.any() else 0.0,
    }
    return DepthField(shift.astype(np.float32), conf.astype(np.float32), pos2, p, stats)
