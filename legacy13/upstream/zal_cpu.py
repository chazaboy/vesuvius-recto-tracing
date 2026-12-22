"""Function bodies copied verbatim from wakotow/zalign-unseen-eval
scripts/zalign_native9.py lines 44–125 (2026 wakotow; see damp/LICENSE)
and zuhairhalawa/zalign zalign/cli.py lines 34–45 (2026 zuhairhalawa;
see zalign/LICENSE). Only the local shift path is used for 2.4 um data.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from zalign.estimate import block_profiles, _nearest_peak, _smooth_weighted
from zalign.resample import centered_slice

@dataclass
class Native9Params:
    block: int = 8
    sigma_xy: float = 1.5
    sigma_z: float = 0.55
    search: int = 4
    refine: int = 2
    sigma_field: float = 6.0
    min_valid: float = 0.9
    max_shift: int = 3


def estimate_native9_field(vol: np.ndarray, p: Native9Params | None = None):
    p = p or Native9Params()
    Z, H, W = vol.shape
    mid = (Z - 1) / 2.0
    prof, valid = block_profiles(vol, p.block)
    ok = valid >= p.min_valid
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

    sh_b = np.clip(f2 - mid, -p.max_shift, p.max_shift).astype(np.float32)
    med = float(np.median(sh_b[ok])) if ok.any() else 0.0
    local_b = sh_b - med
    scale = float(np.percentile(den2[ok], 90)) if ok.any() else 1.0
    conf_b = np.clip(den2 / max(scale, 1e-6), 0, 1).astype(np.float32) * ok

    fy, fx = H / sh_b.shape[0], W / sh_b.shape[1]
    shift_raw = zoom(sh_b, (fy, fx), order=1)[:H, :W].astype(np.float32)
    shift_local = zoom(local_b, (fy, fx), order=1)[:H, :W].astype(np.float32)
    conf = zoom(conf_b, (fy, fx), order=1)[:H, :W].astype(np.float32)
    return shift_local, shift_raw, conf


def prepare_native_21(vol: np.ndarray, shift: np.ndarray | None = None, interp: str = "cubic") -> np.ndarray:
    """Extract 21 centered layers from a native ~9um (Z>=21) stack with linear or Catmull-Rom cubic Z resampling."""
    Z, H, W = vol.shape
    z0, z1 = centered_slice(Z, 21)
    if shift is None:
        return np.ascontiguousarray(vol[z0:z1], dtype=np.uint8)

    out = np.empty((21, H, W), dtype=np.uint8)
    rows, cols = np.indices((H, W))
    for k, zc in enumerate(range(z0, z1)):
        zz = np.clip(zc + shift, 0.0, float(Z - 1))
        zi = np.floor(zz).astype(np.int64)
        t = (zz - zi).astype(np.float32)
        if interp == "linear":
            z_next = np.minimum(zi + 1, Z - 1)
            v = vol[zi, rows, cols].astype(np.float32) * (1.0 - t) + vol[z_next, rows, cols].astype(np.float32) * t
        elif interp == "cubic":
            zm1 = np.clip(zi - 1, 0, Z - 1)
            zp1 = np.clip(zi + 1, 0, Z - 1)
            zp2 = np.clip(zi + 2, 0, Z - 1)
            p0 = vol[zm1, rows, cols].astype(np.float32)
            p1 = vol[zi, rows, cols].astype(np.float32)
            p2 = vol[zp1, rows, cols].astype(np.float32)
            p3 = vol[zp2, rows, cols].astype(np.float32)
            # Catmull-Rom spline
            v = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t * t)
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t * t * t)
            )
        else:
            raise ValueError(interp)
        out[k] = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    return out

def compute_shift(field, mode: str, target: float | None, extra: float) -> tuple[np.ndarray, float]:
    """Per-pixel sampling shift (2.4 µm layers) for a mode. Returns (shift, reference)."""
    ok = field.confidence > 0
    if mode == "none":
        return np.full(field.shift.shape, extra, np.float32), 0.0
    if mode == "local":
        ref = float(np.median(field.shift[ok])) if ok.any() else 0.0
    elif mode == "calibrated":
        ref = default_target() if target is None else target
    else:
        raise ValueError(mode)
    return (field.shift - ref + extra).astype(np.float32), ref

