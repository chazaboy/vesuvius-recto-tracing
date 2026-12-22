"""Place a scalar surface preview in its native CT frame for VC3D.

The caller keeps lossless scores and the validity map separately. A zero in
this display volume is transparent and is not a measured negative label.
"""
from collections import defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from inkrefresh.core import crop, geometry, regions
from inkrefresh.io import digest, need


SIDE = 128


def _json(path, record):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def _collect(grid, view, scores, valid, shape):
    """Group occupied voxel indices only. Working storage scales with the ROI."""
    g, left, top = crop(grid, view)
    offset = view.depths[view.radius]
    parts = defaultdict(list)
    # Session.ink_valid already certifies the derivative stencil. With no
    # normal offset only three center coordinates per visible pixel are needed.
    if offset == 0:
        planes = [np.ascontiguousarray(a) for a in g.transpose(2, 0, 1)]
        missing = g[..., 0] == 0
        holes = missing.any()
    for j, i in regions(valid, 128):
        raw = scores[j, i]
        need(np.isfinite(raw).all() and (raw >= 0).all() and (raw <= 1).all(),
             "Expected finite ink scores in [0,1]")
        values = np.rint(raw.astype(np.float64) * 255).astype(np.uint8)
        keep = values > 0
        if not keep.any():
            continue
        j, i = j[keep], i[keep]
        if offset == 0:
            uv = np.array(((j + view.y) / view.step - top, (i + view.x) / view.step - left))
            if holes:
                need(not map_coordinates(missing, uv, order=1, output="f8", prefilter=False).any(),
                     "An ink score has no valid surface geometry")
            zyx = np.stack([map_coordinates(a, uv, order=1, prefilter=False)
                            for a in reversed(planes)], axis=1)
        else:
            pos, normal, ok = geometry(g, view, left, top, i, j)
            need(ok.all(), "An ink score has no valid surface geometry")
            zyx = (pos + offset * normal)[:, ::-1]
        zyx = np.floor(zyx + .5)
        need(np.isfinite(zyx).all() and (zyx >= 0).all() and (zyx < shape).all(),
             "A projected surface pixel is outside the CT frame")
        q = zyx.astype(np.int64)
        keys = q // SIDE
        order = np.lexsort(keys.T[::-1])
        keys = keys[order]
        z, y, x = (q[order] % SIDE).T
        addresses = ((z * SIDE + y) * SIDE + x).astype(np.int32)
        u8 = values[keep][order]
        jumps = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
        for a, b in zip(np.r_[0, jumps], np.r_[jumps, len(keys)]):
            parts[tuple(map(int, keys[a]))].append((addresses[a:b], u8[a:b]))
    return parts


def write_overlay(path, grid, view, scores, valid, source_meta, uid):
    """Write a new sparse Zarr v2 volume. Pass the full mesh from load_mesh().

    The central plane follows the renderer's pitch/offset/direction convention.
    Each valid pixel contributes to the nearest voxel. On collisions, retain
    the maximum score. Only the preview is quantized. No CT voxel is changed.
    """
    path = Path(path)
    need(path.suffix.lower() == ".zarr" and not path.exists(), "Choose a new .zarr path")
    need(isinstance(uid, str) and uid.strip() and uid != source_meta.get("uuid"),
         "Give the overlay its own volume ID")
    shape = [source_meta[k] for k in ("slices", "height", "width")]
    need(all(type(n) is int and 0 < n < 2**31 for n in shape), "Invalid source volume dimensions")
    pitch = float(source_meta["voxelsize"])
    need(math.isfinite(pitch) and pitch > 0, "Invalid source voxel size")
    scores, valid = np.asarray(scores), np.asarray(valid)
    need(scores.shape == valid.shape == (view.height, view.width) and
         valid.dtype == np.bool_ and scores.dtype.kind in "fiub", "Expected scores and a Boolean ROI mask")
    parts = _collect(grid, view, scores, valid, np.asarray(shape))
    meta = dict(type="vol", format="zarr", name=uid, uuid=uid,
                width=shape[2], height=shape[1], slices=shape[0],
                voxelsize=pitch, min=0., max=255.)
    array = dict(zarr_format=2, shape=shape, chunks=[SIDE]*3, dtype="|u1",
                 fill_value=0, order="C", filters=None, dimension_separator="/",
                 compressor=dict(id="gzip", level=1))
    path.mkdir()
    root = path / "0"
    root.mkdir()
    _json(path / ".zgroup", {"zarr_format": 2})
    _json(root / ".zarray", array)
    block = np.zeros(SIDE**3, np.uint8)
    pixels = voxels = stored = 0
    checksum = hashlib.sha256()
    for key in sorted(parts):
        block.fill(0)
        for indices, values in parts[key]:
            np.maximum.at(block, indices, values)
            pixels += len(indices)
        voxels += int(np.count_nonzero(block))
        name = "/".join(map(str, key))
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        raw = gzip.compress(block, compresslevel=1, mtime=0)
        with dest.open("xb") as f:
            f.write(raw)
        stored += len(raw)
        checksum.update(name.encode("ascii")+b"\n")
        checksum.update(block)
    report = dict(uuid=uid, source_uuid=source_meta.get("uuid"), view=asdict(view),
                  shape_zyx=shape, blocks=len(parts), voxels=voxels,
                  valid_pixels=int(valid.sum()), positive_pixels=pixels,
                  collisions=pixels-voxels, chunk_bytes=stored,
                  score_sha256=digest(scores.tobytes()), mask_sha256=digest(valid.tobytes()),
                  chunks_sha256=checksum.hexdigest(),
                  projection="central plane, nearest voxel, max on collision, round(255 * score)")
    _json(path / "projection.json", report)
    # A consumer must wait for the successful return before attaching this path.
    _json(path / "meta.json", meta)
    return dict(report, path=str(path))
