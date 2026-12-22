"""Small read-only adapters. Volume coordinates are always Z, Y, X."""
import gzip
import hashlib
import itertools
import json
import math
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_mesh(directory):
    """Load float TIFFs without altering the source, mask nonpositive or missing knots."""
    path = Path(directory)
    scale = np.asarray(json.loads((path / "meta.json").read_text("utf-8-sig"))["scale"], float)
    need(scale.shape == (2,) and np.isfinite(scale).all() and min(scale) > 0, "Bad mesh scale")
    step = round(1. / scale[0])
    need(1 <= step <= 4096 and max(abs(1. / scale - step)) < 1e-6,
         "Expected equal scales with integer reciprocal")
    planes = []
    for axis in "xyz":
        with Image.open(path / (axis + ".tif")) as im:
            need(im.mode == "F" and im.n_frames == 1, "Expected one float32 plane per axis")
            planes.append(np.array(im))
    xyz = np.stack(planes, axis=-1)
    mask = path / "mask.tif"
    if mask.exists():
        with Image.open(mask) as im:
            m = np.asarray(im)
            need(m.shape == xyz.shape[:2], "Mask shape differs from grid")
            xyz[~np.isfinite(m) | (m <= 0)] = 0
    return xyz, step


class Volume:
    """Read actual Zarr v2 chunks. A missing chunk is unobserved, never implicit paper."""

    def __init__(self, root, cache_mib=256):
        self.root = Path(root)
        raw = (self.root / ".zarray").read_bytes()
        self.signature = digest(raw)
        m = json.loads(raw.decode("utf-8-sig"))
        need(m["zarr_format"] == 2 and m["order"] == "C" and not m.get("filters")
             and np.dtype(m["dtype"]) == np.dtype("u1"), "Expected C-order unfiltered uint8 Zarr v2")
        self.sep = m.get("dimension_separator", ".")
        need(self.sep in ("/", "."), "Unsupported dimension separator")
        for key in ("shape", "chunks"):
            need(len(m[key]) == 3 and all(type(x) is int and 0 < x < 2**31 for x in m[key]),
                 "Expected a 3D ZYX array")
        self.shape = np.array(m["shape"], dtype="i8")
        self.stride = np.array(m["chunks"], dtype="i8")
        codec = (m["compressor"] or {}).get("id")
        codecs = {None: lambda data: data, "gzip": gzip.decompress, "zlib": zlib.decompress}
        if codec == "blosc":
            from numcodecs.blosc import decompress
            codecs["blosc"] = decompress
        need(codec in codecs, f"Unsupported compressor {codec}")
        self.decode = codecs[codec]
        self.cache = OrderedDict()
        self.seen = {}
        self.chunk_bytes = math.prod(m["chunks"])
        need(self.chunk_bytes <= 512 << 20 and cache_mib >= 0, "Check chunk or cache size")
        self.capacity = int(cache_mib * (1 << 20) // self.chunk_bytes)
        self.loads = self.bytes_read = 0

    def _chunk(self, key):
        name = self.sep.join(map(str, key))
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        path = self.root / name
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            if name in self.seen:
                raise
            return None
        self.bytes_read += len(raw)
        self.loads += 1
        signature = digest(raw)
        need(self.seen.setdefault(name, signature) == signature, "CT changed: " + name)
        a = np.frombuffer(self.decode(raw), dtype="u1")
        need(a.size == self.chunk_bytes, "Truncated CT chunk: " + name)
        a = a.reshape(self.stride)
        if self.capacity:
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
            self.cache[name] = a
        return a

    def verify(self):
        """Check cached sources too. Call before publishing a snapshot of an immutable scan."""
        need(digest((self.root / ".zarray").read_bytes()) == self.signature, "Changed CT metadata")
        for name, original in self.seen.items():
            need(digest((self.root / name).read_bytes()) == original, "Changed CT chunk: " + name)

    def read_zyx(self, lo, hi):
        lo, hi = np.asarray(lo), np.asarray(hi)
        need(all(a.shape == (3,) and a.dtype.kind in "iu" for a in (lo, hi)),
             "Brick bounds must be integer ZYX triples")
        lo, hi = lo.astype("i8"), hi.astype("i8")
        need(np.all(lo >= 0) and np.all(hi <= self.shape) and np.all(hi > lo), "Outside scan")
        data = np.zeros(hi - lo, "u1")
        seen = np.zeros_like(data, dtype=bool)
        ranges = (range(a, b+1) for a, b in zip(lo // self.stride, (hi-1) // self.stride))
        for key in itertools.product(*ranges):
            chunk = self._chunk(key)
            if chunk is None:
                continue
            start = self.stride * key
            a, b = np.maximum(lo, start), np.minimum(hi, start + self.stride)
            dst = tuple(map(slice, a-lo, b-lo))
            data[dst] = chunk[tuple(map(slice, a-start, b-start))]
            seen[dst] = True
        return data, seen


def save_zarr(path, slab):
    """Simple single-scale array in a group, with uncompressed, padded edge chunks."""
    need(isinstance(slab,np.ndarray) and slab.ndim==3 and slab.dtype==np.uint8
         and min(slab.shape)>0, "Expected a nonempty 3D uint8 array")
    root = Path(path)
    root.mkdir()
    (root / ".zgroup").write_text('{"zarr_format":2}', encoding="ascii")
    axes = [{"name": a, "type": "space"} for a in "zyx"]
    (root / ".zattrs").write_text(json.dumps({"multiscales": [{
        "version": "0.4", "axes": axes, "datasets": [{"path": "0",
        "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]}]}]}), encoding="ascii")
    arr = root / "0"
    arr.mkdir()
    d, h, w = slab.shape
    block = (d, min(256, h), min(256, w))
    meta = dict(zarr_format=2, chunks=block, shape=slab.shape, compressor=None,
                filters=None, fill_value=0, order="C", dtype="|u1", dimension_separator=".")
    (arr / ".zarray").write_text(json.dumps(meta), encoding="ascii")
    for i, y in enumerate(range(0, h, block[1])):
        for j, x in enumerate(range(0, w, block[2])):
            sub = slab[:, y:y+block[1], x:x+block[2]]
            dst = np.zeros(block, "u1")
            dst[:, :sub.shape[1], :sub.shape[2]] = sub
            (arr / f"0.{i}.{j}").write_bytes(dst.tobytes())
