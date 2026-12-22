"""Convert a single pinned Reader V3 checkpoint to numeric NPZ, without pickle.

Standard library only. Raw tensor bytes come from ZIP storage members. No
checkpoint code or metadata is executed, imported, or deserialized.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
import zipfile


SOURCE_SIZE = 138_379_659
SOURCE_SHA256 = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
LAYOUT_SHA256 = "6048c7e5ef89eb141c5d0cdd57946bb17c402de19fe53d69c948025f485cac72"
NPZ_SHA256 = "a77f0f8b30d8d2e1216ac70d77470ac495459b9f61c34fccf9bfe3d2d5099263"


def checked_layout():
    path = Path(__file__).resolve().with_name("reader_v3_layout.json")
    payload = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(payload).hexdigest() != LAYOUT_SHA256:
        raise ValueError("checkpoint layout mismatch")
    layout = json.loads(payload)
    if len(layout) != 264 or len({name for name, _ in layout}) != 264:
        raise ValueError("invalid layout count")
    return layout


def header(shape):
    """NPY v1 header for one little-endian C-order float32 tensor."""
    data = ("{'descr': '<f4', 'fortran_order': False, 'shape': " + repr(tuple(shape)) + ", }").encode("ascii")
    data += b" " * ((-11 - len(data)) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(data)) + data


def numeric_archive(source):
    if source.stat().st_size != SOURCE_SIZE:
        raise ValueError("unexpected checkpoint length")
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError("wrong checkpoint SHA-256")
    layout = checked_layout()
    output = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(payload)) as src, zipfile.ZipFile(output, "w") as dst:
        if src.read("reader-v3/byteorder") != b"little":
            raise ValueError("unexpected tensor byte order")
        count = 0
        for i, (name, shape) in enumerate(layout):
            if not re.fullmatch("[A-Za-z0-9_.]+", name):
                raise ValueError("unexpected tensor name")
            item = src.getinfo(f"reader-v3/data/{i}")
            if item.file_size != 4 * math.prod(shape) or item.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"unexpected storage layout for {name}")
            entry = zipfile.ZipInfo(name + ".npy", (1980, 1, 1, 0, 0, 0))
            entry.create_system = 0
            entry.external_attr = 0o600 << 16
            entry.compress_type = zipfile.ZIP_STORED
            dst.writestr(entry, header(shape) + src.read(item))
            count += math.prod(shape)
    if count != 34_546_498:
        raise ValueError("unexpected tensor count")
    return output.getvalue()


def convert(source, target):
    if target.exists():
        raise FileExistsError("choose a fresh output path")
    data = numeric_archive(source)
    if hashlib.sha256(data).hexdigest() != NPZ_SHA256:
        raise ValueError("converted archive SHA-256 mismatch")
    with target.open("xb") as out:
        out.write(data)
    return NPZ_SHA256


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="pinned reader-v3.pth from Hugging Face")
    parser.add_argument("npz", type=Path, help="new reader-v3-arrays.npz")
    args = parser.parse_args()
    print(convert(args.checkpoint, args.npz), args.npz)
