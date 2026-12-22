"""Shift each column of a surface volume in depth, then pool it for 9 µm ink models.

`apply_shift` moves the stack so the sheet sits at the same depth everywhere.
`pool_21` makes exactly the input the official ink_9um models expect
(villa `prepare_9um_isotropic_input`: 84 centred layers of a 2.4 µm stack,
rounded mean of 4 -> 21 layers). With a zero shift the output is identical,
byte for byte, to the official preparation.
"""
from __future__ import annotations

import math

import numpy as np

OUTPUT_Z = 21
POOL_Z = 4
INPUT_Z = OUTPUT_Z * POOL_Z


def centered_slice(length: int, requested: int) -> tuple[int, int]:
    """Same rule as villa: centred half-open slice, odd margin before it."""
    if requested > length:
        raise ValueError(f"Cannot take {requested} centred layers from {length}")
    start = math.ceil((length - requested) / 2)
    return start, start + requested


def sample_layers(block: np.ndarray, z_index: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Linear sampling of `block` (Z,Y,X) at depth z_index[k] + shift[y,x] for each output k.

    Depths outside the stack are clamped to the first or last layer."""
    Z = block.shape[0]
    out = np.empty((len(z_index),) + block.shape[1:], np.float32)
    rows, cols = np.indices(block.shape[1:])
    for k, z in enumerate(z_index):
        zz = np.clip(z + shift, 0, Z - 1)
        z0 = np.floor(zz).astype(np.int64)
        z1 = np.minimum(z0 + 1, Z - 1)
        t = (zz - z0).astype(np.float32)
        a = block[z0, rows, cols].astype(np.float32)
        b = block[z1, rows, cols].astype(np.float32)
        out[k] = a + t * (b - a)
    return out


def pool_21(source, shift: np.ndarray | None = None, tile: int = 512) -> np.ndarray:
    """Return the (21, Y, X) uint8 model input from a (Z>=84, Y, X) 2.4 µm stack.

    `shift` (Y, X), in 2.4 µm layers, moves the sampling window per pixel:
    positive means the sheet is deeper than the middle layer.
    """
    Z, H, W = (int(v) for v in source.shape)
    z0, z1 = centered_slice(Z, INPUT_Z)
    out = np.zeros((OUTPUT_Z, H, W), np.uint8)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            block = np.asarray(source[:, y0:y1, x0:x1])
            if shift is None:
                sel = block[z0:z1].astype(np.float32)
            else:
                sel = sample_layers(block, np.arange(z0, z1, dtype=np.float32), shift[y0:y1, x0:x1])
            pooled = sel.reshape(OUTPUT_Z, POOL_Z, y1 - y0, x1 - x0).mean(axis=1)
            out[:, y0:y1, x0:x1] = np.rint(pooled).astype(np.uint8)
    return out


def shift_stack(source, shift: np.ndarray, tile: int = 512) -> np.ndarray:
    """Return the whole stack resampled by `shift` (same number of layers), uint8."""
    Z, H, W = (int(v) for v in source.shape)
    out = np.zeros((Z, H, W), np.uint8)
    zi = np.arange(Z, dtype=np.float32)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            block = np.asarray(source[:, y0:y1, x0:x1])
            out[:, y0:y1, x0:x1] = np.rint(sample_layers(block, zi, shift[y0:y1, x0:x1])).astype(np.uint8)
    return out
