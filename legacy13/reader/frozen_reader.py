"""Frozen Reader V3 for individual 17-plane surface renders.

Reader V3 weights © 2026 Domenico Russo, MIT (see Reader-V3-MIT.txt).
No model download, pickle, fitting, implicit depth reversal or test augmentation.
"""
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


WEIGHT_SHA256 = "a77f0f8b30d8d2e1216ac70d77470ac495459b9f61c34fccf9bfe3d2d5099263"
ARCHIVED_SHA256 = "a11f5abb6b4029584710a0f0895f5a089bb3eb094eca81a33c7c32e4860c5915"
DEFAULT_WEIGHTS = Path(__file__).resolve().with_name("reader-v3-arrays.npz")


def robust(stack):
    """Per-patch robust normalization over all 17 planes, preserving depth order."""
    if not isinstance(stack, np.ndarray) or stack.dtype != np.uint8:
        raise TypeError("input must be a uint8 NumPy array")
    if stack.ndim != 3 or stack.shape[0] != 17:
        raise ValueError("expected shape (17, height, width)")
    h, w = stack.shape[1:]
    if min(h, w) < 32 or h % 32 or w % 32 or h * w < 2048:
        raise ValueError("H and W must be multiples of 32 with at least two bottleneck pixels")
    counts = np.bincount(stack.reshape(-1), minlength=256)
    cumulative = np.cumsum(counts)

    def quantile(p):
        rank = (stack.size - 1) * p
        i = cumulative.searchsorted(int(rank), side="right")
        j = cumulative.searchsorted(int(np.ceil(rank)), side="right")
        return i + (j - i) * (rank - int(rank))

    med = quantile(.5)
    dev = np.abs(np.arange(256) - med)
    order = dev.argsort()
    ranks = [(stack.size - 1) // 2, stack.size // 2]
    center = np.cumsum(counts[order]).searchsorted(ranks, side="right")
    mad = dev[order[center]].mean()
    clip = np.clip(stack.astype(np.float32), float(quantile(.01)), float(quantile(.99)))
    scale = float(1.4826 * mad) or float(clip.std()) or 1.
    return (clip - med).astype(np.float32) / scale


class ReaderV3:
    """Single frozen checkpoint. Instantiate once and reuse for paired comparisons."""

    def __init__(self, weights=DEFAULT_WEIGHTS, device="cpu"):
        self.device = torch.device(device)
        if Path(weights).stat().st_size not in (138_270_906, 128_159_618):
            raise ValueError("unexpected Reader V3 archive length")
        blob = Path(weights).read_bytes()
        self.weight_sha256 = hashlib.sha256(blob).hexdigest()
        if self.weight_sha256 not in (WEIGHT_SHA256, ARCHIVED_SHA256):
            raise ValueError("expected the pinned Reader V3 numeric NPZ")
        with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
            self.w = {k: torch.from_numpy(arrays[k]).to(self.device) for k in arrays.files}
        if (len(self.w) != 264 or sum(v.numel() for v in self.w.values()) != 34_546_498
                or any(v.dtype != torch.float32 for v in self.w.values())):
            raise ValueError("unexpected Reader V3 tensor layout")

    def _pair(self, name):
        return self.w[name + ".weight"], self.w.get(name + ".bias")

    def _unit(self, x, name, stride=1, activate=True):
        weight, bias = self._pair(name + ".conv")
        x = F.conv2d(x, weight, bias, stride=stride, padding=weight.shape[-1] // 2)
        weight, bias = self._pair(name + ".norm")
        x = F.instance_norm(x, weight=weight, bias=bias)
        return F.leaky_relu(x, .01) if activate else x

    @torch.inference_mode()
    def __call__(self, stack):
        """Return H×W float32 ink scores for one (17,H,W) uint8 stack."""
        return self.forward_normalized(robust(stack))

    @torch.inference_mode()
    def forward_normalized(self, stack):
        """Use already verified full-window normalization, preserving layer order."""
        if stack.ndim != 3 or stack.shape[0] != 17 or stack.dtype != np.float32 or not np.isfinite(stack).all():
            raise ValueError("Expected a finite float32 normalized window")
        x = torch.from_numpy(np.ascontiguousarray(stack))[None, None].to(self.device)
        for i in (0, 3):
            x = F.conv3d(x, *self._pair(f"depth_fusion.features.{i}"), padding=1)
            weight, bias = self._pair(f"depth_fusion.features.{i+1}")
            x = F.leaky_relu(F.instance_norm(x, weight=weight, bias=bias), .01)
        attention = F.conv3d(x, *self._pair("depth_fusion.attention_logits")).float().softmax(2)
        x = torch.cat(((attention.to(x.dtype) * x).sum(2), x.amax(2)), dim=1)
        del attention
        x = self._unit(x, "network.shared_encoder.stem.convs.0")
        skips = []
        for i, blocks in enumerate((1, 3, 4, 6, 6, 6)):
            for j in range(blocks):
                prefix = f"network.shared_encoder.stages.{i}.blocks.{j}."
                down = i > 0 and j == 0
                residual = F.avg_pool2d(x, 2) if down else x
                if prefix + "skip.1.conv.weight" in self.w:
                    residual = self._unit(residual, prefix + "skip.1", activate=False)
                x = self._unit(x, prefix + "conv1", stride=2 if down else 1)
                x = self._unit(x, prefix + "conv2", activate=False)
                x = F.leaky_relu(x + residual, .01)
            skips.append(x)
        for i, skip in enumerate(skips[-2::-1]):
            x = F.conv_transpose2d(x, *self._pair(f"network.shared_decoder.transpconvs.{i}"),
                                   stride=2)
            x = self._unit(torch.cat((x, skip), 1), f"network.shared_decoder.stages.{i}.convs.0")
        y = F.conv2d(x, *self._pair("network.task_heads.ink")).float().sigmoid()[0, 0]
        result = y.cpu().numpy()
        if result.shape != stack.shape[1:] or not np.isfinite(result).all():
            raise ArithmeticError("invalid Reader V3 output")
        return result.copy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stack", type=Path, help="17×H×W uint8 .npy surface render")
    p.add_argument("out", type=Path, help="new H×W float32 .npy output")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    if args.stack.suffix.lower() != ".npy" or args.out.suffix.lower() != ".npy":
        p.error("input and output must both be .npy")
    if args.out.exists():
        p.error("choose a new output path")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    stack = np.load(args.stack, allow_pickle=False)
    y = ReaderV3(args.weights)(stack)
    with args.out.open("xb") as stream:
        np.save(stream, y, allow_pickle=False)
    print(args.out, y.shape, y.dtype, hashlib.sha256(y.tobytes()).hexdigest())


if __name__ == "__main__":
    main()
