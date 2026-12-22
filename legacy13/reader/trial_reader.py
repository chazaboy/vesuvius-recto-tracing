"""Batched inference for the RC8 CUDA timing protocol. See Reader-V3-MIT.txt."""
import numpy as np
import torch
import torch.nn.functional as F
from .frozen_reader import ReaderV3


class TrialReader(ReaderV3):
    def _logits(self, data):
        x = data[:,None]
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
        y = F.conv2d(x, *self._pair("network.task_heads.ink")).float().sigmoid()[:, 0]

        return y

    @torch.inference_mode()
    def predict(self, tiles):
        data = np.stack(tiles)
        if (self.device.type != 'cuda' or data.shape[1:] != (17,384,384)
                or data.dtype != np.float32 or len(data)>2 or not np.isfinite(data).all()):
            raise ValueError('Expect one or two finite normalized CUDA tiles')
        x = torch.from_numpy(data).to(self.device)
        maps = []
        for dims in ((),(2,),(3,),(2,3)):
            with torch.autocast('cuda',dtype=torch.float16):
                result = self._logits(x.flip(dims) if dims else x)
            if dims:
                result = result.flip(tuple(i-1 for i in dims))
            maps.append(result.float())
        return ((maps[0]+maps[1]+maps[2]+maps[3])*.25).cpu().numpy()
