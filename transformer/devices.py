"""Opt-in Torch inference for Puffin. Importing this module needs only NumPy."""
import os
import re

import numpy as np

from .inference import BOS, D, EPS, H, L, V, Model, verified


def load_device(checkpoint_path, device):
    """Load verified weights on the requested Torch device, with no fallback."""
    if not isinstance(device, str) or not re.fullmatch(r"torch-cpu|cuda(?::(?:0|[1-9][0-9]*))?", device):
        raise ValueError("expected torch-cpu, cuda or cuda:N")
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"{device} requires a working PyTorch installation") from exc

    if device == "torch-cpu":
        target = torch.device("cpu")
    else:
        if torch.version.cuda is None or not torch.cuda.is_available():
            raise RuntimeError(f"{device} requested but CUDA is unavailable in this PyTorch environment")
        index = torch.cuda.current_device() if device == "cuda" else int(device[5:])
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"{device} is outside the visible CUDA device range")
        target = torch.device("cuda", index)
    _check_precision(torch, target)
    return TorchModel(verified(checkpoint_path), target)


def _check_precision(torch, target):
    # Respect the host application's settings. Do not change process-wide flags.
    cuda = target.type == "cuda"
    backend = torch.backends.cuda if cuda else torch.backends.mkldnn
    mode = getattr(getattr(backend, "matmul", None), "fp32_precision", None)
    if mode is None:
        mode = torch.get_float32_matmul_precision()
    if mode not in ("none", "ieee", "highest") or (
        cuda and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
    ):
        raise RuntimeError("Puffin requires full float32 matmul precision, without TF32 or BF16")


class _Cache:
    """One opaque, device-resident KV allocation per generation request."""

    def __init__(self, model):
        self.model = model
        self.size = 0
        self.buffer = model.words.new_empty((L, 2, H, model.context, D // H))


class TorchModel(Model):
    """Reuse Model's byte API and seeded sampler with a Torch forward pass."""

    def __init__(self, source, target):
        import torch

        self.device = "torch-cpu" if target.type == "cpu" else str(target)
        self.segment = source.segment
        self.context = source.context
        self.codec = source.codec
        self.weights_sha256 = source.weights_sha256
        self.merges_sha256 = source.merges_sha256

        def copy(array):
            return torch.tensor(array, dtype=torch.float32, device=target)

        self.blocks = [tuple(map(copy, block)) for block in source.blocks]
        self.gain, self.pos, self.words = map(copy, (source.gain, source.pos, source.words))
        self._future = torch.ones((self.context, self.context), dtype=torch.bool, device=target).triu(1)
        if self.segment:
            blocks = torch.arange(self.context, device=target) // self.segment
            self._future |= blocks[:, None] != blocks[None, :]

    def forward(self, ids, cache=None, *, last=False, skip_after_bos=0):
        """Return NumPy float32 logits. Pass a fresh list for each cached prefix."""
        import torch
        import torch.nn.functional as F

        if cache is not None and (not isinstance(cache, list) or (
            cache and (len(cache) != 1 or not isinstance(cache[0], _Cache) or cache[0].model is not self)
        )):
            raise ValueError("expected a fresh list or this model's Torch cache")
        offset = cache[0].size if cache else 0
        n = len(ids)
        end = offset + n
        if not 1 <= n <= self.context - offset:
            raise ValueError("context extent")
        tokens = np.asarray(ids)
        if tokens.ndim != 1 or tokens.dtype.kind not in "iu" or tokens.min() < 0 or tokens.max() >= V:
            raise ValueError("invalid token IDs")
        if skip_after_bos and (self.segment or cache is not None or tokens[0] != BOS or
                               type(skip_after_bos) != int or not 0 < skip_after_bos <= self.context - n):
            raise ValueError("invalid position ablation")

        target = self.words.device
        _check_precision(torch, target)
        with torch.inference_mode(), torch.autocast(target.type, enabled=False):
            state = None
            if cache is not None:
                state = cache[0] if cache else _Cache(self)
            pos = self.pos[offset:end]
            if skip_after_bos:
                pos = torch.cat((self.pos[:1], self.pos[1 + skip_after_bos:n + skip_after_bos]))
            indices = torch.as_tensor(tokens.astype(np.int64), device=target)
            x = self.words[indices] + pos
            for i, (a, b, down, proj, qkv, up) in enumerate(self.blocks):
                y = F.layer_norm(x, (D,), a, eps=EPS) @ qkv.T
                q, k, v = y.reshape(n, 3, H, D // H).permute(1, 2, 0, 3).unbind()
                if state is not None:
                    keys, values = state.buffer[i]
                    keys[:, offset:end] = k
                    values[:, offset:end] = v
                    k, v = keys[:, :end], values[:, :end]
                scores = (q @ k.transpose(1, 2)) * ((D // H) ** -0.5)
                if n > 1 or self.segment:
                    scores.masked_fill_(self._future[offset:end, :end], -torch.inf)
                z = scores.softmax(dim=-1) @ v
                x = x + z.transpose(0, 1).reshape(n, D) @ proj.T
                y = F.layer_norm(x, (D,), b, eps=EPS) @ up.T
                x = x + F.gelu(y, approximate="tanh") @ down.T
            output = F.layer_norm(x[-1:] if last else x, (D,), self.gain, eps=EPS) @ self.words.T
            logits = output.cpu().numpy()
            if state is not None:
                state.size = end
                if not cache:
                    cache.append(state)
            return logits
