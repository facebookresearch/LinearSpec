# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Fit the shared encoder and slot-specific decoders in the entry projection."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor


def capture_layers(depth: int) -> list[int]:
    """Two attention layers surrounding the three inherited GDN layers."""
    if depth not in (24, 32):
        raise ValueError("Expected a 24- or 32-layer dense Qwen3.5 decoder")
    return list(range(depth - 5, depth))


def feature_names(depth: int) -> list[str]:
    start, *conv, end = capture_layers(depth)
    return ["emb", f"k{start}", f"v{start}", f"k{end}", f"v{end}"] + [
        f"conv{i}" for i in conv
    ]


def valid_anchors(mask: Tensor, block_size: int) -> Tensor:
    """The previous position and the entire supervised block must exist."""
    if mask.ndim != 1 or block_size < 2:
        raise ValueError("Expected a 1D loss mask and a block size of at least two")
    stop = max(1, mask.numel() - block_size + 1)
    return mask[1:stop].nonzero(as_tuple=True)[0] + 1


class _Moments:
    """Merge centered products, retaining neither full documents nor all anchors."""

    def __init__(self, x: Tensor, y: Tensor) -> None:
        self.count = 0
        self.mx = x.new_zeros(x.size(1))
        self.my = x.new_zeros(y.size(1))
        self.gram = x.new_zeros(x.size(1), x.size(1))
        self.cross = x.new_zeros(x.size(1), y.size(1))

    def update(self, x: Tensor, y: Tensor) -> None:
        n = x.size(0)
        if x.shape[1:] != self.mx.shape or y.shape != (n, self.my.numel()):
            raise ValueError("Inconsistent feature or response dimensions")
        # One additional row contributes the between-batch correction to both
        # centered products. Avoid subtracting raw second moments in float32.
        batch_x, batch_y = x.mean(0), y.mean(0)
        dx, dy = batch_x - self.mx, batch_y - self.my
        correction = (self.count * n / (self.count + n)) ** 0.5
        self.count += n
        self.mx.add_(dx, alpha=n / self.count)
        self.my.add_(dy, alpha=n / self.count)
        xc = torch.cat([x - batch_x, dx[None] * correction])
        yc = torch.cat([y - batch_y, dy[None] * correction])
        self.gram.addmm_(xc.T, xc)
        self.cross.addmm_(xc.T, yc)

    def standardize(self) -> Tensor:
        # The original fit standardizes X with sample std, leaving Y unscaled.
        sx = (self.gram.diagonal() / (self.count - 1)).clamp_min(0).sqrt()
        sx.clamp_min_(1e-4 * (self.count / (self.count - 1)) ** 0.5)
        self.gram.div_(sx[:, None]).div_(sx)
        self.cross.div_(sx[:, None])
        return sx


def _solve(gram: Tensor, cross: Tensor, hidden: int) -> None:
    """Replace cross with the two ridge solutions, in output column tiles."""
    scale = gram.diagonal().mean()
    if not (torch.isfinite(scale) and scale > 0):
        raise ValueError("Training features must be finite and vary across anchors")
    for strength, part in ((0.01, cross[:, :hidden]), (1.0, cross[:, hidden:])):
        system = gram.clone()
        system.diagonal().add_(strength * scale)
        lower = torch.linalg.cholesky(system)
        del system
        for chunk in part.split(4096, dim=1):
            chunk.copy_(torch.cholesky_solve(chunk, lower))
        del lower


def _reduce_rank(gram: Tensor, weights: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """Factor the ridge predictions, not the unweighted coefficient matrix.

    Work in feature space to avoid a (block_size * hidden_size)^2 allocation.
    If R.T @ R = X.T @ X, then R @ W and X @ W have the same right singular
    vectors. Recover those vectors via the smaller left eigensystem.
    """
    values, basis = torch.linalg.eigh(gram)
    root = basis.T * values.clamp_min(0).sqrt()[:, None]
    del basis, values
    moment = torch.zeros_like(gram)
    for chunk in weights.split(4096, dim=1):
        part = root @ chunk
        moment.addmm_(part, part.T)
        del part
    values, basis = torch.linalg.eigh(moment)
    if not (torch.isfinite(values[-1]) and values[-1] > 0):
        raise ValueError("The fitted projection has no finite variance")
    s2 = values[-rank:]
    if (s2 <= 0).any():
        raise ValueError("Insufficient independent training examples for this rank")
    decoder = (weights.T @ (root.T @ basis[:, -rank:])) / s2.sqrt()
    return weights @ decoder, decoder.T.contiguous()


@torch.no_grad()
def fit_lift(
    batches: Iterable[tuple[Tensor, Tensor]], rank: int = 256
) -> dict[str, Tensor]:
    """Fit from batches of features [N, D] and layer inputs [N, B, H]."""
    stats = None
    response_shape = None
    for x, y in batches:
        if x.ndim != 2 or y.ndim != 3 or y.size(1) < 2 or x.size(0) != y.size(0):
            raise ValueError("Expected matching [N, D] and [N, B, H] tensors")
        if not x.size(0):
            continue
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x, target = x.to(dtype), y.flatten(1).to(dtype)
        if stats is None:
            response_shape = y.shape[1:]
            stats = _Moments(x, target)
        if response_shape != y.shape[1:]:
            raise ValueError("Block size and hidden size must be constant")
        stats.update(x, target)
    if stats is None or response_shape is None or stats.count < 2:
        raise ValueError("Need at least two valid anchors in training captures")
    if not 1 <= rank <= min(stats.count - 1, *stats.cross.shape):
        raise ValueError("Rank exceeds available examples or feature dimensions")
    sx = stats.standardize()
    _solve(stats.gram, stats.cross, response_shape[-1])
    encoder, decoder = _reduce_rank(stats.gram, stats.cross, rank)
    return {
        "E": encoder,
        "D": decoder,
        "c": stats.my.reshape(response_shape),
        "mx": stats.mx,
        "sx": sx,
    }
