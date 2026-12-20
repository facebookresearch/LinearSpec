# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Read local training checkpoints without importing the training framework."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor, nn

from ..target_model import checkpoint

SUBSET = 65_536


def load_subset(path: str, vocab: int) -> Tensor:
    with safe_open(path, framework="pt") as file:
        rank = file.get_tensor("token_rank")
    if (
        rank.ndim != 1
        or rank.numel() < SUBSET
        or rank.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"token_rank must contain at least {SUBSET} integer ids")
    ids = rank[:SUBSET].long()
    if ids.min() < 0 or ids.max() >= vocab or ids.unique().numel() != SUBSET:
        raise ValueError("token_rank must contain distinct in-vocabulary ids")
    return ids


def _config(raw: dict[str, Any], text: Any) -> SimpleNamespace:
    last = text.num_hidden_layers - 1
    top = list(range(last - 3, last + 1))
    geometry = (
        text.hidden_size,
        last,
        text.num_key_value_heads,
        text.linear_num_value_heads,
    )
    if geometry not in {(2048, 23, 2, 16), (2560, 31, 4, 32), (4096, 31, 4, 32)}:
        raise ValueError(f"Not a supported dense Qwen3.5 target: {geometry}")
    expected = {
        "top_layers": top,
        "top_lift_kv": [last - 4, last],
        "top_lift_conv": top[:-1],
        "top_lift_rank": 256,
        "markov_head": "gdn",
        "markov_pointer": True,
    }
    defaults = {
        "markov_state_layer": 30,
        "markov_pointer_layer": 31,
        "markov_rank": 256,
        "markov_pointer_width": 128,
        "lag_heads": 4,
        "lag_topk": 8,
        "block_size": 16,
        "top_lift_mode": "replace",
        "state_layer_map": [],
        "conv_history": "target",
        "top_estimate": "normed",
        "sample_from_anchor": False,
    }
    cfg = defaults | raw
    expected = (
        defaults
        | expected
        | {"markov_state_layer": last - 1, "markov_pointer_layer": last}
    )
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(
                f"LinearSpec requires {key}={value!r}, got {cfg.get(key)!r}"
            )
    if cfg["transformer_layer_config"]["hidden_size"] != text.hidden_size:
        raise ValueError("Draft and target hidden widths differ")
    return SimpleNamespace(**cfg)


def _verifier(model: nn.Module, target: str, text: Any) -> None:
    files = checkpoint.weight_map(target)
    prefix = (
        "model.language_model."
        if "model.language_model.embed_tokens.weight" in files
        else "model."
    )
    emb, norm = prefix + "embed_tokens.weight", prefix + "norm.weight"
    head = "lm_head.weight"
    if head not in files and text.tie_word_embeddings:
        head = emb
    tensors = checkpoint.load_tensors(
        target, {emb, norm, head}, files, dtype=torch.bfloat16
    )
    shape = (text.vocab_size, text.hidden_size)
    if (
        tensors[emb].shape != shape
        or tensors[head].shape != shape
        or tensors[norm].shape != (text.hidden_size,)
    ):
        raise ValueError("Unexpected verifier vocabulary or normalization shape")
    model.embed_tokens = nn.Embedding.from_pretrained(tensors[emb])
    model.verifier_norm = nn.RMSNorm(text.hidden_size, eps=text.rms_norm_eps)
    model.verifier_norm.weight = nn.Parameter(tensors[norm], requires_grad=False)
    # The fused head consumes only the weight. Share it on tied targets.
    model.verifier_lm_head = nn.Module()
    model.verifier_lm_head.weight = (
        model.embed_tokens.weight
        if head == emb
        else nn.Parameter(tensors[head], requires_grad=False)
    )


def load_draft(directory: str, target: str) -> nn.Module:
    """Materialize only what the serving kernel reads from a saved draft.

    Training-only layers and the below-top KV path are not needed: the
    latter's rows are read directly from the target's committed KV pool.
    """
    from ..models import target_top
    from ..speculators_ext.markov import GDNMarkovHead

    root = Path(directory)
    text = target_top.text_config(target)
    cfg = _config(json.loads((root / "config.json").read_text()), text)
    spec = target_top.gdn_spec(text)
    h, v = text.hidden_size, text.vocab_size
    width = h + 4 * text.num_key_value_heads * text.head_dim + 3 * spec.conv_dim
    model = nn.Module()
    model.config = cfg
    # Avoid initializing the large draft matrices. The rotary module below
    # has a non-persistent inv_freq buffer, so construct it on CPU instead.
    with torch.device("meta"):
        model.top = nn.ModuleList(target_top.GDNContinuation(text) for _ in range(3))
        model.markov = GDNMarkovHead(
            vocab_in=v,
            vocab_out=v,
            hidden=h,
            rank=cfg.markov_rank,
            num_k_heads=spec.num_k_heads,
            num_v_heads=spec.num_v_heads,
            head_k_dim=spec.head_k_dim,
            head_v_dim=spec.head_v_dim,
            eps=spec.rms_eps,
            pointer_kv=(text.num_key_value_heads, text.head_dim),
            pointer_width=cfg.markov_pointer_width,
        )
        model.top_lift_enc = nn.Linear(width, cfg.top_lift_rank, bias=False)
        model.top_lift_dec = nn.Linear(cfg.top_lift_rank, cfg.block_size * h)
        model.register_buffer("top_lift_mx", torch.empty(width))
        model.register_buffer("top_lift_sx", torch.empty(width))
    with torch.device("cpu"):
        model.top.append(
            target_top.AttentionContinuation(
                text, cfg.top_layers[-1], lag_heads=cfg.lag_heads, lag_topk=cfg.lag_topk
            )
        )
    with safe_open(root / "model.safetensors", framework="pt") as file:
        saved = {name: file.get_tensor(name) for name in model.state_dict()}
    model.load_state_dict(saved, strict=True, assign=True)
    if (
        not torch.isfinite(model.top_lift_mx).all()
        or not (torch.isfinite(model.top_lift_sx) & (model.top_lift_sx > 0)).all()
    ):
        raise ValueError("Invalid lift normalization statistics")
    _verifier(model, target, text)
    model.eval().requires_grad_(False)
    for param in model.parameters():
        param.data = param.data.to(torch.bfloat16)
    return model
