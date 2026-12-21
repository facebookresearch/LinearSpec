# (c) Meta Platforms, Inc. and affiliates.
# Portions adapted from SGLang 0.5.21, sglang/srt/model_executor/forward_batch_info.py.
# Copyright 2023-2024 SGLang Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""SGLang 0.5.21: defer media release through the final stream event
and cache position offsets for speculative verification."""
from __future__ import annotations

from typing import Any

SB = "sglang.srt.managers.schedule_batch"
BRP = "sglang.srt.managers.scheduler_components.batch_result_processor"
FBI = "sglang.srt.model_executor.forward_batch_info"
_DEFER: dict[str, Any] = {"on": False, "list": []}
_DELTAS: dict[Any, Any] = {}


def _patch_schedule_batch(module: Any) -> None:
    cls = module.MultimodalInputs
    if getattr(cls, "_ls_release_late", False):
        return
    orig = cls.release_features

    def release_features(self: Any) -> None:
        if _DEFER["on"]:
            _DEFER["list"].append(self)
            return
        orig(self)

    cls.release_features = release_features
    cls._ls_release_late = True


def _patch_batch_result_processor(module: Any) -> None:
    n = 0
    for name in dir(module):
        c = getattr(module, name)
        if not (
            isinstance(c, type)
            and c.__module__ == module.__name__
            and "process_batch_result_decode" in c.__dict__
        ):
            continue
        if getattr(c, "_ls_release_late", False):
            continue
        orig = c.process_batch_result_decode

        def process_batch_result_decode(
            self: Any, batch: Any, result: Any, _orig: Any = orig
        ) -> Any:
            _DEFER["on"] = True
            try:
                return _orig(self, batch, result)
            finally:
                _DEFER["on"] = False
                late, _DEFER["list"] = _DEFER["list"], []
                for mm in late:
                    mm.release_features()

        c.process_batch_result_decode = process_batch_result_decode
        c._ls_release_late = True
        n += 1
    if n != 1:
        raise RuntimeError(
            f"Expected one decode result processor class in {module.__name__}, found {n}"
        )


def _patch_forward_batch_info(module: Any) -> None:
    import torch

    fb = module.ForwardBatch
    if getattr(fb, "_ls_mrope_nosync", False):
        return

    def compute_spec_mrope_positions(
        self: Any, model_runner: Any, batch: Any, seq_positions: Any = None
    ) -> None:
        batch_size = self.seq_lens.shape[0]
        device = model_runner.device
        mm_inputs = batch.multimodal_inputs or [None] * batch_size
        offsets = getattr(batch, "_linear_spec_offsets", None)
        if offsets is not None and len(offsets) != batch_size:
            raise ValueError("M-RoPE offsets do not match the verification batch")
        if seq_positions is None:
            seq_positions = batch.spec_info.positions
        seq_positions = seq_positions.view(batch_size, -1)
        if offsets is None and all(m is None for m in mm_inputs):
            delta = torch.zeros((batch_size, 1), dtype=torch.int64, device=device)
        else:
            vals = (
                offsets
                if offsets is not None
                else tuple(
                    0 if m is None else int(m.mrope_position_delta.reshape(-1)[0])
                    for m in mm_inputs
                )
            )
            key = (vals, str(device))
            delta = _DELTAS.get(key)
            if delta is None:
                if len(_DELTAS) > 256:
                    _DELTAS.clear()
                delta = (
                    torch.tensor(vals, dtype=torch.int64)
                    .view(batch_size, 1)
                    .pin_memory()
                    .to(device, non_blocking=True)
                )
                _DELTAS[key] = delta
        self.mrope_positions = (
            (seq_positions + delta).flatten().unsqueeze(0).repeat(3, 1)
        )

    fb.compute_spec_mrope_positions = compute_spec_mrope_positions
    fb._ls_mrope_nosync = True


_PATCHES = {
    SB: _patch_schedule_batch,
    BRP: _patch_batch_result_processor,
    FBI: _patch_forward_batch_info,
}
