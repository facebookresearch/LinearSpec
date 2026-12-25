# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Generate target responses with a local vLLM engine and retain exact token IDs."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

from ._io import json_output, json_rows, local_directory, Row, write_row
from .prompts import prompt_id, prompt_text
from .regen_filter import validate


def _sampling(thinking: bool, greedy: bool, max_tokens: int | None) -> Row:
    limit = max_tokens or (16384 if thinking else 8192)
    if greedy:
        return {"temperature": 0.0, "max_tokens": limit}
    return {
        "max_tokens": limit,
        "temperature": 1.0 if thinking else 0.7,
        "top_p": 0.95 if thinking else 0.8,
        "top_k": 20,
        "presence_penalty": 1.5,
    }


def _response(key: str, result: Any, thinking: bool) -> Row:
    if not result.prompt_token_ids or len(result.outputs) != 1:
        raise ValueError("Expected prompt token IDs and exactly one completion")
    prompt = list(result.prompt_token_ids)
    completion = result.outputs[0]
    generated = list(completion.token_ids)
    row = {
        "id": key,
        "input_ids": prompt + generated,
        "loss_mask": [0] * len(prompt) + [1] * len(generated),
        "metadata": {
            "finish_reason": completion.finish_reason,
            "enable_thinking": thinking,
        },
    }
    validate(row)
    return row


def regenerate(
    engine: Any,
    prompts: Iterable[Row],
    params: dict[bool, Any],
    batch_size: int,
    thinking_fraction: float,
) -> Iterator[Row]:
    source = iter(prompts)
    while batch := list(islice(source, batch_size)):
        groups: dict[bool, list[int]] = {False: [], True: []}
        conversations = []
        for i, row in enumerate(batch):
            text = prompt_text(row)
            if not text or row.get("id") != prompt_id(text):
                raise ValueError("Expected the output of linear_spec.data.prompts")
            thinking = int(row["id"][:8], 16) < thinking_fraction * 2**32
            groups[thinking].append(i)
            conversations.append([{"role": "user", "content": text}])

        # A chat-template mode applies to a whole vLLM call, not to one request.
        responses = {}
        for thinking, indices in groups.items():
            if not indices:
                continue
            results = engine.chat(
                [conversations[i] for i in indices],
                sampling_params=params[thinking],
                chat_template_kwargs={"enable_thinking": thinking},
                use_tqdm=False,
            )
            for i, result in zip(indices, results, strict=True):
                responses[i] = _response(batch[i]["id"], result, thinking)
        for i in range(len(batch)):
            yield responses[i]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=local_directory, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--thinking-fraction", type=float, default=0.0)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args(argv)
    if not 0 <= args.thinking_fraction <= 1:
        parser.error("--thinking-fraction must be in [0,1]")
    if min(args.batch_size, args.tensor_parallel_size) < 1:
        parser.error("batch and tensor parallel sizes must be positive")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if not args.input.is_file() or not (args.model / "config.json").is_file():
        parser.error(
            "Expected a local prompt file and a model directory with config.json"
        )

    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1"
    )
    from vllm import LLM, SamplingParams

    with json_output(args.output) as stream:
        engine = LLM(
            model=str(args.model),
            trust_remote_code=False,
            load_format="safetensors",
            enable_prefix_caching=False,
            seed=args.seed,
            tensor_parallel_size=args.tensor_parallel_size,
        )
        params = {
            mode: SamplingParams(**_sampling(mode, args.greedy, args.max_tokens))
            for mode in (False, True)
        }
        rows = regenerate(
            engine,
            json_rows([args.input]),
            params,
            args.batch_size,
            args.thinking_fraction,
        )
        count = 0
        for row in rows:
            write_row(stream, row)
            count += 1
    print(json.dumps({"generated": count}))


if __name__ == "__main__":
    main()
