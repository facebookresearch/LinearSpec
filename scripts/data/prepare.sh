#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.

# One local text phase. Run from the repository root; see docs/data.md.
set -euo pipefail
if (( $# < 4 )); then
    printf 'Usage: bash scripts/data/prepare.sh MODEL_DIR PROMPTS_JSONL NEW_WORK_DIR LAYER_ID...\n' >&2
    exit 2
fi
model=$1
input=$2
work=$3
shift 3
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
mkdir -- "$work"
python -m linear_spec.data.prompts --input "$input" --output "$work/prompts.jsonl" \
    --tokenizer "$model" --max-tokens 4096
python -m linear_spec.data.regenerate --input "$work/prompts.jsonl" --model "$model" \
    --output "$work/raw.jsonl"
python -m linear_spec.data.regen_filter --input "$work/raw.jsonl" \
    --output "$work/regen.jsonl" --max-total-tokens 8192 --min-generated-tokens 17
python -m linear_spec.data.capture --input "$work/regen.jsonl" --model "$model" \
    --output "$work/captures" --seq-length 8192 --device cuda --ids "$@"
