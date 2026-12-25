#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Run in an installed test environment. This script installs nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-core}" in
    core)
        python -m linear_spec.doctor core
        python -m pytest -q -p no:cacheprovider tests/integration/test_lift.py \
            tests/integration/test_doctor.py tests/integration/test_one_round.py \
            tests/data/test_pipeline.py tests/data/test_capture.py \
            tests/runtime/test_eval.py tests/model/test_pointer.py \
            tests/runtime/test_parity.py tests/runtime/test_torch_head.py tests/runtime/test_sweep.py \
            tests/runtime/test_paired.py tests/runtime/test_report.py tests/runtime/test_workloads.py
        ;;
    train)
        python -m linear_spec.doctor train
        python -c 'from linear_spec.speculators_ext.model import LinearSpecDraftModel'
        python -m pytest -q -p no:cacheprovider -rs tests
        ;;
    *) printf 'Usage: bash scripts/check_cpu.sh [core|train]\n' >&2; exit 2 ;;
esac
