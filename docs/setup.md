# Installation

Use a checkout of the repository for the scripts and example configurations. Run commands from its root. The CPU reference path, training and serving do not all need the same packages. In particular, **use separate Python environments for training and SGLang**: the two stacks use different Transformers, tokenizers and FlashInfer versions. The reference environments used Linux and Python 3.12. Choose PyTorch wheels appropriate to your hardware.

## CPU reference

```bash
python3.12 -m venv .venv-core
source .venv-core/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q tests/integration/test_lift.py
```

This check uses small synthetic tensors. It does not need a GPU, model weights, a hosted service or a data download. The full training and serving paths require additional packages.

## Training and capture

From a fresh shell, create the training environment. Speculators is an external dependency, not a copy included here. The reference revision is `e3041ddb4e58d8d0fad86f938f44423bdf424ae9` (`0.9.0.dev45`). Install from a separate source checkout including its matching `hs_connectors` subproject.

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e '.[train,test]'
SPEC_DIR="$(mktemp -d)/speculators"
git clone https://github.com/vllm-project/speculators.git "$SPEC_DIR"
git -C "$SPEC_DIR" checkout --detach e3041ddb4e58d8d0fad86f938f44423bdf424ae9
python -m pip install "$SPEC_DIR/hs_connectors" "$SPEC_DIR"
python -m pip check
```

Check the entire local CPU path in the training environment:

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests/integration/test_capture_to_draft.py
```

This uses a randomly initialized 24-layer Qwen3.5 with reduced widths. It captures layer inputs, fits a rank-256 projection, runs a backward pass and an optimizer step, saves a draft, reloads it without the fitted initializer, and evaluates every eligible anchor of a synthetic document. It is not a benchmark. Run `linear_spec.data.capture --device cpu` as a fresh Python process so Transformers can select its PyTorch kernels. For CPU capture only, a separate environment with PyTorch, safetensors and Transformers 5.12.1 without optional GPU extensions also works.

For optional response generation using vLLM, install `python -m pip install -e '.[regenerate]'` in the training environment. The paper used PyTorch 2.13.0, Transformers 5.16.1, vLLM 0.30.0 and flash-linear-attention 0.5.2. Use **your own local** model and data directories; do not put them in the checkout. See [data preparation](data.md), [entry projection](lift.md) and [training](training.md).

## Serving

The fused LinearSpec serving kernel requires a full NVIDIA A100 (SM80, 108 SMs). Do not assume it runs on H100 or on an A100 partition. This restriction is specific to the fused serving path, not to CPU tests. Use a fresh shell and a supported CUDA installation. The runtime depends on SGLang internals and is version-specific. The fused pointer head compiles a CUDA extension at runtime: install the CUDA toolkit (including `nvcc`), a compatible C++ compiler and Ninja, and use a writable extension cache.

```bash
python3.12 -m venv .venv-serve
source .venv-serve/bin/activate
python -m pip install -e '.[serve]'
python -m pip check
```

The reference environment used SGLang 0.5.21, sglang-kernel 0.4.7 and Transformers 5.12.1. See [inference and evaluation](inference.md). Installing the package alone should not enable any SGLang overrides.
