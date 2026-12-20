# Installation

Use a checkout of the repository for the scripts and example configurations. Run commands from its root. The core CPU check uses only the test extra. The [reference decoder](reference.md) needs the training environment. In particular, **use separate Python environments for training and SGLang**: the two stacks use different Transformers, tokenizers and FlashInfer versions. The reference environments used Linux and Python 3.12. Choose PyTorch wheels appropriate to your hardware.

## Core CPU check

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

Verify the training dependencies before running the end-to-end CPU example. A skipped integration test is not a successful installation.

```bash
python -m linear_spec.doctor train
python -c 'from linear_spec.speculators_ext.model import LinearSpecDraftModel'
python examples/quickstart.py --work-dir ../linearspec-demo
```

This uses a randomly initialized 24-layer Qwen3.5 with reduced widths. It captures layer inputs, fits a rank-256 projection, runs four optimizer steps, saves a draft, reloads it without the fitted initializer, and evaluates every eligible anchor of a synthetic document. It is not a benchmark. Run `linear_spec.data.capture --device cpu` as a fresh Python process so Transformers can select its PyTorch kernels. For CPU capture only, a separate environment with PyTorch, safetensors and Transformers 5.12.1 without optional GPU extensions also works.

For optional response generation using vLLM, install `python -m pip install -e '.[regenerate]'` in the training environment. The paper used PyTorch 2.13.0, Transformers 5.16.1, vLLM 0.30.0 and flash-linear-attention 0.5.2. Use **your own local** model and data directories; do not put them in the checkout. See [data preparation](data.md), [entry projection](lift.md) and [training](training.md).

## Images and synthetic inputs

Install `python -m pip install -e '.[vision]'` in the training environment, then run `python -m linear_spec.doctor vision`. Use the [image guide](multimodal.md) for local PNG/JPEG files and synthetic charts or documents. No model or data is downloaded by the examples.

## Serving

The fused LinearSpec serving kernel requires a full NVIDIA A100 (SM80, 108 SMs). Do not assume it runs on H100 or on an A100 partition. This restriction is specific to the fused serving path, not to CPU tests. Use a fresh shell and a supported CUDA installation. The runtime depends on SGLang internals and is version-specific. The fused pointer head compiles a CUDA extension at runtime: install the CUDA toolkit (including `nvcc`), a compatible C++ compiler and Ninja, and use a writable extension cache.

```bash
python3.12 -m venv .venv-serve
source .venv-serve/bin/activate
python -m pip install -e '.[serve]'
python -m pip check
```

The reference environment used SGLang 0.5.21, sglang-kernel 0.4.7 and Transformers 5.12.1. See [inference and evaluation](inference.md). Installing the package alone does not enable any SGLang overrides.

## Preflight and troubleshooting

- `python -m linear_spec.doctor` recommends a text workflow for the current environment. It selects `serve` only with a full SM80 device (108 SMs) and SGLang installed; otherwise it checks `reference`. It never starts a server, changes environments or installs packages. Use `python -m linear_spec.doctor serve` to check a specific workflow. This checks direct dependencies, not every transitive constraint; run `python -m pip check` as well.
- If `pip check` reports a `cuda-tile` version conflict, use the version required by SGLang in a dedicated serving environment. The 0.5.21 distribution used for testing declares `cuda-tile==1.6.0rc5`, not `1.6.0`. A successful import does not resolve a dependency conflict.
- If extension compilation fails, check `nvcc --version`, `ninja --version` and `c++ --version`. Point `CUDA_HOME` to the matching toolkit. Set `PYTORCH_NVCC="$CUDA_HOME/bin/nvcc"` in the launch environment if an incompatible compiler cache wraps `nvcc`.
- Without the fused kernel's hardware, use [reference text generation](reference.md) in the training environment. This is a correctness path, not a throughput alternative.
- To run the offline CPU checks locally or in CI, use `bash scripts/check_cpu.sh core` after installing `.[test]`, or `bash scripts/check_cpu.sh train` after installing the training dependencies and Speculators. The training check verifies the draft import before collecting tests. CUDA-only tests require a separate GPU run.
