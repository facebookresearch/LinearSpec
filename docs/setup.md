# Installation

Run these commands from a checkout on Linux with Python 3.12. The scripts and example configurations live in the checkout. Choose PyTorch wheels appropriate to your hardware. Installing dependencies needs access to the packages; the synthetic examples themselves run offline.

**Use separate environments for training and SGLang.** They pin different Transformers, tokenizers and FlashInfer versions. Start each section in a fresh shell. For text generation without SGLang use the [reference decoder](reference.md) in the training environment, including on native BF16 CUDA devices such as H100.

## Core CPU check

```bash
python3.12 -m venv .venv-core
source .venv-core/bin/activate
python -m pip install -e '.[test]'
python -m pip check
python -m linear_spec.doctor core
python examples/one_round.py
python -m pytest -q tests/integration/test_lift.py tests/integration/test_one_round.py
```

This check uses small synthetic tensors. It does not need a GPU, model weights, a hosted service or a data download. The full training and serving paths require additional packages.

## Training and capture

For the CPU example and local training, use the published Speculators package. It pulls in its matching `hs-connectors==0.9.0`. Both packages remain external dependencies. You do not need a separate source checkout.

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e '.[train,test]' 'speculators==0.9.0'
python -m pip check
```

The original research environment used [Speculators revision `e3041dd`](https://github.com/vllm-project/speculators/tree/e3041ddb4e58d8d0fad86f938f44423bdf424ae9) (`0.9.0.dev45` with `hs-connectors==0.8.1a45`). If you already have this pair, it is also supported. Do not mix versions across the two pairs.

Verify the training dependencies before running the [end-to-end CPU example](quickstart.md). The preflight checks the Speculators and `hs-connectors` versions together. A skipped integration test is not a successful installation. Run the example **once**; if you ran it from the README, choose a different, nonexistent `--work-dir` for another run.

```bash
python -m linear_spec.doctor train
python -c 'from linear_spec.speculators_ext.model import LinearSpecDraftModel'
python examples/quickstart.py --work-dir ../linearspec-demo
```

This uses a randomly initialized 24-layer Qwen3.5 with reduced widths. It captures layer inputs, fits a rank-256 projection, runs four optimizer steps, saves a draft, reloads it without the fitted initializer, and evaluates every eligible anchor of a synthetic document. It is not a benchmark. Run `linear_spec.data.capture --device cpu` as a fresh Python process so Transformers can select its PyTorch kernels. For CPU capture only, a separate environment with PyTorch, safetensors and Transformers 5.12.1 without optional GPU extensions also works.

For response generation with vLLM, install `python -m pip install -e '.[regenerate]'` in the training environment, then rerun `python -m pip check`. This extra is **required** for `scripts/data/prepare.sh`, but not if you supply tokenized responses yourself. The paper used PyTorch 2.13.0, Transformers 5.16.1, vLLM 0.30.0 and flash-linear-attention 0.5.2. Use **your own local** model and data directories; do not put them in the checkout. See [data preparation](data.md), [entry projection](lift.md) and [training](training.md).

## Images and synthetic inputs

Install `python -m pip install -e '.[vision]'` in the training environment, then run `python -m linear_spec.doctor vision`. Use the [image guide](multimodal.md) for local PNG/JPEG files and synthetic charts or documents. No model or data is downloaded by the examples.

## Serving

The **persistent LinearSpec head** targets a full NVIDIA A100 (SM80, 108 SMs) by default. LinearSpec 4B also has an [experimental H100 96 GB path](hopper.md). Do not use a partitioned GPU. It compiles a CUDA extension at runtime. Install the CUDA toolkit (including `nvcc`), a compatible C++ compiler and Ninja, and use a writable extension cache. The server depends on SGLang 0.5.21 internals, sglang-kernel 0.4.7 and Transformers 5.12.1.

**Check wheel availability first.** SGLang 0.5.21 requires exactly `cuda-tile==1.6.0rc5`. The source archive is a placeholder that tries to fetch the NVIDIA wheel; it cannot build the package from source offline. Your package source must provide the actual compatible wheel. The commands below require a binary for this dependency so a missing wheel fails explicitly.

```bash
python3.12 -m venv .venv-serve
source .venv-serve/bin/activate
python -m pip install --dry-run --only-binary=:all: --no-deps 'cuda-tile==1.6.0rc5'
python -m pip install --only-binary=cuda-tile -e '.[serve]'
python -m pip check
python -m linear_spec.doctor serve
python scripts/checks/serving.py
```

The last command runs the [serving installation checks](gpu_checks.md) in fresh Python processes. It needs access to the checkout's test files but no verifier or draft. Do not treat passing imports as a replacement for a clean dependency check.

If the first pip command reports **no matching distribution**, stop. Obtain the compatible `1.6.0rc5` wheel from a trusted package source before installing the serving stack, or use the [reference decoder](reference.md) in the training environment. Stable `1.6.0` does **not** satisfy this pin. If you see it in an existing environment, leave that environment alone and use a new dedicated serving venv. Do not bypass the dependency check or downgrade a shared installation. A successful import or server `--dry-run` is not proof of a consistent environment.

**Tested environment versus supported installation.** We exercised 4B text and image generation, CUDA graph replay and batched drafting in an isolated environment with SGLang 0.5.21 and stable `cuda-tile==1.6.0`. These LinearSpec checks passed on full SM80 and the tested 132-SM H100, but `pip check` and `linear_spec.doctor serve` correctly report an unsatisfied dependency there. `1.6.0rc5` is a release candidate, not an alias for `1.6.0`. Those runs do not establish compatibility for every operator. Do not use that mixed environment as a lockfile or disable the version check.

The worker relies on SGLang internals, including draft-block preparation, target verification, recurrent-state commit and multimodal position handling. A newer release that drops a dependency still needs a separate port and an end-to-end correctness check. Keep the serving environment separate from training.

For the experimental PyTorch head, replace the last two commands with `python -m linear_spec.doctor serve-torch` and `python scripts/checks/serving.py --head-backend torch`. This mode checks the same SGLang dependencies and native BF16, without the persistent head's SM count or extension toolchain checks. Installing the package does not enable SGLang overrides. See [inference and evaluation](inference.md) for launch commands.

## Preflight and troubleshooting

`python -m linear_spec.doctor` prints a JSON report. It checks the environment, not the target model. It selects the persistent `serve` preflight with a full SM80 device (108 SMs) or an explicitly opted-in [H100 96 GB](hopper.md), native BF16 and SGLang installed. Otherwise it checks `reference` and suggests `--device cuda` for native BF16 CUDA or `--device cpu` without it. To check one workflow explicitly, pass `core`, `train`, `vision`, `reference`, `serve` or `serve-torch`.

On H100, the persistent preflight applies to LinearSpec 4B only. For 2B or 9B use `python -m linear_spec.doctor serve-torch` and omit `--batched`; see the [launcher matrix](../README.md#linearspec-serving-hardware).

- `workflow` and `device` describe the recommended path, **not** a successful check. Read `issues` and `hints`: the command exits nonzero if it finds problems. It reports selected package versions, tools and hardware; it does not install packages, load a checkpoint, compile a kernel or launch a server. Run `python -m pip check` as well to check transitive requirements.
- If extension compilation fails, check `nvcc --version`, `ninja --version` and `c++ --version`. Point `CUDA_HOME` to the matching toolkit. Set `PYTORCH_NVCC="$CUDA_HOME/bin/nvcc"` in the launch environment if an incompatible compiler cache wraps `nvcc`.
- Without the fused kernel's hardware, use [reference text generation](reference.md) in the training environment. This is a correctness path, not a throughput alternative.

## CPU tests and CI

Use `bash scripts/check_cpu.sh core` after installing `.[test]`, or `bash scripts/check_cpu.sh train` after installing the training dependencies and Speculators. The training check verifies the draft import before collecting tests. CUDA-only tests require a separate GPU run.

The [GitHub Actions template](ci/cpu.yml) runs the core suite on Ubuntu 24.04. A maintainer can opt in by copying it to `.github/workflows/cpu.yml` in a repository with Actions enabled. It checks out with read-only permissions, installs CPU dependencies and tests the package without a model download. The template is inactive in this distribution.
