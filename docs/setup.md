# Installation

Run these commands from a checkout on Linux with Python 3.12. The scripts and example configurations live in the checkout. Choose PyTorch wheels appropriate to your hardware. Installing dependencies needs access to the packages; the synthetic examples themselves run offline.

**Training and offline evaluation do not require SGLang.** Use the [training environment](#training-and-capture) for capture, fitting, training, offline evaluation and [PyTorch reference generation](reference.md). You can also [prepare unique benchmark requests and check the sweep plan](sweep.md#benchmark-the-quick-start-draft) without a running server.

For live serving and timing, install [SGLang](#serving) in a separate environment. Training and serving require different Transformers versions. Start each setup in a fresh shell.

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

### Check the required wheel first

SGLang 0.5.21 requires **exactly `cuda-tile==1.6.0rc5`**. Stable `1.6.0` does not satisfy that requirement. Check for a compatible binary before installing the rest of the stack. The source archive fetches a wheel and cannot build the package offline.

```bash
python3.12 -m venv .venv-serve
source .venv-serve/bin/activate
python -m pip install --dry-run --only-binary=:all: --no-deps 'cuda-tile==1.6.0rc5'
```

**If the wheel check fails, stop the serving setup.** Check whether a trusted package source provides the exact wheel for your platform. Do not replace the pin or modify a shared environment. You can still use `.venv-train` for [offline evaluation and greedy verification](../README.md#4-evaluate-the-saved-draft) and [preview the sweep](sweep.md#benchmark-the-quick-start-draft) with `--plan-only`. Neither path measures serving speed.

### Install and verify the serving stack

Continue in `.venv-serve` only after the wheel check succeeds. The worker uses SGLang 0.5.21, `sglang-kernel==0.4.7` and `transformers==5.12.1`. The persistent head compiles a CUDA extension on a full A100 (SM80, 108 SMs) by default. It needs `nvcc`, a compatible C++ compiler, Ninja and a writable build cache. Do not use a partitioned GPU. LinearSpec 4B also has an [experimental H100 96 GB path](hopper.md).

```bash
python -m pip install --only-binary=cuda-tile -e '.[serve]'
python -m pip check
python -m linear_spec.doctor serve
python scripts/checks/serving.py
```

Run each command only if the previous one succeeds. The [installation checks](gpu_checks.md) need the checkout's tests but no model weights. A successful import or server `--dry-run` does not replace `pip check`.

The experimental `--head-backend torch` **still uses SGLang**. For this head, replace the last two commands with `python -m linear_spec.doctor serve-torch` and `python scripts/checks/serving.py --head-backend torch`. It requires native BF16 but not the persistent head's SM count or extension toolchain. For text generation without SGLang, use the [standalone reference decoder](reference.md) instead.

### What the GPU tests established

In an isolated environment with SGLang 0.5.21 and stable `cuda-tile==1.6.0`, LinearSpec 4B passed text, image, CUDA graph replay and batched drafting checks on full SM80 and the tested 132-SM H100. **That environment failed `pip check` and `linear_spec.doctor serve`** because the installed version did not match the required release candidate. These results cover those runs only. Do not use the mixed environment as an installation recipe or bypass dependency checks.

The worker relies on SGLang internals for draft preparation, verification, recurrent-state updates and multimodal positions. Moving to a newer version requires a separate port and end-to-end checks. See [inference and evaluation](inference.md) for launch commands.

## Preflight and troubleshooting

`python -m linear_spec.doctor` prints a JSON report. It checks the environment, not the target model. It selects the persistent `serve` preflight with a full SM80 device (108 SMs) or an explicitly opted-in [H100 96 GB](hopper.md), native BF16 and SGLang installed. Otherwise it checks `reference` and suggests `--device cuda` for native BF16 CUDA or `--device cpu` without it. To check one workflow explicitly, pass `core`, `train`, `vision`, `reference`, `serve` or `serve-torch`.

On H100, the persistent preflight applies to LinearSpec 4B only. For 2B or 9B use `python -m linear_spec.doctor serve-torch` and omit `--batched`; see the [launcher matrix](inference.md#linearspec-serving-hardware).

- `workflow` and `device` describe the recommended path, **not** a successful check. Read `issues` and `hints`: the command exits nonzero if it finds problems. It reports selected package versions, tools and hardware; it does not install packages, load a checkpoint, compile a kernel or launch a server. Run `python -m pip check` as well to check transitive requirements.
- If extension compilation fails, check `nvcc --version`, `ninja --version` and `c++ --version`. Point `CUDA_HOME` to the matching toolkit. Set `PYTORCH_NVCC="$CUDA_HOME/bin/nvcc"` in the launch environment if an incompatible compiler cache wraps `nvcc`.
- Without the fused kernel's hardware, use [reference text generation](reference.md) in the training environment. This is a correctness path, not a throughput alternative.

## CPU tests and CI

Use `bash scripts/check_cpu.sh core` after installing `.[test]`, or `bash scripts/check_cpu.sh train` after installing the training dependencies and Speculators. The training check verifies the draft import before collecting tests. CUDA-only tests require a separate GPU run.

The [CPU workflow](../.github/workflows/ci.yml) runs on pull requests, pushes to `main`, and manual dispatch when GitHub Actions is enabled. It uses Python 3.12 on Ubuntu 24.04 with read-only repository permissions. It checks imports from the installed package and runs `bash scripts/check_cpu.sh core`, including the pointer trace, acceptance and sweep tests. It does not download models, launch a server, train a draft or test GPU performance.
