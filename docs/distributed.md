# Single-node distributed training

Launch the [capture trainer](training.md) with `torchrun` to use PyTorch
DistributedDataParallel (DDP). Each process holds a complete draft, its frozen
verifier tensors and its own optimizer. Each update uses **one document per
rank** by default. Use [packed training](packing.md) for one fixed-width
sequence of whole documents per rank. Neither path streams captures from
a separate cluster or shards a sequence across multiple hosts.

## Two GPUs

Use the same [training backend](training.md#choose-a-training-backend) on all ranks. `--backend paper` selects the compiled LinearSpec forward before DDP wraps the module. Use `--backend reference` to keep the previous PyTorch loss. Each process compiles for its own input shapes, so allow time for first-step compilation. `--ce-rows` is a per-rank limit, not a global batch size.

Use the [training environment](setup.md#training-and-capture). Run from the
repository root with two visible BF16-capable GPUs, a local target, and
[training captures](data.md) accessible at the same paths to every process.
For a fresh LinearSpec run, [fit the entry projection](lift.md) once on those
training captures. Do not launch capture or fitting under `torchrun`.

```bash
export MODEL=/path/to/local/Qwen3.5-2B
export RUN=/path/to/local/run
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1

python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
  scripts/train/train.py --model "$MODEL" --captures "$RUN/captures" \
  --arm linearspec-2b --lift-init "$RUN/lift.pt" --output "$RUN/ddp" \
  --device cuda --epochs 1 --max-steps 2 --max-anchors 8 --ce-rows 64 \
  --log-every 1 --seed 0
```

`python -m torch.distributed.run` is the active interpreter's `torchrun`.
For two updates in one epoch, provide at least four eligible documents.
`--device cuda` selects NCCL and binds each process to `LOCAL_RANK` in the
visible device list. Set `CUDA_VISIBLE_DEVICES` before launch if needed; the
same list must be visible to every process. Choose `--nproc-per-node` no
larger than that list. This trainer supports one node, not model sharding.
Without `torchrun` or `--pack-length`, `python scripts/train/train.py ...`
uses one device and one document per update. It applies the same eligibility filter before the first shuffle
and computes the schedule using only eligible documents.

The [recipe table](training.md#choose-a-recipe-and-capture-the-right-layers)
lists capture IDs for each target and baseline. For DFlash or DSpark use the
corresponding captures and `--arm` and omit `--lift-init`. For continuation,
replace **both** `--arm` and `--lift-init` with `--init-draft "$RUN/ddp"` and
choose a new `--output`. Keep the verifier and layer layout fixed. The draft
restores its lift and mask ID, not optimizer state, epoch, RNG or schedule.

## Which documents and gradients contribute?

The following sampler and schedule describe the default, **unpacked** CLI.
For `--pack-length`, see [pack selection and update counts](packing.md).

1. Rank 0 sorts the capture filenames and reads their loss masks. A document
   needs a supervised position before the final `block_size` tokens. Empty,
   short and unsupervised masks are excluded before sharding. Rank 0 broadcasts
   the eligible list. If fewer than `world_size` documents remain, the job
   fails without writing a checkpoint.
2. All ranks shuffle that same list in place each epoch using a dedicated
   Python RNG initialized once with `--seed`. In each consecutive group of
   `world_size` files, rank `r` reads file `r`. **Drop the incomplete final
   group each epoch**; never repeat a file to pad the batch. The next shuffle
   includes the entire eligible list again. Keep the directory unchanged.
3. Model initialization uses the same seed on every rank. After DDP setup,
   rank `r` samples anchors with PyTorch seed `seed + r`. `--max-anchors` and
   `--ce-rows` are per rank. The update horizon for the learning-rate schedule
   is `epochs * floor(eligible_documents / world_size)`, capped by `--max-steps`.
   A step is a synchronized optimizer update, not an individual document.
4. Each rank computes its usual document loss. DDP **averages gradients with
   equal rank weight**, then each replica clips the averaged gradient and
   applies AdamW. With two ranks, a document with two sampled anchors and one
   with eight each contribute half of the objective, not 20% and 80%.
   The learning rate is not automatically scaled with world size.

## Logs, checkpoint and failures

Only rank 0 prints training JSON and saves the unwrapped draft. Step `loss` is
an arithmetic mean across documents. `anchors` and `supervised_slots` are sums;
`accuracy` is total correct predictions divided by total supervised slots.
`skipped_documents` counts ineligible files once at selection, `dropped_per_epoch`
is the eligible remainder before the step cap, and `documents_trained` counts
actual document visits across ranks. Library warnings may appear on every rank.

Use a fresh output path. Rank 0 stages `config.json` and `model.safetensors`
together and publishes the directory after saving succeeds. Use the result as
a normal [training checkpoint](training.md), including for single-process
[offline evaluation](inference.md). No `module.` key conversion is necessary.

An invalid capture, a sampled block with no supervised slots, or a non-finite
loss fails the group rather than letting one worker skip a backward pass.
Check the reported rank, stage and path. A crashed process, failed collective
or hardware error can still require `torchrun` to terminate its peers. For
out-of-memory errors, reduce anchors or CE rows; DDP does **not** divide the
model or optimizer memory across devices.

## CPU verification

For a small Gloo run, reuse the [quickstart](quickstart.md) outputs. Skip the
first command if you already created that directory. Use a new `ddp` output.

```bash
python examples/quickstart.py --work-dir ../linearspec-demo
RUN=../linearspec-demo
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=2 scripts/train/train.py \
  --model "$RUN/verifier" --captures "$RUN/captures" --device cpu \
  --arm linearspec-2b --mask-token-id 511 --lift-init "$RUN/lift.pt" \
  --output "$RUN/ddp" --max-steps 2 --max-anchors 8 --ce-rows 64 --log-every 1
```

Expect two updates, 16 sampled anchors per update and four document visits.
Run `OMP_NUM_THREADS=1 python -m pytest -q tests/integration/test_ddp.py`
to compare a reloaded two-rank draft with a serial average of the two
document gradients, check continuation and exercise a rank-local input error.
The integration test needs the training dependencies and local loopback sockets.
