# Training on local captures

To try the full training loop without a checkpoint or data, start with the
[one-command CPU quickstart](quickstart.md). For real data, activate the
[training environment](setup.md#training-and-capture) and run the commands
below from the repository root. Supply a local dense Qwen3.5 target with its
tokenizer, `config.json` and safetensors. No checkpoint, dataset or fitted
projection ships with this code.

For one continuous set of commands from raw prompts through all three phases, use the [end-to-end walkthrough](training_walkthrough.md). The [paper recipe](paper_training_recipe.md) explains how the research setup differs from local training.

Already have tokenized training and held-out JSONL files? The
[single-GPU example](single_gpu.md) runs capture, fitting, short training and
offline evaluation in one command with per-stage timing and memory reports.

## Choose a training backend

Pass `--backend` to `scripts/train/train.py` or [the single-GPU example](single_gpu.md). It affects draft training only. It does not choose the [SGLang pointer head](inference.md), change the target or select a different inference algorithm.

| Setting | Training path | CE rows per chunk when omitted |
| --- | --- | ---: |
| `paper` | Compiled LinearSpec or [DSpark](dspark_training.md) training forward and the corresponding original cross-entropy (CE) implementation. Requires native BF16 CUDA and a matching recipe. | 2,048 |
| `reference` | [Checkpointed PyTorch CE](../src/linear_spec/speculators_ext/label_loss.py) with no outer training-forward compilation. Use on CPU or CUDA. | 256 in the trainer; 64 in `train_local.py` |
| `auto` (default) | Selects `paper` for compatible CUDA LinearSpec configurations and whole-block CE chunks, and `reference` otherwise. | Follows the selected backend |

Use `--backend paper` to require the research path. It rejects CPU, incompatible layouts, and `--ce-rows` values that are not positive multiples of 16. DFlash, DSpark and the tiny CPU example use `reference` under `auto`. Neither `paper` nor `auto` retries a failed kernel in another backend. With CUDA, check the startup record on rank 0 for `backend`, `paper_version` and `ce_rows`. The single-GPU example also records them in `report.json` under `stages.train`.

Backend selection checks the model layout, not every hyperparameter. Use the provided recipes for the paper's layer choices, rank, FLA state scan, lag heads and loss weights. Changing a custom recipe does not become a reproduction simply because the backend is `paper`.

The original LinearSpec runs did not use a single loss kernel:

- **4B (V2):** [chunked CE](../src/linear_spec/speculators_ext/paper_ce_v2.py) compiles the per-row statistics and recomputes projection chunks during the custom backward pass. The pointer path computes the boost gradient in FP32.
- **2B and 9B (V3):** [fused head loss](../src/linear_spec/speculators_ext/fused_head_loss.py) uses Triton to combine the target projection, low-rank correction and pointer boost. It computes gradients while each chunk is resident and scales them in backward.

Both use D-PACE weighting across the slots of a 16-token block, a frozen target output projection and an auxiliary anchor feature loss. The trainer uses BF16 autocast. Leave gradient checkpointing on for the closest match to the training setup. Initial compilation can take longer than a short run. Reduce `--ce-rows` in multiples of 16 if memory is tight. Smaller chunks can change numerical rounding. The backend is a run setting, not a saved weight format: choose it again when continuing with `--init-draft`.

## Choose a recipe and capture the right layers

Pass either the short name or the original key to `--arm`. Both select the
same recipe in [`configs/e3/arms.json`](../configs/e3/arms.json). If you
supply your own `--arms` file, its explicit keys take precedence. An alias
is available only if the file contains its original key or the alias itself.

| `--arm` | Original key | Capture IDs (`--ids`) |
| --- | --- | --- |
| `linearspec-2b` | `tc20_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256q2_nh` | `19 20 21 22 23` |
| `linearspec-4b` | `tc28_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256v3_nh` | `27 28 29 30 31` |
| `linearspec-9b` | `tc28_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256q9_nh` | `27 28 29 30 31` |
| `dflash-2b` | `dflash_zlab_q2` | `2 5 8 11 13 16 19 22` |
| `dflash-4b` | `dflash_zlab` | `2 6 10 14 18 22 26 30` |
| `dflash-9b` | `dflash_zlab` | `2 6 10 14 18 22 26 30` |
| `dspark-2b` | `dspark_zlab_q2` | `2 5 8 11 13 16 19 22` |
| `dspark-4b` | `dspark_zlab` | `2 6 10 14 18 22 26 30` |
| `dspark-9b` | `dspark_zlab_q9` | `2 6 10 14 18 22 26 30` |

Match the suffix to the **target** size. Both 4B and 9B have 32 layers,
so size-specific recipes also check `hidden_size` (2,560 or 4,096,
respectively). The shared `dflash_zlab` key works with either target.
Layer IDs are zero-based **inputs**
of decoder layers, before the input norm. Use the same target for capture,
fitting, training and evaluation. Split documents before capture and use only
the training split for fitting and training.

The 4B and 9B DFlash runs use the same recipe; the verifier supplies the
hidden and feed-forward widths. The baselines use six DFlash layers with
32 query heads, eight KV heads and head dimension 128. DSpark here is the
paper's reproduction: the same network with a vanilla rank-256 Markov bias
from Speculators. All arms use the full vocabulary and 16 positions per block:
one known anchor followed by 15 supervised slots.

## Example: 4B LinearSpec

Use the `MODEL` and `RUN` paths from [data preparation](data.md). `INPUT`
points to filtered **training** rows with `input_ids` and `loss_mask`, not
raw prompts. Replace the example paths with your local paths outside the
checkout. Each command needs a new output path; skip capture if you already
created `$RUN/captures` for this recipe, and skip fitting if you already
created `$RUN/lift.pt` for this target and split.

```bash
export MODEL=/path/to/local/Qwen3.5-4B
export RUN=/path/to/local/run
export INPUT="$RUN/train-short.jsonl"
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1

python -m linear_spec.data.capture --model "$MODEL" --input "$INPUT" \
  --output "$RUN/captures" --ids 27 28 29 30 31 --device cuda

python scripts/fit_lift.py --model "$MODEL" --captures "$RUN/captures" \
  --output "$RUN/lift.pt" --device cuda

python scripts/train/train.py --model "$MODEL" --captures "$RUN/captures" \
  --arm linearspec-4b --lift-init "$RUN/lift.pt" --device cuda --backend paper \
  --epochs 6 --lr 8.5e-4 --max-anchors 64 --ce-rows 256 --output "$RUN/short"
```

For a smoke run, add `--max-steps 1` to the trainer and use a separate output
directory. The [rank-256 fit](lift.md) still needs at least 257 usable training
anchors. An explicit `--mask-token-id` overrides tokenizer resolution (useful
for local synthetic fixtures without a tokenizer).

If you used `scripts/data/prepare.sh`, `captures/` is ready and the wrapper's filtered file is named `regen.jsonl`. Set `RUN` to the wrapper directory and `INPUT="$RUN/regen.jsonl"` for any additional baseline captures. Do not run the short capture command twice.

For DFlash or DSpark, **skip fitting** and omit `--lift-init`. The baselines
can share captures with each other, but not with LinearSpec. For example:

```bash
python -m linear_spec.data.capture --model "$MODEL" --input "$INPUT" \
  --output "$RUN/baseline-captures" --ids 2 6 10 14 18 22 26 30 --device cuda

python scripts/train/train.py --model "$MODEL" --captures "$RUN/baseline-captures" \
  --arm dflash-4b --device cuda --epochs 6 --output "$RUN/dflash"
```

Use `--arm dspark-4b --output "$RUN/dspark"` for DSpark. For any recipe,
[offline evaluation](inference.md) needs a separate set of held-out captures
with the corresponding layer IDs.

For [Table 5 design controls](ablations.md#table-5-independent-training-runs), use the separate `--arms configs/e3/ablations.json` file. These recipes change the architecture or initialization and must be trained separately. For test-time memory interventions use a full trained draft instead.

## Mask selection

Fresh training uses `--mask-token-id` if supplied. Otherwise it loads only the
local text tokenizer and uses its mask ID. If no mask is defined and the
embedding table has spare rows, it registers `<|MASK|>` in memory without
changing the tokenizer files or resizing the embeddings. If the table is full,
it warns and uses the first available in-range pad, EOS or unknown token ID.
If none is available, supply an explicit ID. Continuing a draft uses its saved
mask ID. Actual image capture still needs the [vision processor](multimodal.md).

## Continue training

For the 4B LinearSpec example, use `train-long.jsonl` from the [two-phase filter](data.md#filter-complete-responses). If you already ran the short-only filter, use `--output "$RUN/short-check.jsonl"` for the new short output. Filter the original `train-raw.jsonl` (`raw.jsonl` for the wrapper), not the short split.

Check that the long split contains long documents, not just replay. Capture the **same** layers with a higher sequence limit. Pass the saved draft instead of `--arm` and `--lift-init`. This starts a fresh optimizer and LR schedule, not a mid-step resume:

```bash
python -m linear_spec.data.capture --model "$MODEL" \
  --input "$RUN/train-long.jsonl" --output "$RUN/long-captures" \
  --ids 27 28 29 30 31 --seq-length 40960 --device cuda
python scripts/train/train.py --model "$MODEL" --captures "$RUN/long-captures" \
  --init-draft "$RUN/short" --device cuda --epochs 1 --lr 2.8e-4 \
  --output "$RUN/long"
```

For the image phase after the 4B example, keep `MODEL` and `RUN` unchanged and set these Bash variables before jumping to [step 8 of the walkthrough](training_walkthrough.md#8-continue-on-images-and-text):

```bash
export DATA=/path/to/your/data
DRAFT="$RUN/long"
IDS=(27 28 29 30 31)
```

Mix image and short text training captures and continue for three epochs at `2.8e-4`. Evaluate the final `long/` draft on text and `mm/` on images.

## Input and output contracts

Each `*.safetensors` file contains one document and `capture_ids` metadata
encoded as a JSON list in the exact order above. With `T` tokens, `L` layers
and hidden width `H`:

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `token_ids` | `[T]` | Integer input tokens |
| `loss_mask` | `[T]` | Binary token mask: 0 for prompt, 1 for completion |
| `aux_hidden_states` | `[T,L,H]` | Captured residual streams, normally bfloat16 |
| `target_ids` | `[T]` | Verifier argmax **after** each position, not the next observed token |

For [image-conditioned training](multimodal.md), keep the full `mrope_positions`
`[3,T]` from the vision-language target. Pass the resulting directory as
`--captures`, with `--init-draft` pointing to your corresponding text draft.
The LinearSpec attention layer uses these coordinates, while labels and pointer
lookups use physical token indices. Keep all images in the prompt and supervise
only the response. Use different documents for training and evaluation.

A supervised anchor at `a` must precede the final 16 tokens. Both single-device
and distributed training exclude documents without such a position **before**
shuffling or calculating the learning-rate schedule. `skipped_documents` counts
these files once, not once per epoch. Slot `j > 0` uses `loss_mask[a+j]` and the label
`target_ids[a+j-1]`. During teacher forcing, the Markov head reads the previous
token and the pointer may only read a successor already present in the prefix.

The output directory contains `config.json` and `model.safetensors`. The
trained lift and its normalization buffers are saved. The frozen token
embedding, verifier head, final norm and prefix-state recomputation weights
are reconstructed from the local target. Reload with
`LinearSpecDraftModel.from_pretrained(draft_dir, verifier=model_dir)` from
`linear_spec.speculators_ext.model`. The saved draft is not a standalone
language model.

When the target omits `lm_head.weight`, training and serving reuse the token
embedding only if the target declares tied weights. For Qwen3.5 VLMs an
explicit top-level `tie_word_embeddings` takes precedence over the nested
`text_config` flag. A separately stored head is loaded when present.

## Scope and resource controls

LinearSpec uses a rank-256 projection of the anchor embedding, two attention
layers' previous K/V rows and three previous pre-convolution rows. The three
GDN layers continue the target's recurrent states and convolution histories;
the last attention layer reads the frozen target KV path and adds four lag
heads with eight matches each. The head combines a rank-256 GDN Markov bias
with a gated bigram pointer. The loss is D-PACE-weighted argmax cross-entropy
(`alpha=0.5`) plus 0.1 times the anchor's cosine distance to the first copied
layer's input. Copied trainable parameters use 0.1 times the base learning
rate. Training uses AdamW without weight decay, a cosine schedule with 4%
warmup and no input noise.

By default the local trainer uses one device and one document per update.
For [single-node DDP](distributed.md), launch the same CLI under `torchrun`:
each rank processes one document by default, or one [whole-document pack](packing.md)
with `--pack-length`. Gradients are averaged across ranks. Both modes shuffle
with `--seed` (default 0). The trainer does not generate captures online or
select a best epoch. The example learning rates are starting points, not a claim
of identical optimization at this batch size. The default is one epoch on
CPU. For real targets use a sufficiently large CUDA device with bfloat16,
FLA and Triton. Reduce `--max-anchors` to bound state and activation memory,
and `--ce-rows` to limit vocabulary projections. Block checkpointing is on
by default. Both loss backends bound logit memory by processing row chunks.
`--max-steps` caps the schedule as well as the update count.
For short inputs the inherited attention layer uses masked PyTorch SDPA when the context or the draft queries occupy less than one 128-token tile. This avoids a FlexAttention compilation failure on small CUDA batches. To check outputs and input gradients for those shapes on a GPU, run `python -m pytest -q tests/model/test_short_cuda.py` in the training environment.

CPU is intended for small correctness checks:

```bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH=src python -m pytest tests/model
```
