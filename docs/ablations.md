<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Memory interventions and design ablations

**Table 4 changes reads on one trained draft. Table 5 trains different drafts.**
Closing the pointer of a full checkpoint is not training the no-pointer model.
These commands use local files in the [training environment](setup.md), not
serving conversions. They do not install a serving overlay or measure speed.

## Table 4: paired offline measurements

Use a LinearSpec checkpoint trained with both the successor read and the
pointer. Set `MODEL` to the local verifier, `DRAFT` to the saved training
draft, and `RUN` to a workspace outside the checkout. Use disjoint
[held-out captures](data.md) with one document per file, a contiguous response
mask and more than 16 response tokens. For the 4B model capture layer inputs
`27 28 29 30 31`. Prefer greedy target responses. The main table uses the
text-phase draft, including on multi-page documents.

```bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
python -m linear_spec.eval.ablate --checkpoint "$DRAFT" --verifier "$MODEL" \
  --data "$RUN/eval-captures" --intervention zero-recurrent --pointer both \
  --anchors 32 --out "$RUN/zero.jsonl"
```

Use `--device cpu` for the [tiny quickstart](quickstart.md): set `RUN` to the
quickstart work directory, `MODEL="$RUN/verifier"`, and `DRAFT="$RUN/draft"`.
Its short text exercises the state read, but cannot demonstrate a 4,096-token
window effect. Change `--intervention` and choose a new `--out` for each run.

| Intervention | What changes at each anchor `a` |
| --- | --- |
| `zero-recurrent` | Zero just the three inherited recurrent matrices, including the layer-30 initial state of the GDN head. Keep convolution histories, including the newest rows that feed the lift. The draft still advances its own states over the block. |
| `window-4096` | Restrict layer-31 attention **and** the successor read to `[max(0, a-4096), a)`. Choose the top eight matches within this range. Keep causal in-block attention, original rotary positions and full-history GDN states. Check `anchors_past_window` for a nontrivial test. This is not the appendix's retrained attention-only window. |
| `remove-image-kv` | Compact layer-31 context in token order, omitting image placeholders only. Retain each key's original M-RoPE coordinates. A successor offset counts retained rows, not physical slots. Use [image captures](multimodal.md) with `mrope_positions` and `image_grid_thw`; the verifier's image token and spatial merge size must agree with the prompt. Text-only and video captures are not substitutes. |
| `swap-recurrent-offset` | **Offline approximation**: exchange the three recurrent matrices in both directions between distinct documents, including the head's initial state. Keep each recipient's convolution histories, lift, KV, tokens, positions and labels. Match by response-token offset, not by scheduler round. |

The attention interventions leave the lift's own KV reads unchanged. `--pointer off`
(default) skips **both** the pointer's value correction and its token boost, not
the GDN head. `on` keeps the pointer's independent full-history lookup. `both`
runs each treatment against its own unmodified baseline at the same pointer
setting. To match the pointer settings of the Table 4 runs, use **on** for
both sides of the two-request state swap and **off** for the other rows.
Report the setting explicitly; do not compare a pointer-on swap with a
pointer-off baseline.

For the swap, prepare `pairs.json` as a JSON array of unique filename pairs,
for example `[["hs_0.safetensors", "hs_1.safetensors"]]`. Choose pairs from
the same length bucket, matching task and prompt length where possible. Only
listed captures are used. Both arms score the shared range of eligible response
offsets. The report therefore need not cover the entire directory or both tails.

```bash
python -m linear_spec.eval.ablate --checkpoint "$DRAFT" --verifier "$MODEL" \
  --data "$RUN/eval-captures" --intervention swap-recurrent-offset \
  --pairs "$RUN/pairs.json" --pointer both --out "$RUN/swap.jsonl"
```

**Reading the output.** `--anchors` bounds blocks per document per forward, not
the number scored. Reduce it for memory pressure. The JSONL contains the
sample, physical anchor, pointer mode, intervention, per-slot acceptance and
`tau`, plus donor and donor anchor or removed-row count where applicable.
`pointer.off` and/or `pointer.on` in the JSON summary contain `baseline` and
the named treatment. `anchors.all.tau` averages over all eligible anchors;
`greedy.all.al` pools the [offline greedy walk](inference.md) that advances by
one bonus token plus the leading accepted slots. `offline_al_change_pct` is
`100 * (treatment AL / baseline AL - 1)` on that walk. With `--pointer both`,
`pointer_on_vs_off_pct` compares on against off separately for the baseline
and treatment. This is a full-vocabulary, teacher-forced estimate on fixed
captures, **not** the paper's served AL. It
excludes prefill accounting and incomplete tail blocks, and does not model the
serving head's reduced table, target near-ties or live request scheduling.

## Table 4: live state swap

To measure **served** acceptance on 4B text, use a dedicated local worker for this experiment only. Unlike `swap-recurrent-offset`, the drafter reads the other request's recurrent matrices at each live two-request decode round. The pointer stays on in both arms. The recipient retains its own convolution history, lift, KV, committed token history and positions. The target verifies and updates its own state as usual. When only one request remains, the drafter uses its own state.

Prepare an even number of **distinct** text prompts as `input_ids` JSONL, in adjacent pairs, using comparable tasks and prompt lengths. Use only test inputs you control: this intervention intentionally mixes draft reads within each pair. Do not use a shared serving endpoint or unrelated users' prompts. The command starts and stops an isolated loopback worker. It uses the [serving environment](setup.md#serving), a 4B text draft, a local token rank, and the persistent head on a full A100. It does not use `--batched`.

```bash
python -m linear_spec.eval.live_swap --target "$MODEL" --draft "$DRAFT" \
  --token-rank "$TOKEN_RANK" --prompts "$RUN/pair-requests.jsonl" \
  --max-new 256 --context-length 40960 --out "$RUN/live-swap.json"
```

Each adjacent pair runs once under each arm, alternating which arm goes first. Request IDs and token sequences must match the temporary plan before the worker allows a swap. The report gives pooled completion tokens divided by verification rounds, the relative AL change, and matching completions (IDs and stop reasons). `round_counts` records `[solo, paired]` worker rounds by pair and arm; these can include speculative work beyond the last returned token. If any pair lacks overlap in either arm, `no_overlap` lists its zero-based index, the pooled change is null and the command exits nonzero. Use longer responses or better-matched prompts. The local comparison also withholds relative AL if any verified output sequence or stop reason differs, or an arm has no verification rounds. Absolute per-arm totals remain available. This is a stricter matching rule than pooling all historical trajectories. The trace adds overhead: this is **not a timing benchmark**. It does not reconstruct the historical prompt pairing, GPU assignment or bootstrap intervals.

## Table 5: independent training runs

Pass [ablations.json](../configs/e3/ablations.json) explicitly. It targets the
32-layer, width-2,560 Qwen3.5-4B model. The default recipes are unchanged.

| `--arm` | Trainable parameters | Architecture |
| --- | ---: | --- |
| `dflash-4b` | 634.43M | Six DFlash layers, no sequential head |
| `inherited-lift-4b` | 464.78M | Fitted entry projection, layers 28–31 and successor read, no sequential head |
| `inherited-gdn-4b` | 616.21M | Same, plus the rank-256 GDN head starting from target layer 30; no pointer module |
| `linearspec-4b` | 617.07M | Same, plus the jointly trained pointer |
| `random-readout-4b` | 617.07M | Full architecture, with the Table 5 selective random initialization described below |
| `dflash-gdn-4b` | 785.86M | DFlash plus the same GDN head and layer-30 state, without inherited layers, lift, successor read or pointer |
| `no-successor-4b` | 611.82M | Additional retraining control: full model minus the successor-read modules, still with pointer |

All inherited arms keep the layer-28 anchor feature loss (weight 0.1), frozen
layer-31 KV path and frozen verifier embedding, output norm and LM head. The
no-head arm predicts through that same frozen verifier projection, not a new
classifier. The CUDA `auto` backend selects the paper loss for compatible
full-pointer arms. The no-head, no-pointer and DFlash arms use the reference
D-PACE loss, not a dummy pointer or synthetic boost. Use `--backend reference`
for all arms if you want the same loss implementation throughout.

**Random-init. 28–31** is a selective reset, not a fresh initialization of every
tensor. Keep the GDN input norms, K/V projection rows and convolution channels,
decay and write gates, and the frozen attention KV path. Reset GDN query rows
and convolution channels, output gating and projections, output norms, attention
query and output paths, post-attention norms and MLPs. Linear weights use the
target initializer standard deviation, convolution weights use inverse square
root kernel width, and norms start at identity. Each layer has its own fixed
random stream. Reset tensors (including the entire mixed QKV and convolution
parameters) use full LR; other trainable copied weights use 0.1×. Restoring a
trained draft does not repeat the reset. This control keeps the target states.

### Run the comparison

Follow [training](training.md) to capture the same short and long documents in
the two layer layouts below. Fit one rank-256 lift on short **training** data
only. Use a new output directory per arm and phase. In this example,
`$RUN/{short,long}-captures` contain layers `27 28 29 30 31`, and
`$RUN/{short,long}-dflash` contain `2 6 10 14 18 22 26 30`. Both DFlash arms
use the latter; neither takes `--lift-init`.

If you followed the 4B training guide, use its `$RUN/captures` in place of
`$RUN/short-captures` and `$RUN/baseline-captures` in place of
`$RUN/short-dflash`. Capture the same long and held-out documents separately
for each layout. The evaluation command expects `$RUN/eval-captures` for
inherited drafts or `$RUN/eval-dflash` for the DFlash arms.

```bash
# Bash; repeat with each arm name from the table.
ARM=inherited-gdn-4b
layout=captures
lift=(--lift-init "$RUN/lift.pt")
if [[ $ARM == dflash-* ]]; then
  layout=dflash
  lift=()
fi
python scripts/train/train.py --model "$MODEL" --device cuda --backend auto \
  --arms configs/e3/ablations.json --arm "$ARM" "${lift[@]}" \
  --captures "$RUN/short-$layout" --output "$RUN/$ARM-short" \
  --epochs 6 --lr 6e-4 --seed 0 --max-anchors 64
python scripts/train/train.py --model "$MODEL" --device cuda --backend auto \
  --init-draft "$RUN/$ARM-short" --captures "$RUN/long-$layout" \
  --output "$RUN/$ARM-long" --epochs 2 --lr 2e-4 --seed 0 --max-anchors 64
python -m linear_spec.eval.evaluate --checkpoint "$RUN/$ARM-long" \
  --verifier "$MODEL" --data "$RUN/eval-$layout" --anchors 32
```

The example uses the 75K epoch counts and learning rates with a **local**
64-anchor budget. The paper used a fixed 9.2% slice of the base prompts,
removed capped responses, and used up to 2,400 anchors per packed sequence in
both phases (8,192 then 40,960 tokens). The 1.2M rows use the larger
[training recipe](paper_training_recipe.md), not the 75K schedule. Local
per-document training is not the original online packing protocol. The commands
supply neither data nor weights. Compare the first four 75K rows successively,
the random-init control against full LinearSpec, and the larger-data rows
against DFlash. Use the same held-out documents in the corresponding capture
layout. These are training and offline evaluation paths only; the commands do
not add serving support for ablation checkpoints or reproduce the speed columns.
