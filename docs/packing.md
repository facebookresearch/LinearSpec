<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Train on packed local captures

Add `--pack-length N` (alias `--total-seq-len N`) to `scripts/train/train.py` to train on **one fixed-width sequence per rank per update**. Each sequence contains one or more whole documents. Without this option, training still uses one unpadded document per rank. Packing does not change the capture, lift fitting, evaluation or checkpoint formats.

Use the [training environment](setup.md) and [capture the layers for your arm](training.md). Supply a single flat directory of training `.safetensors` files per phase. Keep held-out data separate. Each file must represent one independently captured document from the same verifier, with the same ordered layer IDs, vocabulary and hidden-state dtype (BF16 or FP32). Do not concatenate prompts before capture: the trainer cannot undo context already mixed by the verifier.

## Run the phases

These are the main [paper recipe](paper_training_recipe.md) budgets, **not** new defaults. Set `MODEL` to your local verifier, `LIFT` to the fitted projection and `SHORT`, `LONG` and `MIXED` to your own capture directories. Use new output paths. Start small: for example, try two captures that fit together with `--max-anchors 8 --max-steps 1` and a budget just above their combined length. The trainer allocates the requested width and anchor capacity even for a partially filled pack.

```bash
# Short text: fresh LinearSpec draft.
python scripts/train/train.py --device cuda --model "$MODEL" \
  --arm linearspec-4b --lift-init "$LIFT" --captures "$SHORT" \
  --pack-length 8192 --max-anchors 2400 --epochs 6 --lr 8.5e-4 --output short

# Long text, including any short replay you selected.
python scripts/train/train.py --device cuda --model "$MODEL" \
  --init-draft short --captures "$LONG" --pack-length 40960 \
  --max-anchors 3584 --epochs 1 --lr 2.8e-4 --output long

# Optional: image-conditioned responses and text in one directory.
python scripts/train/train.py --device cuda --model "$MODEL" \
  --init-draft long --captures "$MIXED" --pack-length 8192 \
  --max-anchors 2400 --epochs 3 --lr 2.8e-4 --output multimodal
```

`--init-draft` restores weights, not optimizer or sampler state. Each invocation has its own warmup and cosine schedule. Packing does not choose a phase, arm, loss backend or precision. `--backend auto` still selects the paper loss only for compatible CUDA LinearSpec configurations with aligned CE chunks. Use explicit `--backend paper` for the fused DSpark recipe. The [reference path](training.md) supports small CPU checks; full-size packs can be prohibitively expensive there.

## What is sampled

- `--pack-length` counts physical input rows **after** image expansion, including prompts. It must exceed the block size and be at most 40,960. `--seq-length` on the capture command limits an individual document; it does not pack anything. Over-budget captures are errors, not split, skipped or truncated. Individual documents and rotary coordinates must also fit the configured context.
- `--max-anchors` (default 64) is a **single budget across the pack**. For block size `B`, an anchor `a` must be supervised, have `a + B` inside its own document and have at least one supervised proposal at `a + 1` through `a + B - 1`. Documents with no such start are excluded before shuffling. Starts are sampled without replacement, not rounded up per document. A document included in a pack may receive no sampled anchor. Unused anchor rows are masked out of both losses.
- The start mask is separate from the token loss mask. A tail token that cannot start a block can still supervise one. Slot zero is the known anchor and does not contribute to CE. Slot `j > 0` for a supervised token uses the verifier prediction saved at physical row `a + j - 1`; the collator never shifts labels. Right padding has document ID `-1`, zero input, target, hidden and position rows and no supervision.
- Consecutive document IDs restart target recurrent state and convolution history, bound attention and lagged reads, and isolate pointer matches. Text positions restart at zero. For [image captures](multimodal.md), LinearSpec keeps all three local M-RoPE axes, expanding text coordinates to three identical axes for the whole mixed phase. DFlash and DSpark use document-local physical positions even for image prompts, as in standalone training. The trainer rejects missing image coordinates, unsupported modalities, extra tensor fields (including prepacked boundaries) and non-default rotary scaling. Mixing does **not** sample a target image/text ratio.

## Updates, distributed runs and accounting

For [single-node DDP](distributed.md), replace `python` with `torchrun --standalone --nproc-per-node=N`. All ranks must see the same files and use the same arguments. Rank zero validates and broadcasts a sorted eligible manifest. Each rank uses the installed Speculators `MultipackDistributedBatchSamplerV2` with the same nonnegative seed and zero-based epoch, **not** a second shuffle or shard of already packed batches. Every update assigns a nonempty pack to each rank. The sampler can drop a final group with fewer documents than ranks; it does not duplicate documents to fill it. DDP averages per-rank objectives, not per-document or global token-weighted losses.

Pack counts can vary by epoch. The trainer counts the actual updates in each shuffle, sums them and caps the schedule at `--max-steps` if supplied. The first `floor(0.04 * steps)` updates warm up from zero LR when nonzero; the rest follow a half cosine. This uses the packed recipe's optimizer-before-scheduler order, but an exact local horizon rather than extrapolating the first epoch. The one-document schedule is unchanged.

In the final JSON, `skipped_documents` counts ineligible files once. `packs_trained`, `documents_trained` and `tokens_trained` count actual occurrences across ranks and epochs, not unique files or supervised slots. `tokens_trained + padding_tokens` equals `steps * world_size * pack_length`. Each `dropped_documents_by_epoch` entry counts eligible files left out by the sampler, or is `null` for an epoch interrupted by the step cap.

## Reproduction limits

This path uses saved captures, not online generation or a streaming shard cache. It does not reproduce source splits, response regeneration, replay selection, multi-host topology, exact shuffle order across dependency versions or a phase-specific switch to BF16 master weights. It is stricter than a pack-wide start mask: exclusion of the last block is applied **per document**, including for the first document and for the last one before padding. This can reduce the number of available anchors compared with pack-wide sampling. Expect different step counts and training trajectories on local data.
