# Paper training recipe

[Run the local walkthrough](training_walkthrough.md) · [Choose a recipe](training.md#choose-a-recipe-and-capture-the-right-layers) · [What the evaluation covers](reproduction.md)

This is a record of the **main experiments** in the [paper](https://arxiv.org/abs/2612.02985), not a list of CLI defaults. The release implements the draft model and local training on your own data. It does not distribute datasets, target weights, fitted projections or trained drafts. The small ablation runs used a different schedule.

## Schedule and checkpoint choice

| Phase | Packed tokens per trainer | Max anchors per packed sequence | Epochs | Peak LR | Start from | Evaluate on |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Short text | 8,192 | 2,400 | 6 | `8.5e-4` | Copied target layers and a fitted projection | Training checks |
| Long text | 40,960 | 3,584 | 1 | `2.8e-4` | Final short draft | Short **and** long text |
| Images + text | 8,192 | 2,400 | 3 | `2.8e-4` | Final long draft | Images and long multimodal inputs |

Use the **last** checkpoint of the previous phase, not the one with the lowest validation loss. Each phase starts a fresh optimizer and schedule. In the local trainer, `--init-draft` restores the draft weights, mask ID and fitted lift. It is not a mid-epoch resume. Do not refit the projection between phases.

Three lengths have different meanings: **32,768** is a generation budget for long prompts, **40,000** is the maximum combined prompt and response length in the paper's text data, and **40,960** is the packed training length. The local CLI captures one document at a time. Raising `--seq-length` permits longer documents; it does not pack them.

## How the paper built the training data

### Text

1. **Sources and splits.** The prompt mix comprised 1,220,707 prompts and conversations: an 817,074-prompt base followed by additions in code, math and chat. The paper lists the individual sources. Ordinary prompts had at most 4,096 tokens; long-context prompts were roughly 8K–38K. Each target generated its own responses. The paper held out the last 2% of each length set for validation. For new experiments, separate source documents and evaluation inputs **before** generation and replay; do not infer a split from capture filenames.
2. **Selection and overlap.** The paper checked normalized user turns for duplicates and used word 13-gram overlap against evaluation prompts, with narrower checks for some reused and code subsets. Multi-turn samples used earlier regenerated turns as context. The [prompt selector](../src/linear_spec/data/prompts.py) instead keeps the first user turn, deduplicates exact whitespace-normalized prompts and supports `--exclude` by prompt ID. It does not perform the research overlap checks or multi-turn rollout.
3. **Response generation.** The paper used the target's chat template without a system prompt. The non-thinking pass used temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5 and up to 8,192 new tokens. Capped base responses were retried at 16,384; still-truncated text was dropped. A hash-selected 25% of **base prompts** received a thinking attempt (temperature 1.0, top-p 0.95, same top-k and penalty, up to 16,384 new tokens). A complete thinking response replaced the non-thinking one; otherwise the non-thinking response was retained. Long-context prompts could generate up to 32,768 new tokens.
4. **Local approximation.** [Regeneration](../src/linear_spec/data/regenerate.py) runs one mode per prompt. `--thinking-fraction 0.25` selects about a quarter of the **input file**, not a quarter of the original base mix. It does not generate two responses, retry or fall back. The short wrapper uses non-thinking generation. If you reproduce the replacement policy yourself, join responses by prompt ID before filtering. The sampled response defines the context. The training label is the target's **greedy next token** at each prefix, not the sampled token.
5. **Length split and replay.** At 4B the short set contained 1,160,869 samples of at most 8,192 tokens. The long set contained 64,377 longer examples and 116,441 replayed short examples. `--replay-fraction 0.1` approximates this by sampling 10% of the **short pool**, not by making 10% of the long set short. Counts vary by target. A nonempty long file may contain only replay: check the filter's `long` and `replay` counts separately.

### Images and text

The final phase used 77,745 single-image prompts, with explanations encouraged for short answers. The paper limited each image to 1,024 visual tokens and used non-thinking target responses of up to 4,096 new tokens. In this phase capped responses were retained, unlike the text filter. A fixed draw of 64,384 short text samples at 4B gave roughly **40% image-conditioned and 60% text-only tokens**, not a 40:60 ratio of files. Images, not videos or multi-page documents, were used for training.

The [image capture CLI](multimodal.md#experimental-capture-an-image-conditioned-response) consumes **supplied** responses. It does not regenerate them, resize to the paper's exact budget or reproduce the pixel-hash, perceptual-hash and question-overlap filters. Use independent source splits, remove duplicate images and supply data that fits the budget. The [local mixing example](training_walkthrough.md#8-continue-on-images-and-text) measures sequence lengths after image expansion; it is an approximation, not a reconstruction of the original sampling order.

## Optimization and what changes locally

- **Objective.** A block has one known anchor and 15 proposal slots. LinearSpec uses D-PACE-weighted cross-entropy with alpha 0.5, plus 0.1 times the cosine distance between the predicted and target inputs at the anchor of the first copied layer. The target, token embedding, final norm and output projection stay frozen. Trainable inherited weights use 0.1 times the base LR; the final attention layer's context KV path stays frozen.
- **Optimizer.** AdamW with betas (0.9, 0.999), epsilon `1e-8`, zero weight decay, gradient clipping at norm 1.0 and a cosine schedule with 4% warmup. The paper used BF16 autocast with FP32 master weights for the short and image phases and BF16 master weights in the long phase. The standalone trainer uses CUDA BF16 autocast and does not switch master-weight precision by phase.
- **Backend.** For LinearSpec, `--backend paper` selects the compiled training forward and original [V2 chunked CE](../src/linear_spec/speculators_ext/paper_ce_v2.py) at 4B or [V3 Triton loss](../src/linear_spec/speculators_ext/fused_head_loss.py) at 2B and 9B. Keep checkpointing on. The flag does not configure data selection, optimizer history or distributed execution. DFlash and DSpark use the reference loss by default. Explicit `--backend paper` selects [DSpark V3](dspark_training.md) for all three DSpark sizes. See [all nine recipes](training.md#choose-a-recipe-and-capture-the-right-layers).
- **Batching.** The paper used one packed sequence per trainer GPU per update, no gradient accumulation, per-document state resets and online text capture. The release trains on saved captures. Use [packing](packing.md) with `--pack-length` for a fixed token budget per rank and `--max-anchors` per pack. Without it, each rank sees one document per update. [Single-node DDP](distributed.md) averages ranks and drops an incomplete final group. The walkthrough's `--max-anchors` is per **document**. Copying the paper's packed limits will not reproduce the step counts and can exhaust GPU memory.

For a comparison, record the target revision, data selection and split, tokenizer, seed, phase, number of eligible documents, optimizer steps, GPU count, effective backend and CE chunk size. Measure both token agreement and speed on the same held-out requests. See [reporting guidance](reproduction.md#how-to-report-a-local-comparison).
