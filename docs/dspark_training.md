<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Train the paper's DSpark baseline

Use `--backend paper` to opt in to **DSpark V3** on a CUDA device with native
BF16 support. This is the DSpark reproduction in the LinearSpec paper, not a
recipe for training a separate published DSpark model. It uses full-vocabulary
cross-entropy (CE) with D-PACE weighting, **not** a CE/total-variation mixture.
All three DSpark sizes use V3, including 4B. The 4B **LinearSpec** model uses V2.

## Run one update

Install the [training dependencies](setup.md#training-and-capture) and use a
local verifier and [matching labeled captures](training.md#choose-a-recipe-and-capture-the-right-layers).
From the repository root, with `MODEL` and `RUN` set to local paths:

```bash
python scripts/train/train.py --model "$MODEL" --arm dspark-4b \
  --captures "$RUN/baseline-captures" --output "$RUN/dspark-check" \
  --device cuda --backend paper --max-steps 1 --max-anchors 64
```

Use a new output directory. The startup record should read `backend: paper`,
`paper_version: dspark-v3` and `ce_rows: 2048`. The first step includes
compilation. To reduce peak memory, set `--ce-rows` to a smaller positive
multiple of 16. Chunk boundaries can affect floating-point rounding.
If fewer than eight 16-slot blocks are sampled, the compiled FlexAttention
path pads the query tile to 128 rows with unsupervised blocks. This does
not increase the sampled anchor budget or the number of labeled positions.
`auto` still selects `reference` for DSpark. The explicit paper path does not
retry with a different loss if compilation or a kernel fails.

| Arm | Captured target layer inputs (zero-based) |
| --- | --- |
| `dspark-2b` | `2 5 8 11 13 16 19 22` |
| `dspark-4b`, `dspark-9b` | `2 6 10 14 18 22 26 30` |

The draft has six attention layers (five with a 4,096-token sliding window,
then one full), 32 query heads, eight KV heads and head dimension 128.
It does not use a fitted lift. For continuation, replace `--arm` with
`--init-draft PATH` and select `--backend paper` again. The backend is not
part of the saved weights.

## What the loss computes

For anchor `a`, slot zero is the known token. At proposal slot `j = 1..15`,
use the **observed** previous token `input_ids[a+j-1]` to index the trainable
rank-256 embedding `W1`. Do not look up a sampled draft token or the verifier
argmax. The label is `target_ids[a+j-1]`, the verifier's next-token argmax at
that position. The draft logits are the frozen vocabulary projection of the
normalized slot hidden state **plus** `W2(W1[previous_token])`. Both Markov
matrices are trained. There is no pointer boost, feature penalty, confidence
head, KL term or fixed exponential decay.

The [DSpark entry point](../src/linear_spec/speculators_ext/dspark_loss.py)
calls the [V3 fused head](../src/linear_spec/speculators_ext/fused_head_loss.py)
with the Markov factor and its bias-free projection. Each chunk holds whole
blocks. The two BF16 projections are added with BF16 rounding. The kernel
computes FP32 row statistics and the D-PACE weights from the masked CE within
each block (`alpha = 0.5`). The denominator is the number of supervised slots
plus the reduction epsilon, **not** the sum of the weights. Slot zero, padded
anchors and masked response slots do not contribute. IDs must still be in
range at masked positions. V3 computes the gradients while the chunk is
resident and scales them by the incoming scalar during backward.

## Python API

For an initialized `LinearSpecDraftModel` with a matching DSpark configuration
and loaded verifier weights, select the backend **before** enabling checkpointing
or wrapping the model for distributed training:

```python
import torch

model = model.to("cuda").train()
version = model.enable_dspark_training()  # "dspark-v3"
model.gradient_checkpointing_enable()
with torch.autocast("cuda", dtype=torch.bfloat16):
    _, loss, metrics = model(**batch, max_anchors=64, ce_rows=2048)
loss.backward()
```

`batch` contains the [capture reader's](../src/linear_spec/speculators_ext/train.py)
tensors on the same device. Instead of cached `target_ids`, the model can
project `verifier_last_hidden_states` in chunks of 4,096 rows. It projects each
position once when the number of slot requests exceeds the sequence length.
Metrics include per-slot accuracy counts and accepted-prefix length counts,
with one known anchor per valid block.

This switch selects the compiled forward and loss, not the [paper's data and
optimizer schedule](paper_training_recipe.md). In particular, the original 2B
short phase split a sampled set of anchors across paired workers and scaled
each local loss by `2N / (N + N_partner)` using supervised slot counts. The
local trainer does not split one anchor set across workers; do not apply this
factor to independent documents. The one-step example is a smoke test, not a
reproduction of training throughput or final model quality.
