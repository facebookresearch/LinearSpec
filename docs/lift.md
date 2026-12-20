# Fit the entry projection

LinearSpec needs an estimate of the input to the target's fourth-to-last decoder layer for all 16 slots. This is **not** a randomly initialized adapter in the paper. Fit it once for each target before the first training phase. DFlash and DSpark do not use it.

Use [training captures](data.md) of the short-text **training split**, not a validation or benchmark split. Each capture is one document with `token_ids`, `loss_mask`, `aux_hidden_states` and a JSON list in the `capture_ids` metadata. In `aux_hidden_states[t, i]`, index `i` selects the input to decoder layer `capture_ids[i]`. The input and output paths below are local, outside the source tree.

| Target | Required layer inputs | Regression target | Feature width |
|---|---|---|---:|
| Qwen3.5-2B | 19, 20, 21, 22, 23 | layer 20 | 22,528 |
| Qwen3.5-4B | 27, 28, 29, 30, 31 | layer 28 | 31,232 |
| Qwen3.5-9B | 27, 28, 29, 30, 31 | layer 28 | 32,768 |

```bash
python scripts/fit_lift.py --model "$MODEL" --captures "$WORK/captures" \
    --output "$WORK/lift.pt" --device cuda
```

Pass the resulting file as `--lift-init "$WORK/lift.pt"` for fresh [training](training.md). Use the **same** target revision, capture layer order and block size throughout. The script refuses to overwrite an existing file. Only use initialization files you created or trust. Never include computed parameters in a code-only distribution.

## What is fitted

For an anchor at `a`, the features are the embedding of token `a`, normalized pre-rotary keys and values from the two attention layers at `a-1`, and the latest three pre-convolution projections at `a-1`, in layer order. No feature reads future tokens. The regression targets are the 16 input rows starting at `a`. Anchors must have a nonzero loss mask, a previous token, and a complete block in the same document.

The defaults sample up to 1,200 documents and 192 anchors per document without replacement, using seed 1. The fit uses all sampled positions. Features are standardized; the ridge penalty is 0.01 for the first slot and 1.0 for the rest, scaled by the mean diagonal of the standardized Gram matrix. We factor the **fitted predictions** to rank 256 and store the encoder `E` and decoder `D` in bfloat16. Before quantization, the fitted prediction is `((x - mx) / sx) @ E @ D + c.flatten()`.

The implementation streams documents. Its dominant allocations depend on feature width `d` and output width `16 * hidden_size`, not the document count: the feature Gram and cross-product alone require `4 * d * (d + 16 * hidden_size)` bytes in float32. The factorizations need additional workspace. Use a high-memory GPU for paper-size fits. A small example with fewer than 257 anchors cannot fit the paper's rank. Lower `--rank` only for experiments with a matching model configuration, or provide more data.
