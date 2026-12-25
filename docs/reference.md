# Greedy LinearSpec decoding in PyTorch

Generate one text completion with a local Transformers Qwen3.5 target and a
trained `LinearSpecDraftModel`. This path needs **no SGLang server, DFlash
checkpoint, token ranking or capture files**. Use it to inspect proposals and
check correctness, not to measure fused serving performance.

## Run locally

Use the [training environment](setup.md#training-and-capture), including
Speculators. Supply a local dense Qwen3.5 checkpoint with its tokenizer and the
matching [LinearSpec training checkpoint](training.md) from `save_draft`
(`config.json` and `model.safetensors`). The reference decoder requires both
the GDN Markov head and the bigram pointer. If either is missing, follow the
[offline evaluation steps for ablations](ablations.md#table-5-independent-training-runs)
instead. Do not use a converted serving checkpoint or a DFlash/DSpark
baseline. No weights are included.

Run in a fresh Python process so Transformers can select its PyTorch kernels
before optional GPU extensions are imported:

```bash
HF_HUB_OFFLINE=1 python -m linear_spec.runtime.reference \
  --target /path/to/local/Qwen3.5-4B \
  --draft /path/to/local/linearspec-draft \
  --prompt 'The first five prime numbers are' --max-new 32 \
  --device auto --check-greedy
```

`--prompt` is raw text. The tokenizer adds no special tokens or chat template;
render chat prompts first if needed. The prompt must encode to at least one
token. `--max-new` defaults to 32 and may be zero. The CLI stops on the target
generation config's EOS id or ids, falling back to the tokenizer's EOS id.
It does not apply sampling, repetition penalties or other logits processors.

### Device selection

- `--device auto` (default) chooses the current CUDA device if PyTorch reports
  CUDA availability and **native** BF16 support. Otherwise it chooses CPU.
- `--device cpu` forces FP32 CPU inference, even on a machine with GPUs.
- `--device cuda` requires native BF16 support and fails rather than silently
  switching to CPU. The target uses BF16. The draft shares the target's input
  embedding and output projection, uses BF16 autocast for its continuation
  layers and keeps the reconstructed recurrent state and Markov head in FP32.

Unlike the [fused worker](inference.md), this path does not check for a
particular SM count or compile a custom CUDA extension. It uses the PyTorch
GDN and convolution implementations, the PyTorch draft state scan, and dense
scaled dot-product attention for the released 16-slot blocks. The training
environment may still install or import optional kernel packages.

The device check is **not** a hardware validation or a memory check. The
PyTorch build and driver must support your GPU architecture, and the models,
hidden states and temporary tensors must fit. A CUDA error or an out-of-memory
error does not trigger a CPU retry. Start with a small model and a short prompt.

## Read the result

Standard output is one JSON object:

| Field | Meaning |
| --- | --- |
| `device` | Resolved device: `cpu` or `cuda`. |
| `output_ids` | Speculative completion ids, excluding the prompt and including a generated EOS. |
| `text` | Decoded completion with special tokens skipped. |
| `proposed` | Draft tokens sent for verification, including rejected suffixes. |
| `accepted` | Draft tokens committed; excludes prefill and target bonuses. |
| `verify_ct` | Block verification passes, excluding prefill. |

`--check-greedy` adds a separate **target-only** run on the same device and
prompt, with the same length limit and EOS policy. It compares token ids, not
decoded strings. The extra target calls do not count toward `verify_ct`.
Omit the flag to skip this extra work.

- On an exact match the JSON includes `"greedy_match": true`.
- On a mismatch the CLI prints the speculative result with `"greedy_match":
  false` and `first_mismatch`, then exits with status 1. For example,
  `{"index": 2, "speculative_id": 17, "greedy_id": 9}` means the **third**
  completion token differs. The index is zero-based and excludes the prompt.
  A missing token on either side is `null`, not token id zero.

The check never replaces a divergent output with the plain result. The greedy
verification rule assumes a stable causal argmax. Block and single-token calls
can differ on close logits because of floating-point precision or kernel and
shape changes. Investigate a mismatch with the same checkpoint and prompt;
`--device cpu --check-greedy` provides an FP32 comparison if memory permits.

## How it works

1. Run the target on the whole prompt. Keep the requested decoder **inputs**
   in checkpoint order and emit the target's greedy next token as the anchor.
2. Reconstruct the target GDN states, convolution histories and attention
   context from rows strictly before the anchor. Use the anchor embedding and
   cache lift to run the draft's continuation layers once for the entire block.
   Slot zero is known; a 16-slot draft proposes at most 15 tokens.
3. Project the base logits together for the proposal slots within the length
   budget. Advance the Markov state once per slot using the previous choice.
   The bigram pointer searches only the prefix and the draft's own choices.
   A successor at or after the anchor has a token but no target KV value.
   Apply the pointer correction before projecting the low-rank bias and add
   the successor boost. Selection still covers the full vocabulary.
4. Run **one** causal target pass on the entire committed prefix plus the
   proposals. The anchor row predicts the first proposal. Accept consecutive
   matches up to the first disagreement. Discard the rejected suffix and its
   hidden states. The next anchor is the target correction at the mismatch, or
   the target bonus after a fully accepted block. Stop before adding a bonus if
   an accepted EOS or the length limit already ended the completion.

**Expect slow decoding.** Each round recomputes the whole prefix without KV
caching. Each proposal uses a host-side pointer lookup and reads back the
chosen token. The reference handles one unpadded text prompt, not media, trees
or batches. It makes no throughput guarantee.

## Offline CPU tests

Run from the repository root in the training environment:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m unittest discover \
  -s tests/runtime -p 'test_reference.py' -v
```

The tests build temporary synthetic checkpoints and a tokenizer, compare token
ids against independent one-token-at-a-time target decoding, check per-slot
scores against the training model on the completed path, and exercise the CLI.
Model tests skip without the training dependencies. Mocked device-selection
tests do not run CUDA kernels.
