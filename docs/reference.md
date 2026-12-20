# Greedy LinearSpec decoding in PyTorch

Use this path to inspect one text completion or check a draft without starting
SGLang. It runs the trained `LinearSpecDraftModel` and a local Transformers
Qwen3.5 target. It needs **no DFlash checkpoint, token ranking, capture files or
server**. It is a correctness reference, not a speed benchmark.

## Run locally

Use the [training environment](setup.md#training-and-capture), including
Speculators. Supply a local dense Qwen3.5 checkpoint with its tokenizer and the
matching [LinearSpec training checkpoint](training.md) from `save_draft`
(`config.json` and `model.safetensors`). Do not use a converted serving
checkpoint or a DFlash/DSpark baseline. No weights are included.

Run in a fresh Python process so Transformers can select its PyTorch kernels
on CPU before GPU extensions are imported:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m linear_spec.runtime.reference \
  --target /path/to/local/Qwen3.5-4B \
  --draft /path/to/local/linearspec-draft \
  --prompt 'The first five prime numbers are' --max-new 32 --device cpu
```

`--prompt` is raw text. The tokenizer adds no special tokens or chat template;
render chat prompts first if needed. The prompt must encode to at least one
token. `--max-new` defaults to 32 and may be zero. The CLI stops on the target
generation config's EOS id or ids, falling back to the tokenizer's EOS id.
It does not apply sampling, repetition penalties or other logits processors.

Standard output is one JSON object:

| Field | Meaning |
| --- | --- |
| `output_ids` | Generated token ids, excluding the prompt and including a generated EOS. |
| `text` | Decoded completion with special tokens skipped. |
| `proposed` | Draft tokens sent for verification, including rejected suffixes. |
| `accepted` | Draft tokens actually committed; excludes prefill and target bonuses. |
| `verify_ct` | Block verification passes, excluding prefill. |

## How it works

1. Run the target on the whole prompt. Keep the requested decoder **inputs**
   in checkpoint order and emit the target's greedy next token as the anchor.
2. Reconstruct the target GDN states, convolution histories and attention
   context from rows strictly before the anchor. Use the anchor embedding and
   cache lift to run the draft's continuation layers once for the entire block.
   Slot zero is known; a 16-slot draft proposes at most 15 tokens.
3. Score one slot at a time over the full vocabulary. Replay the causal Markov
   head and bigram pointer on the prefix and the draft's own previous choices.
   Unfilled slots are zero-padded for the fixed-size operators, not supplied by
   the target. A pointer into the draft path has a token but no target KV value.
4. Run **one** causal target pass on the whole committed prefix plus the
   proposals. The anchor row predicts the first proposal. Accept consecutive
   matches up to the first disagreement. Discard the rejected suffix and its
   hidden states. The next anchor is the target correction at the mismatch, or
   the target bonus after a fully accepted block. Stop before adding a bonus if
   an accepted EOS or the length limit already ended the completion.

## Scope and checks

CPU is the default and uses FP32 weights. **Expect slow decoding**: every round
recomputes the full prefix without KV caching, and every slot replays the
sequential head. Both models, hidden states and temporary tensors must fit in
memory. Start with a small model and a short prompt. The optional
`--device cuda` path requires compatible BF16 hardware and software, uses a
BF16 target and the PyTorch draft state scan. We smoke-tested a short 9B
completion on SM80. This is not a throughput or hardware-portability claim.
It does not use the [fused serving worker](inference.md).

The reference handles one unpadded text prompt, not media, trees or batches.
The verification rule preserves greedy decoding when the target's causal
argmax is stable. Different sequence shapes, kernels or precisions can change
close floating-point decisions. Compare token ids with the same model, input
ids and EOS policy, not decoded strings or results from a different backend.

Run the offline CPU tests in the training environment from the repository root:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m unittest discover \
  -s tests/runtime -p 'test_reference.py' -v
```

The tests build temporary synthetic checkpoints and a tokenizer, compare token
ids against independent one-token-at-a-time target decoding, inspect the
sequential head inputs, and run the CLI. They skip without the training
dependencies. They do not measure trained acceptance rates or throughput.
