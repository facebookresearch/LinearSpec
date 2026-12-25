# One LinearSpec decoding round

[Overview](../README.md#how-it-works) · [Paper](https://arxiv.org/abs/2612.02985) · [Model implementation](../src/linear_spec/speculators_ext/model.py)

Suppose the target has processed positions through `a − 1` and chosen the token at `a`. We know this **anchor** token, but not its hidden states. We also do not know the next 15 tokens. LinearSpec estimates a whole block of hidden states first, then proposes tokens in order. The distinction matters: it runs the four large draft layers **once per block**, not once per proposal.

## Follow Figure 2 in the implementation

![Qwen3.5-4B shares its GDN states, convolution histories and attention KV rows with the draft. The numbered components correspond to the table below.](assets/architecture.svg)

[Enlarge the diagram](assets/architecture.svg) · [Original Figure 2](https://arxiv.org/pdf/2612.02985#page=3) · [Token example](#worked-example-where-acceptance-stops)

Read the upper row as the frozen target and the lower row as the drafter. The left panel shows the fusion layer, separate six-layer stack, growing KV cache and prompt prefill used by the paper's DFlash and DSpark baselines. LinearSpec replaces that path with reads from the target.

Solid blue arrows carry recurrent state. Dashed blue arrows read the attention cache, and dotted arrows collect the newest KV and convolution rows. The return arrow from the proposals to the head is the previous token, not a write into target memory. Steps 1–3 run once per block; steps 4–5 repeat for each proposal. Only the target verifies and commits.

| Step | What to inspect | Code |
| --- | --- | --- |
| 1. Entry projection | Standardize the anchor and newest cache rows, then encode once and decode all slots. | [`_top_lift_rows`](../src/linear_spec/speculators_ext/model.py) · [Ridge initialization](lift.md) |
| 2. Inherited GDN layers | Recover the committed recurrent and convolution state. During drafting, work on temporary state. | [Target continuations](../src/linear_spec/models/target_top.py) · [Live reads](../src/linear_spec/runtime/sglang_gdn.py) |
| 3. Attention and successor read | Select matching keys and fetch later values without crossing the anchor. | [`lagged_read` and `AttentionContinuation`](../src/linear_spec/models/target_top.py) |
| 4. Sequential head | Initialize from the final GDN state, then condition each step on the previous token. | [`GDNMarkovHead`](../src/linear_spec/speculators_ext/markov.py) |
| 5. Context pointer | Look up the last two tokens, then gate the low-rank correction and the successor's logit boost. | [`path_pointer`](../src/linear_spec/models/pointer.py) · [`BigramPointer`](../src/linear_spec/speculators_ext/markov.py) |
| Verification | Accept the matching prefix, choose the next token and commit the verified states. | [SGLang worker](../src/linear_spec/runtime/sglang_gdn.py) |

## Where the block starts

The draft layers start as copies of the target's top four layers. They need both an input for each slot and a memory of everything before the anchor. Those come from different places. The recurrent states have fixed size, but attending over the prefix, finding successors and scanning for matching token pairs still cost more as the context grows.

| Target | KV rows used by the entry projection | GDN layers continued from target state | Attention layer reading the prefix |
| --- | --- | --- | --- |
| Qwen3.5-2B | 19, 23 | 20, 21, 22 | 23 |
| Qwen3.5-4B / 9B | 27, 31 | 28, 29, 30 | 31 |

Layer numbers are zero-based. For example, the 4B recipe captures **five** layer inputs even though it copies **four** layers: layer 27 provides extra features for the projection. The [recipe file](../configs/e3/arms.json) calls these lists `capture_ids`, `top_lift_kv`, `top_lift_conv` and `top_layers`.

**Slot inputs.** Concatenate the anchor embedding, the previous position's keys (before rotary embedding) and values from both attention layers, and the latest row of each GDN convolution history. Standardize these features and encode them once into 256 dimensions. Each of the 16 slots has its own decoder and bias. For 4B, slot `j` estimates the input to layer 28 at position `a + j`. [Fit the projection](lift.md) on training captures before fine-tuning it with the draft.

**Prefix memory.** Each [Gated DeltaNet layer](../src/linear_spec/models/target_top.py) advances a scratch copy of its corresponding recurrent state and convolution history. The attention layer reads the target's final attention KV cache and attends causally within the new block. Its key and value path stays frozen so the block and prefix use the same representation. During local training the model reconstructs prefix memory from captures; during serving the [worker](../src/linear_spec/runtime/sglang_gdn.py) reads the target's live memory.

## How the next proposal depends on earlier ones

The four layers cannot see which tokens the drafter will actually choose. A [sequential GDN head](../src/linear_spec/speculators_ext/markov.py) starts from the last inherited GDN layer's target state. At each slot it combines the slot's hidden state with the preceding token, starting with the anchor, and adjusts the vocabulary logits.

Two lookups help with repeated spans such as names and table entries:

- **Successor read (attention):** Four heads match the anchor query to cached keys, keeping eight matches per head. For a match at `p`, slot `j` reads the value at `p + j` only if it is still before the anchor. This retrieves what followed a similar position.
- **[Bigram pointer](../src/linear_spec/models/pointer.py) (token IDs):** Find the most recent earlier occurrence of the last two tokens and suggest the token that followed them. A learned gate controls its influence. The pointer proposes text tokens; image information reaches the draft through attention and GDN states.

## Worked example: where acceptance stops

With the [core dependencies](setup.md#core-cpu-check) installed, run either trace from the repository root. No tokenizer, GPU or model download is needed.

```bash
python examples/one_round.py
python examples/one_round.py --accept-all
```

[The example](../examples/one_round.py) uses the actual `path_pointer` and `acceptance` helpers. It takes every pointer suggestion and supplies fixed target predictions to isolate the decision rule. It does **not** run a trained head, compute attention or measure speed. A trained drafter can choose a different token from the pointer's candidate.

Each letter represents one token. `X` separates the earlier span from the new one. The vertical bar separates the processed prefix from the anchor.

```text
Processed prefix         | Anchor   Slot 1   Slot 2   Slot 3
A B C D F X A            |   B
Draft                    |            C        D        F
Target's greedy choice   |            C        D        E
                                      yes      yes      stop
```

The last two tokens are `A B`. In the earlier occurrence, `C` came next. Once `C` is proposed, the pointer can match `B C` and suggest `D`, then match `C D` and suggest `F`. This lookup uses token IDs. It differs from the attention-based successor read, which matches keys and returns values.

- **Default:** the target accepts `C D` but predicts `E` instead of `F`. It discards the rejected suffix. `E` becomes the next anchor, so the output is `C D E`.
- **`--accept-all`:** the target agrees with `C D F` and adds `G`. The output is `C D F G`, so acceptance length is 4. Both traces assume enough remaining budget and no end-of-sequence token.

The [offline acceptance calculation](../src/linear_spec/eval/tau.py) counts `1 + leading matches`, so the default example scores **3**, not 2 or 16. The extra token comes from the target. Offline evaluation uses recorded continuations, whereas serving feeds the head its own proposals and pays for drafting and verification. To measure the effect on tokens per second, follow the [inference guide](inference.md).
