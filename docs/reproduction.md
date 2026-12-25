# Reproducing the method and comparing results

The [paper](https://arxiv.org/abs/2612.02985) reports experiments with trained drafts. This release lets you run the method and measure new results on your own data. It does not include the paper's LinearSpec, DFlash or DSpark checkpoints, the fitted entry projections, or the exact training and evaluation corpora. The CPU example uses a random target and is a functional check, not a model-quality baseline.

For the exact settings and known differences, see the [paper training recipe](paper_training_recipe.md). For commands that work together on your own data, use the [three-phase walkthrough](training_walkthrough.md).

## From the paper to the code

| Paper result | What you can run | What the release does not reproduce |
| --- | --- | --- |
| Table 2: short and long text | [Train a draft](training.md), [prepare local sources](benchmark_data.md), [build matched prompts](workloads.md) and [measure served acceptance and decode speed](paired_runs.md). Compare against `plain` for autoregressive speedup and `dflash` for the relative gain over DFlash. | The exact prompt mix, trained weights and timing runs. The [long-text table](#long-text-by-target-size) separates results with and without synthetic retrieval. |
| Table 2: images and long multimodal inputs | [Capture local image examples](multimodal.md#experimental-capture-an-image-conditioned-response) and benchmark ordered image prompts with `--multimodal`. The [synthetic examples](multimodal.md#generate-synthetic-workloads) can exercise multi-page inputs. | The original document and video suite. Synthetic charts and pages are not substitutes for the reported benchmarks. |
| Table 3: other drafters | [Train matched baselines](training.md#choose-a-recipe-and-capture-the-right-layers) and [convert them for serving](inference.md#optional-comparisons). Use `dflash` and `dspark` for the fused baselines. `stock-dflash` is a separate control. | The additional drafter variants outside these recipes. DSpark here is our reimplementation. |
| Table 4: memory reads | [Run paired interventions](ablations.md#table-4-paired-offline-measurements) on fixed captures: zero or swap recurrent states, window attention and successor reads, or remove image KV rows. Also [swap recurrent reads during live decoding](ablations.md#table-4-live-state-swap). | Offline acceptance is not served AL. The live protocol needs your own pairs and does not reproduce the historical GPU assignments. |
| Table 5: architecture | [Train separate 4B controls](ablations.md#table-5-independent-training-runs), including lift only, lift plus GDN head, full model, random readout and DFlash plus GDN. | No pre-trained ablation weights, original multi-seed sweep or specialized servers for the nonstandard arms. |
| Concurrency experiments | [Batched LinearSpec](batched_gdn.md) and [batched fused baselines](batched_baselines.md) for greedy 4B text and [images](batched_mm.md). Use the [benchmark sweep](sweep.md) and [optional memory policy](memory_policy.md). | No native video batching, automatic reconstruction of the original clusters or claim of identical pool capacity. |
| Task quality | [Score saved completions](scoring.md) from eligible local workloads, including paired differences and per-task bootstrap intervals. | No original data, execution of generated programs, model judges or pooled multimodal estimates. |

## Reading the figures and tables

![A hybrid VLM exposes its states and KV cache to LinearSpec. The lower panels show the two document tasks separately and compare acceptance length across four context lengths.](assets/performance.svg)

[Enlarge the diagram](assets/performance.svg) · [Original Figure 1](https://arxiv.org/pdf/2612.02985#page=1) · [Figure 2 and source code](method.md#follow-figure-2-in-the-implementation)

The page and video icons above are illustrations. The [README chart](../README.md#results-from-the-paper) uses the five context lengths from Table 16 **without** synthetic retrieval. The chart below answers a different question: how does LinearSpec compare with both baselines on three 4B workloads?

![Qwen3.5-4B relative decode speed vs. DFlash and DSpark on short text, page images and long text. The latter includes synthetic retrieval.](assets/decode-speed.svg)

The dots and triangles are point estimates from [Table 11](https://arxiv.org/pdf/2612.02985#page=21). Horizontal lines are 95% paired bootstrap intervals over prompts; zero means equal decode speed. The short-text estimate against DFlash is +0.6% (−1.7% to +2.9%), so that comparison does not establish a win.

- **Figure 1(b), decode speed:** the headline gains (+17.1% over DFlash and +8.6% over DSpark) pool 100 document QA and 60 GovReport requests in MMLongBench's 128K setting. The setting specifies the page selection, not a fixed token count. They are not arithmetic means of the bars. [Table 11](https://arxiv.org/pdf/2612.02985#page=21) gives 95% confidence intervals for each comparison. The pooled intervals exclude zero; the document QA interval against DSpark alone includes zero. Table 2's long multimodal total adds 56 subtitled video requests for 4B. The release accepts ordered images, not the original video benchmark.
- **Figure 1(c), acceptance length:** a separate analysis uses 32 multi-page prompts per length. The DSpark curve comes from a separate run. The y-axis counts committed tokens per verification round (acceptance length, AL), not tokens per second. At 128K, the relative AL gains are 19.4% over DFlash and 12.2% over DSpark. Those percentages are not speedups.
- **Figure 2:** for a worked example and links to each of the five operations, see [one decoding round](method.md#follow-figure-2-in-the-implementation). The figure describes the 4B target. The 2B target uses different layer indices.
- **DSpark (Appendix B and [Table 10](https://arxiv.org/pdf/2612.02985#page=20)):** the 65,536-token frequency subset applies to LinearSpec's learned serving bias. For DSpark, follow the [implementation description](https://arxiv.org/pdf/2612.02985#page=21), not the shared-subset wording. Both the [batch-1 DSpark head used for the main comparisons](../src/linear_spec/runtime/sglang_dspark_fused.py) and the [batched head](../src/linear_spec/runtime/fast_dspark_batched.py) use full BF16 weight tables and up to 512 candidates per step: the 256 highest-scoring base tokens plus 256 recent token IDs, deduplicated. Do not apply LinearSpec's ranking file to DSpark.
- **Table 4:** the general caption says the pointer is disabled. For the two-request recurrent-state swap, keep the pointer **on in both arms** to match the reported experiment. Use **off** for the other interventions. See the [ablation protocol](ablations.md#table-4-paired-offline-measurements).

### Long text by target size

Relative decode speed of LinearSpec vs. retrained DFlash, excluding prefill. The first three columns use 70 prompts per length, including synthetic retrieval. The last column uses the 60 remaining prompts at 128K.

| Target | 8K | 32K | 128K | 128K without synthetic retrieval |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | +1.3% | +21.7% | +45.6% | +26.3% |
| Qwen3.5-4B | +4.2% | +14.7% | +28.7% | +15.7% |
| Qwen3.5-9B | +2.3% | +16.1% | +32.1% | +19.6% |

For the [homepage plot](../README.md#results-from-the-paper), remove the ten synthetic retrieval prompts at **each** length. These are relative decode speeds vs. retrained DFlash, not speedups vs. plain autoregressive decoding. A negative value means LinearSpec was slower.

| Target, without synthetic retrieval | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | −1.1% | +10.8% | +13.5% | +15.7% | +26.3% |
| Qwen3.5-4B | +1.9% | +5.7% | +7.0% | +13.5% | +15.7% |
| Qwen3.5-9B | +0.9% | +5.1% | +9.0% | +10.1% | +19.6% |

[Table 2: all targets](https://arxiv.org/pdf/2612.02985#page=5) · [Table 11: confidence intervals](https://arxiv.org/pdf/2612.02985#page=21) · [Table 16: retrieval breakdown](https://arxiv.org/pdf/2612.02985#page=25)

### Cache capacity and concurrent requests

**Measured capacity.** In [Table 24](https://arxiv.org/pdf/2612.02985#page=31), SGLang 0.5.21's default KV pool held 950,511 tokens for LinearSpec versus 552,658 for DFlash (+72.0%). SGLang stored keys and values for the full context in all six draft layers of DFlash and DSpark, even though five layers use sliding-window attention.

**Estimated capacity with windowed storage.** For 32 concurrent 32K-token requests, the paper estimates that keeping only the last 4,096 positions in each of those five layers would narrow LinearSpec's capacity advantage to about 18% over DFlash and 19% over DSpark. These estimates describe KV pool capacity, not measured throughput.

**Measured concurrency.** In a [separate sweep (Table 25)](https://arxiv.org/pdf/2612.02985#page=32) with 32 concurrent 32K-token text requests, LinearSpec decoded 29 requests at once, DFlash 17 and DSpark 16. Do not use the pool-size ratio to predict throughput or an exact batch limit on another machine.

The method never appends a second draft KV history. That is distinct from how a serving framework reserves memory. SGLang's default initialization can still allocate a pool for the unused stub. Record the [memory policy](memory_policy.md), memory fraction, context limit and request limit alongside [your sweep](sweep.md).

## Which checkpoint to evaluate

For the main comparisons, use the same target revision and training phase for each method. Appendix B describes the paper's schedule. Each phase starts from the **last** checkpoint of the preceding phase, with a fresh optimizer and learning-rate schedule. The checkpoint with the lowest validation loss is not necessarily the one used for the reported results.

| Phase | Schedule in the paper | Local entry point | Evaluation use |
| --- | --- | --- | --- |
| Short text | 6 epochs | [Capture training inputs](data.md#capture-training-tensors), [fit the projection](lift.md) for LinearSpec only, then [train](training.md#example-4b-linearspec). | Starting point for long-context training. |
| Long text | 1 epoch | [Continue training](training.md#continue-training) with `--init-draft` and long-text captures. | Use the final long-text draft for **both short and long text** in Table 2. |
| Images + text | 3 epochs | Continue from the long-text draft with [image-conditioned captures](multimodal.md) and matching text captures. | Use the final multimodal draft for the **image and long multimodal** results in Table 2. |

The [single-GPU walkthrough](single_gpu.md) stops after a short training check by default. Its `short/` directory is not the final paper draft. The local trainer processes one document per rank by default. [Packing](packing.md) groups whole documents into one sequence per rank. [Single-node DDP](distributed.md) supports either mode; it does not split a sequence's anchors across GPUs. Matching epoch counts alone will not reproduce the paper's step counts or optimization trajectory. Split documents before capture. Fit the projection and build the serving token ranking from training data only.

## What differs from the research setup

- **Model.** The standalone implementation retains the copied GDN and attention layers, the rank-256 entry projection, the sequential Markov head and the pointer. The head exposes a single-step low-rank read for generation. The [recipes](../configs/e3/arms.json) take your local projection through `--lift-init`; a recipe is not a checkpoint.
- **Data and training.** Local JSONL and safetensors replace the original storage, distributed capture and training jobs. Keep prompt order, splits, supervision and training budgets comparable across methods. Use the [correct capture layers](training.md#choose-a-recipe-and-capture-the-right-layers) for each method.
- **Serving.** For the closest comparison to the paper, use SGLang 0.5.21 on a full A100 with `--head-backend persistent` for LinearSpec. The launcher creates an initialization-only configuration for SGLang; the real target and LinearSpec draft still need weights. The experimental `torch` head and the [reference decoder](reference.md) are alternatives for compatibility and correctness, not the paths used for the reported speedups.

## Forward checks and training reproducibility

For LinearSpec, use [the paper training backend](training.md#choose-a-training-backend) to select the original compiled training forward configuration and model-specific CE implementation. The 4B recipe uses the V2 backward that recomputes chunks; 2B and 9B use the V3 Triton kernels that form gradients during the forward pass. Keep gradient checkpointing enabled, use BF16 autocast and retain the FLA state scan. `--backend reference` uses [checkpointed PyTorch cross-entropy](../src/linear_spec/speculators_ext/label_loss.py). It is useful for inspection and CPU tests, but mixed-precision losses and gradients can differ even if greedy predictions agree.

The backend does not restore the distributed experiment environment. Single-node DDP reads local captures rather than streaming data. Short inputs can use an SDPA fallback, and padded anchor slots do not contribute to the feature loss. DFlash uses the reference loss. DSpark defaults to the reference loss and supports [its original V3 loss](dspark_training.md) with explicit `--backend paper`. Neither backend guarantees identical long-run training trajectories.

For a training comparison, hold the capture files, anchor indices, precision, compilation settings, CE chunk size and effective batch fixed. Compare logits, loss and gradients separately before comparing checkpoints trained for many steps. For a serving comparison, compare the committed output IDs and stop reasons before interpreting timings.

## How to report a local comparison

1. Record the target revision, draft recipe and phase, data split, seed, device and package versions. Use the [serving settings](inference.md#3-measure-served-acceptance-and-speed) appropriate to the workload. Keep the target, prompts, generation limit and concurrency fixed across methods.
2. Save a correctness run with `--save-generations` for each method and [compare output IDs and stop reasons](inference.md#check-greedy-parity) against `plain`. A successful speed comparison does not establish output parity.
3. For runs with saved completions, use the [paired report](paired_runs.md) to check timing, acceptance and output differences together. For timing-only runs, use [compare.py](../scripts/eval/compare.py). Report the baseline and whether synthetic retrieval is included. Relative decode gain is `100 × (candidate tokens/s ÷ baseline tokens/s − 1)`; it excludes prefill. Report end-to-end time separately.
4. Label [offline acceptance](inference.md#4-offline-al-on-held-out-captures) separately from served acceptance. The offline evaluator conditions on recorded continuations. It does not measure wall time or the cost of verification.
