# Two CPU examples

## Trace a decoding round

With the [core package](setup.md#core-cpu-check) installed, run these commands from the repository root:

```bash
python examples/one_round.py
python examples/one_round.py --accept-all
```

![The pointer suggests C D F after a repeated A B. The target accepts C D, rejects F and chooses E.](assets/one-round.svg)

The first run prints `Output: C D E | AL: 3`. The second prints `Output: C D F G | AL: 4`: the three proposals all match, so the target supplies an extra token. The [example](../examples/one_round.py) runs real pointer and acceptance functions, but takes every suggestion and uses scripted target predictions. [Follow each lookup](method.md#worked-example-where-acceptance-stops).

## Train a tiny LinearSpec draft on CPU

This independent exercise uses a random target, not the scripted example above. It tests the full training pipeline without a model download.

Activate the [training environment](setup.md#training-and-capture), including
Speculators and its matching `hs_connectors`. The core-only and serving
environments do not include all the training dependencies. From the repository
root, run:

```bash
python examples/quickstart.py --work-dir ../linearspec-demo
```

Choose a **new directory** outside the checkout. The script creates it and
refuses to overwrite an existing path. A run writes about 10 MB. It uses CPU
only, runs offline and needs no tokenizer, model download, dataset or server.

## What to check

Look for **4 training steps**, **0 skipped documents**, then **104 anchors**
in `anchors.all.anchors` and a final `Done` line. The loss should be finite;
it need not decrease over four different documents. A warning about falling
back to CPU is expected if GPU extensions are installed.

The [example](../examples/quickstart.py) runs the same capture, fitting,
training and evaluation commands used for real data:

1. Initialize a random Qwen3.5 text model with 24 layers, hidden width 64 and a
   vocabulary of 512. `linearspec-2b` selects the original 2B **layer layout**,
   not 2 billion parameters or pretrained weights.
2. Write four synthetic training documents and one held-out document. Capture
   the verifier's inputs to layers 19–23 and its next-token argmax labels in
   separate directories. The token IDs are random; the labels come from actual
   verifier forward passes.
3. Fit the [rank-256 entry projection](lift.md) on **training captures only**.
   Train for one epoch with eight sampled anchors per document, then save the
   draft. Token 511 is reserved as the mask token, so no tokenizer is needed.
4. Reload the saved draft with its verifier and evaluate every eligible anchor
   of the held-out document. Of 128 tokens, the first 8 are prompt tokens and
   the last 16 are excluded by the full-block boundary, leaving 104 anchors.

`tau` counts one bonus token plus the leading draft tokens that match the
verifier, from 1 to 16. A value near 1 is normal for random inputs and weights.
This checks the training pipeline, not model quality or serving speed.

## Files in the run directory

| Path | Contents |
| --- | --- |
| `verifier/` | Random local target needed to reload the draft |
| `train.jsonl`, `eval.jsonl` | Synthetic token IDs and loss masks |
| `captures/`, `eval-captures/` | Training and held-out tensors, one file per document |
| `lift.pt` | Fitted initialization for fresh LinearSpec training |
| `draft/` | Trained `config.json` and `model.safetensors` |
| `anchors.jsonl` | One offline evaluation record per held-out anchor |

## Next steps

- **Inspect a memory read.** Reuse `verifier/`, `draft/` and `eval-captures/` in the [zero-state ablation](ablations.md#table-4-paired-offline-measurements). Compare acceptance on the same anchors with and without the inherited recurrent states. Random weights cannot establish a quality gain.
- **Generate text.** The tiny verifier has no tokenizer. Use a real local target and tokenizer, follow the [single-GPU example](single_gpu.md#run-with-your-own-data) and [check the saved draft against plain decoding](single_gpu.md#check-the-saved-draft-against-plain-decoding). Its draft is under `short/`, not the CPU example's `draft/`.
- **Train the full recipe.** [Prepare local inputs](data.md) and follow the [three-phase walkthrough](training_walkthrough.md). Keep evaluation documents out of both projection fitting and training. DFlash and DSpark use different capture IDs and skip the fit.
