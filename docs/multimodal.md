# Local image prompts and Qwen3.5 captures

For **inference**, build a prompt-only JSONL file and pass it to the SGLang
benchmark client. No labels, tokenizer or model are needed to build the file.
For **experimental capture**, supply a complete response and a local vision-language
model instead. The two inputs are not interchangeable.

Run from the repository root. Use a fresh working directory outside the checkout.
The image examples need Pillow 10.1 or newer. For capture, use the
[training environment](setup.md) with the `vision` extra (Pillow and a matching
torchvision). The examples and capture command do not download anything.

```bash
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
export RUN="$(mktemp -d)"
```

## Build a request with your own images

Pass local PNG or JPEG files in the order you want the model to see them. For
a quick check without any assets, make two small images first:

```bash
python - <<'PY'
import os
from pathlib import Path
from PIL import Image

run = Path(os.environ["RUN"])
Image.new("RGB", (320, 192), "red").save(run / "red.png")
Image.new("RGB", (192, 320), "blue").save(run / "blue.jpg")
PY

python examples/multimodal.py \
  --image "$RUN/red.png" --image "$RUN/blue.jpg" \
  --prompt 'Describe these images in order.' --output "$RUN/pair.jsonl"
```

For several requests, use `--input` instead of `--image` and `--prompt`.
Each UTF-8 JSONL row has a plain `prompt`, an ordered, nonempty `images` list
and an optional unique string `id`. Relative paths resolve next to the manifest.
Do not include an answer, a URL, a video or chat-template control tokens.

```bash
cat > "$RUN/questions.jsonl" <<'JSONL'
{"id":"first","images":["red.png"],"prompt":"What color is the rectangle?"}
{"id":"reversed","images":["blue.jpg","red.png"],"prompt":"Which image is wider than it is tall?"}
JSONL
python examples/multimodal.py --input "$RUN/questions.jsonl" --output "$RUN/eval-requests.jsonl"
```

The output contains `id`, `text` and `image_data`. The fixed Qwen3.5 prompt
uses one user turn, one `<|vision_start|><|image_pad|><|vision_end|>` per image
before the question and a non-thinking assistant prefix. The server expands
the image placeholders, not the example script. Each inline data URL contains
the original image bytes, **including any embedded metadata**. Treat the JSONL
like the source files. The script decodes each image with Pillow and checks
each row with the benchmark client's `request_body` before publishing the file.

## Generate synthetic workloads

```bash
python examples/synthetic_benchmark.py --kind document --count 4 --pages 2 \
  --seed 7 --output "$RUN/documents.jsonl"
python examples/synthetic_benchmark.py --kind chart --count 4 --pages 2 \
  --seed 7 --output "$RUN/charts.jsonl"
python examples/synthetic_benchmark.py --kind text --count 4 --records 1024 \
  --seed 7 --output "$RUN/ledgers.jsonl"
```

`--count` is the number of requests. Each document or chart request has
`--pages` images, rendered locally as packing lists or bar charts with Pillow's
built-in font. The text-only task asks for entries in a long shipment ledger;
`--records` counts lines, **not tokens**. Leave room for the expanded prompt and
completion in the server context. Reuse the same JSONL for matched runs: the
seed fixes the generated values, but font rendering and PNG compression can
vary by library build. These are functional workloads, not quality scores or
reproductions of paper results.

## Run the local client

The steps above need neither a GPU nor a running server. To generate answers,
follow [local inference](inference.md) in the serving environment. Use a local
Qwen3.5 vision-language target with its processor and add `--multimodal` to the
server command. For example, start plain decoding first:

```bash
export MODEL=/path/to/local/Qwen3.5-4B
python -m linear_spec.runtime.serve --method plain --target "$MODEL" \
  --multimodal --port 30000
```

From another terminal with the same `RUN` path, run:

```bash
python -m linear_spec.eval.benchmark --prompts "$RUN/pair.jsonl" --port 30000 \
  --max-new 128 --save-generations --out "$RUN/plain-results.jsonl"
```

This sends the rendered prompts to the local loopback server. No `--tokenizer`
is needed. To compare a trained LinearSpec draft, restart with the LinearSpec
launch arguments from the inference guide **and** `--multimodal`, then repeat
with the same prompts and a new `--out` path. Only the server needs the draft.

## Experimental: capture an image-conditioned response

Use the training environment and a dense Qwen3.5 target directory with local
safetensors, tokenizer and processor files. Each row has `images`, `prompt`,
`response` and optionally `id`. Supply plain text, not chat-template markers.
The example response below is a supplied continuation, not a claim about what
the model generates. For training, use your own complete responses and keep
evaluation examples separate.

```bash
export MODEL=/path/to/local/Qwen3.5-4B
cat > "$RUN/answers.jsonl" <<'JSONL'
{"images":["red.png","blue.jpg"],"prompt":"Describe these images in order.","response":"The first image is a solid red rectangle. The second image is a solid blue rectangle. Both have uniform colors, with no text or other objects."}
JSONL

python -m linear_spec.data.multimodal --model "$MODEL" \
  --input "$RUN/answers.jsonl" --output "$RUN/image-captures" \
  --ids 27 28 29 30 31 --seq-length 8192 --chunk-size 512 --device cpu
```

Run CPU capture in a fresh process. It uses float32; the entire target and
activations must fit in memory. `--device cuda` selects bfloat16 on one GPU.
The example layer IDs are for the 4B/9B LinearSpec draft; for 2B use
`--ids 19 20 21 22 23`. See the [layer table](data.md#capture-training-tensors)
for other draft families. The sequence limit includes expanded visual tokens
and the answer. Oversize documents fail rather than being clipped. The default
`--min-response-tokens 17` leaves an eligible anchor for a 16-token block.

The processor expands image tokens in the same rendered prefix as the benchmark.
The response is tokenized separately to preserve that prefix. No stop token is
added. The vision tower supplies the image embeddings to the language decoder;
**the text-only `linear_spec.data.capture` command does not do this**. The LM
head projects the final normalized states in `--chunk-size` rows at a time.

Each `hs_<index>.safetensors` contains one unpadded sequence, in input order.
Metadata records `modality=image` and `capture_ids` as a JSON list. Let `T` be
the expanded length, `N` the image count, `L` the selected layer count and `H`
the decoder width. All tensors except `aux_hidden_states` are int64.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `token_ids` | `[T]` | Expanded prompt IDs followed by the supplied response IDs |
| `loss_mask` | `[T]` | One only on response tokens, not on visual tokens or the assistant prefix |
| `target_ids` | `[T]` | Verifier argmax **after** each position; `target_ids[t-1]` predicts token `t` |
| `aux_hidden_states` | `[T,L,H]` | bfloat16 decoder layer **inputs** in `--ids` order |
| `image_grid_thw` | `[N,3]` | Processor patch grids before spatial merging, in input order |
| `mrope_positions` | `[3,T]` | Temporal, height and width coordinates used by Qwen3.5 |
| `mrope_position_delta` | `[1]` | `max(mrope_positions) + 1 - T`, the final text offset |

The [trainer](training.md) and [offline evaluator](inference.md) read these
positions as `[1,3,T]` for a single document. LinearSpec rotates context keys
using all three axes. The scalar offset applies to text after the last image;
it cannot reconstruct positions inside an image. Token and cache indices stay
physical. DFlash and DSpark use their 1-D draft positions by design.

For the paper's phase order, [mix image captures with short training text](training_walkthrough.md#8-continue-on-images-and-text) and pass the **long-text draft** with `--init-draft`. Do **not** refit the projection. Use matching capture IDs and a fresh, flat directory: image and text capture commands both number their files from `hs_0.safetensors`. The linked example uses distinct names and counts expanded sequence tokens to approximate the [paper's image/text mixture](paper_training_recipe.md#images-and-text).

The red and blue images above are format examples, not independent splits. Capture different held-out images into `image-eval-captures/` for evaluation with `mm/`. Capture alone does not train a draft or measure served performance.

### Offline check

```bash
OMP_NUM_THREADS=1 python -m pytest -p no:cacheprovider -q tests/data/test_multimodal_local.py
```

With the training and vision dependencies installed, the test builds a tiny
random Qwen3.5 vision-language target and processor locally, then compares the
saved layer inputs, predictions and positions with a full forward pass. No
pretrained checkpoint, server, GPU or external image is required.
