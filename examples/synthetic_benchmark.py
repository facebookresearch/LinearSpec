# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Generate deterministic local document, chart or long-text benchmark prompts."""

from __future__ import annotations

import argparse
import random
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

from linear_spec.data._io import Row
from linear_spec.data.multimodal import benchmark_row, write_prompts

_ITEMS = ("Pencils", "Folders", "Notebooks", "Markers", "Erasers")
_QUESTIONS = {
    "document": (
        "Transcribe each packing list in page order. For each page give the lot, "
        "the item names and quantities, and the total number of units."
    ),
    "chart": (
        "Read each chart in page order. List the units shipped for each item, "
        "then name the item with the largest shipment on each page."
    ),
}


def page(kind: str, number: int, rng: random.Random) -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (640, 448), "white")
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=30)
    body = ImageFont.load_default(size=23)
    ink, accent = "#16314a", "#186657"
    heading = "Packing list" if kind == "document" else "Units shipped"
    draw.rectangle((0, 0, 640, 76), fill=ink)
    draw.text((30, 19), heading, font=title, fill="white")
    draw.text((500, 24), f"Page {number}", font=body, fill="white")
    values = rng.sample(range(10, 100), len(_ITEMS))
    if kind == "document":
        draw.text((30, 95), f"Lot {rng.randrange(1000, 10000)}", font=body, fill=accent)
        draw.text((470, 95), "Quantity", font=body, fill=ink)
        for i, (name, value) in enumerate(zip(_ITEMS, values)):
            y = 147 + 56 * i
            draw.line((30, y - 10, 610, y - 10), fill="#bac8d3", width=2)
            draw.text((30, y), name, font=body, fill=ink)
            draw.text((540, y), str(value), font=body, fill=ink)
    else:
        for i, (name, value) in enumerate(zip(_ITEMS, values)):
            y = 105 + 66 * i
            draw.text((28, y), name, font=body, fill=ink)
            end = 180 + 4 * value
            draw.rectangle((180, y - 4, end, y + 32), fill=accent)
            draw.text((end + 10, y), str(value), font=body, fill=ink)
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def ledger(records: int, rng: random.Random) -> str:
    lines = ["Shipment ledger (one shipment per line):"]
    for i in range(records):
        item = rng.choice(_ITEMS)
        lines.append(f"S{i:06d} | {item} | {rng.randrange(1, 1000)} units")
    query = sorted(rng.sample(range(records), min(3, records)))
    keys = ", ".join(f"S{i:06d}" for i in query)
    lines.append(f"Report the item and quantity for each of these shipments: {keys}.")
    return "\n".join(lines)


def prompts(args: argparse.Namespace) -> Iterator[Row]:
    rng = random.Random(args.seed)
    size = args.records if args.kind == "text" else args.pages
    for i in range(args.count):
        key = f"{args.kind}-{size}-{args.seed}-{i}"
        if args.kind == "text":
            yield benchmark_row(key, ledger(args.records, rng))
        else:
            pages = [page(args.kind, n + 1, rng) for n in range(args.pages)]
            yield benchmark_row(key, _QUESTIONS[args.kind], pages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("document", "chart", "text"), required=True)
    parser.add_argument("--output", required=True, type=Path, help="New JSONL file")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=1, help="Number of requests")
    parser.add_argument("--pages", type=int, help="Images per request (default: 1)")
    parser.add_argument(
        "--records", type=int, help="Ledger rows per text request (default: 256)"
    )
    args = parser.parse_args()
    if args.kind == "text" and args.pages is not None:
        parser.error("--pages applies only to document and chart")
    if args.kind != "text" and args.records is not None:
        parser.error("--records applies only to text")
    if args.pages is None:
        args.pages = 1
    if args.records is None:
        args.records = 256
    if min(args.count, args.pages, args.records) < 1:
        parser.error("--count, --pages and --records must be positive")
    write_prompts(args.output, prompts(args))


if __name__ == "__main__":
    main()
