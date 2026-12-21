# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Trace the README's bigram lookup and prefix acceptance without model weights."""

from __future__ import annotations

import argparse

import torch
from linear_spec.eval.tau import acceptance
from linear_spec.models.pointer import path_pointer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--accept-all",
        action="store_true",
        help="Use a target that agrees with all three proposals and adds G.",
    )
    args = parser.parse_args()

    # One ASCII letter per token. B is the anchor; X separates the two spans.
    prefix = b"ABCDFXAB"
    anchor = len(prefix) - 1
    print("Prefix: A B C D F X A | B (anchor)")
    proposals: list[int] = []
    for _ in range(3):
        hit = path_pointer(prefix, anchor, proposals)
        if not hit.found:
            raise RuntimeError("Expected a repeated pair in this example")
        pair = (prefix + bytes(proposals))[-2:]
        print(f"{chr(pair[0])} {chr(pair[1])} -> {chr(hit.token)}")
        # For illustration, always take the candidate. A trained head gates it.
        proposals.append(hit.token)

    # Script the verifier, not the acceptance decision. Slot zero is ignored.
    target = b"CDFG" if args.accept_all else b"CDE"
    draft_ids = torch.tensor([[prefix[anchor], *proposals]])
    target_ids = torch.tensor([[prefix[anchor], *target[: len(proposals)]]])
    tau, accepted = acceptance(draft_ids, target_ids, torch.ones_like(draft_ids))
    n = int(accepted.sum())
    output = bytes(proposals[:n]) + target[n : n + 1]
    print("Draft:", " ".join(bytes(proposals).decode("ascii")))
    print(f"Accepted: {n} | Target adds: {chr(target[n])}")
    print(f"Output: {' '.join(output.decode('ascii'))} | AL: {tau.item()}")


if __name__ == "__main__":
    main()
