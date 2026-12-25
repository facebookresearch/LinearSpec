# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Allow only explicit pairs of local test inputs to exchange draft state reads."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def prompt_key(ids) -> str:
    return hashlib.sha256(
        json.dumps(list(ids), separators=(",", ":")).encode()
    ).hexdigest()


class LivePairs:
    """One private experiment per worker, not a general serving policy."""

    def __init__(self, path: Path):
        self.requests = {}
        plan = json.loads(path.read_text())
        if not isinstance(plan, list) or not plan:
            raise ValueError("Expected a nonempty state-swap plan")
        for i, pair in enumerate(plan):
            keys = pair["prompts"]
            if len(keys) != 2 or keys[0] == keys[1]:
                raise ValueError("Expected two distinct prompts")
            for arm in ("control", "recurrent"):
                for rid, key in zip(pair[arm], keys, strict=True):
                    if not isinstance(rid, str) or not rid or rid in self.requests:
                        raise ValueError("Expected unique state-swap request IDs")
                    self.requests[rid] = (i, arm, key)
        self.trace = path.with_suffix(".rounds")
        self.trace.touch(mode=0o600, exist_ok=False)

    def select(self, reqs: list[Any]) -> bool:
        """Never borrow a slot from an unknown request or another pair."""
        if not 1 <= len(reqs) <= 2:
            raise ValueError("Expected one or two live requests")
        pair = None
        seen = set()
        for req in reqs:
            if req.rid not in self.requests:
                # SGLang uses an unrelated single request during startup.
                if len(reqs) == 1:
                    return False
                raise ValueError("Unregistered request in paired research run")
            index, arm, key = self.requests[req.rid]
            if req.rid in seen or (pair is not None and pair != (index, arm)):
                raise ValueError("Requests must belong to the same pair and arm")
            if prompt_key(req.origin_input_ids) != key:
                raise ValueError(
                    "Prompt does not match the registered state-swap input"
                )
            seen.add(req.rid)
            pair = index, arm
        return len(reqs) == 2 and arm == "recurrent"

    def record(self, reqs: list[Any], swapped: bool) -> None:
        if reqs[0].rid not in self.requests:
            return
        index, arm, _ = self.requests[reqs[0].rid]
        # Counts only, after drafting. No prompt, state, request ID or completion.
        with self.trace.open("a", encoding="utf-8") as output:
            output.write(json.dumps([index, arm, len(reqs), swapped]) + "\n")
