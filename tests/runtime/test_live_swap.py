# Copyright (c) Meta Platforms, Inc. and affiliates.

import json
from types import SimpleNamespace as NS

import pytest
import torch

from linear_spec.eval.live_swap import ARMS, plan, report
from linear_spec.runtime.live_pairs import LivePairs
from linear_spec.runtime.sglang_gdn import SGLangGDNDrafter


def test_only_registered_matching_pairs_can_swap(tmp_path):
    jobs, pairs = plan([{"input_ids": [12, i]} for i in range(4)], 16, 128)
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps(pairs))
    experiment = LivePairs(path)

    def req(i, arm="recurrent"):
        return NS(rid=pairs[i // 2][arm][i % 2], origin_input_ids=jobs[i]["input_ids"])

    assert experiment.select([req(1), req(0)])
    assert not experiment.select([req(2)])
    assert not experiment.select([req(0, "control"), req(1, "control")])
    assert not experiment.select([NS(rid="startup")])
    bad = req(1)
    bad.origin_input_ids = [42]
    for other in (req(0), req(2), req(1, "control"), bad, NS(rid="unknown")):
        with pytest.raises(ValueError):
            experiment.select([req(0), other])
    experiment.record([req(1), req(0)], True)
    assert json.loads(experiment.trace.read_text()) == [0, "recurrent", 2, True]


@pytest.mark.parametrize(
    "rows", [[], [[4]], [[2], [2]], [[-1], [2]], [[248320], [2]], [[1] * 112, [2]]]
)
def test_reject_invalid_inputs(rows):
    with pytest.raises(ValueError):
        plan([{"input_ids": ids} for ids in rows], 16, 128)


def test_recurrent_swap_leaves_other_reads_and_pools_untouched():
    d = SGLangGDNDrafter.__new__(SGLangGDNDrafter)
    d.mrope = False
    d.t32, d.pos = torch.zeros(1, dtype=torch.int32), torch.empty(16, dtype=torch.long)
    d.anchor, d.ridx, d.midx, d.conv_midx = (
        torch.zeros(1, dtype=torch.long) for _ in range(4)
    )
    d.arange = torch.arange(16)
    d.gdn_layers = [28, 29, 30]
    d.src_state = {m: torch.arange(24).view(3, 1, 2, 4) + 100 * m for m in d.gdn_layers}
    d.src_conv = {m: torch.arange(18).view(3, 2, 3) + 100 * m for m in d.gdn_layers}
    d.state = {m: torch.zeros(1, 1, 4, 2, dtype=torch.long) for m in d.gdn_layers}
    d.hist = {m: torch.zeros(1, 3, 2, dtype=torch.long) for m in d.gdn_layers}
    before = [t.clone() for t in (*d.src_state.values(), *d.src_conv.values())]
    seen = []

    def run(upper):
        d.gather()
        seen.append(
            (int(d.ridx), int(d.anchor), int(d.pos[0]), int(d.midx), int(d.conv_midx))
        )
        for m in d.gdn_layers:
            assert torch.equal(d.state[m], d.src_state[m][d.midx].transpose(-1, -2))
            assert torch.equal(d.hist[m], d.src_conv[m][d.conv_midx].transpose(-1, -2))
        d.out = torch.full((15,), upper)

    d.run = run
    args = (
        torch.tensor([82, 53]),
        torch.tensor([19, 27]),
        torch.tensor([4, 6]),
        torch.tensor([2, 1]),
        [82, 53],
        torch.empty(2, 15),
    )
    d.draft(*args, swap_recurrent=True)
    d.draft(*args)
    assert seen == [
        (4, 19, 82, 1, 2),
        (6, 27, 53, 2, 1),
        (4, 19, 82, 2, 2),
        (6, 27, 53, 1, 1),
    ]
    for old, new in zip(
        before, (*d.src_state.values(), *d.src_conv.values()), strict=True
    ):
        assert torch.equal(old, new)
    d.conv_midx = None
    with pytest.raises(ValueError, match="paired"):
        d.draft(*args, swap_recurrent=True)


def test_no_relative_claim_for_mismatch_or_no_verification(tmp_path):
    trace = tmp_path / "trace"
    trace.write_text('[0,"control",2,false]\n[0,"recurrent",2,true]\n')
    outputs = [
        {
            arm: [
                {
                    "output_ids": [1, i],
                    "finish": "stop",
                    "completion_tokens": 2,
                    "verify_ct": 1,
                }
            ]
            * 2
            for i, arm in enumerate(ARMS)
        }
    ]
    result = report(outputs, trace)
    assert result["matching_completions"] == 0 and result["al_change_pct"] is None
    trace.write_text("")
    for row in outputs[0].values():
        for r in row:
            r.update(output_ids=[1], completion_tokens=1, verify_ct=0)
    result = report(outputs, trace)
    assert result["no_overlap"] == [0] and result["arms"]["control"]["al"] is None
    assert result["al_change_pct"] is None


def test_no_estimate_without_actual_overlap(tmp_path):
    trace = tmp_path / "trace"
    results = [
        {
            arm: [
                {
                    "output_ids": [1, 2],
                    "finish": "length",
                    "completion_tokens": 2,
                    "verify_ct": 1 + i,
                }
            ]
            * 2
            for i, arm in enumerate(ARMS)
        }
    ]
    trace.write_text('[0,"control",2,false]\n[0,"recurrent",1,false]\n')
    assert report(results, trace)["al_change_pct"] is None
    with trace.open("a") as f:
        f.write('[0,"recurrent",2,true]\n')
    outcome = report(results, trace)
    assert outcome["al_change_pct"] == -50 and outcome["matching_completions"] == 2
    trace.write_text('[0,"control",2,true]\n')
    with pytest.raises(ValueError, match="Inconsistent"):
        report(results, trace)
