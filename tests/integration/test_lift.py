# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Small, independent checks for the fitted entry projection."""

import pytest
import torch

from linear_spec.lift import capture_layers, feature_names, fit_lift, valid_anchors


@pytest.mark.parametrize("depth,first", [(24, 19), (32, 27)])
def test_layout(depth, first):
    assert capture_layers(depth) == list(range(first, first + 5))
    assert feature_names(depth) == [
        "emb",
        f"k{first}",
        f"v{first}",
        f"k{first + 4}",
        f"v{first + 4}",
        f"conv{first + 1}",
        f"conv{first + 2}",
        f"conv{first + 3}",
    ]


def test_anchors_do_not_cross_document_boundaries():
    assert valid_anchors(torch.tensor([1, 1, 0, 1, 1, 1]), 3).tolist() == [1, 3]
    assert not valid_anchors(torch.ones(16), 16).numel()
    assert valid_anchors(torch.ones(17), 16).tolist() == [1]


@pytest.mark.parametrize("width,rank", [(5, 3), (17, 2), (8, 8)])
def test_streaming_matches_dense_ridge_and_prediction_svd(width, rank):
    rng = torch.Generator().manual_seed(19)
    x = torch.randn((41, width), generator=rng, dtype=torch.float64)
    y = torch.randn((41, 4, 3), generator=rng, dtype=x.dtype)
    x[:18] += 5
    y[18:] -= 2
    out = fit_lift([(x[:18], y[:18]), (x[18:19], y[18:19]), (x[19:], y[19:])], rank)
    torch.testing.assert_close(out["mx"], x.mean(0))
    torch.testing.assert_close(out["sx"], x.std(0))
    torch.testing.assert_close(out["c"], y.mean(0))
    z = (x - x.mean(0)) / x.std(0)
    target = (y - y.mean(0)).flatten(1)
    gram = z.T @ z
    eye = torch.eye(width, dtype=x.dtype)
    solutions = [
        torch.linalg.solve(gram + penalty * gram.diagonal().mean() * eye, z.T @ block)
        for penalty, block in zip([0.01, 1.0], target.split([3, 9], dim=1), strict=True)
    ]
    prediction = z @ torch.cat(solutions, dim=1)
    u, s, vt = torch.linalg.svd(prediction, full_matrices=False)
    expected = (u[:, :rank] * s[:rank]) @ vt[:rank]
    torch.testing.assert_close(z @ out["E"] @ out["D"], expected)


def test_constant_column_and_too_little_data():
    rng = torch.Generator().manual_seed(1)
    x = torch.randn((14, 5), generator=rng)
    x[:, 2] = 7
    y = torch.randn((14, 2, 6), generator=rng)
    out = fit_lift([(x, y)], 2)
    assert all(torch.isfinite(v).all() for v in out.values())
    with pytest.raises(ValueError, match="valid anchors"):
        fit_lift([], 2)
    with pytest.raises(ValueError, match="Rank"):
        fit_lift([(x, y)], 6)
    with pytest.raises(ValueError, match="vary"):
        fit_lift([(torch.ones_like(x), y)], 2)
