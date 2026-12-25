# Copyright (c) Meta Platforms, Inc. and affiliates.

from unittest.mock import patch

import pytest

from linear_spec import doctor


A100 = doctor.Device((8, 0), 108, True)
SERVE = {
    "torch": "2.13.0+cu130",
    "numpy": "2.3.5",
    "packaging": "26.3",
    "safetensors": "0.8.0",
    "sglang": "0.5.21",
    "sglang-kernel": "0.4.7",
    "transformers": "5.12.1",
    "flashinfer-python": "0.6.18",
    "triton": "3.7.1",
    "ninja": "1.13.2",
    "cuda-tile": "1.6.0rc5",
}


@pytest.mark.parametrize(
    "gpu,has_sglang,workflow,device",
    [
        (None, False, "reference", "cpu"),
        (doctor.Device((7, 5), 40, False), True, "reference", "cpu"),
        (doctor.Device((9, 0), 132, True), True, "reference", "cuda"),
        (doctor.Device((8, 0), 14, True), True, "reference", "cuda"),
        (doctor.Device((8, 0), 108, False), True, "reference", "cpu"),
        (A100, False, "reference", "cuda"),
        (A100, True, "serve", "cuda"),
    ],
)
def test_workflow_depends_on_device_and_environment(gpu, has_sglang, workflow, device):
    versions = SERVE if has_sglang else {}
    result = doctor.inspect_workflow("auto", gpu, version_of=versions.get)
    assert result["workflow"] == workflow
    assert result["device"] == device
    if workflow == "reference":
        assert any(f"reference --device {device}" in hint for hint in result["hints"])
        assert "cuda-tile" not in result["packages"]


def test_h100_requires_opt_in_and_still_checks_the_exact_tile_pin(monkeypatch):
    card = doctor.Device((9, 0), 132, True, "NVIDIA H100", 102085492736)
    monkeypatch.delenv("LINEAR_SPEC_EXPERIMENTAL_SM90", raising=False)
    assert (
        doctor.inspect_workflow("auto", card, version_of=SERVE.get)["workflow"]
        == "reference"
    )
    monkeypatch.setenv("LINEAR_SPEC_EXPERIMENTAL_SM90", "1")
    with patch.object(doctor.shutil, "which", return_value="/bin/tool"):
        report = doctor.inspect_workflow("auto", card, version_of=SERVE.get)
        assert report["workflow"] == "serve" and not report["issues"]
        assert any(
            "SM90" in hint and "4B" in hint and "serve-torch" in hint
            for hint in report["hints"]
        )
        stable = {**SERVE, "cuda-tile": "1.6.0"}
        result = doctor.inspect_workflow("serve", card, version_of=stable.get)
        assert result["issues"] == ["cuda-tile: expected 1.6.0rc5, found 1.6.0"]
        for other in (
            card._replace(sms=114),
            card._replace(name="NVIDIA H200"),
            card._replace(total_memory=80 * 2**30),
        ):
            assert (
                doctor.inspect_workflow("serve", other, version_of=SERVE.get)["device"]
                is None
            )


def test_torch_head_still_requires_the_server_stack_and_bf16():
    gpu = doctor.Device((9, 0), 132, True)
    with patch.object(doctor.shutil, "which", return_value=None):
        result = doctor.inspect_workflow("serve-torch", gpu, version_of=SERVE.get)
    assert result["issues"] == []
    assert result["device"] == "cuda"
    result = doctor.inspect_workflow("serve-torch", None, version_of=SERVE.get)
    assert result["device"] is None
    assert any("BF16" in issue for issue in result["issues"])
    missing = {**SERVE, "cuda-tile": None}
    result = doctor.inspect_workflow("serve-torch", gpu, version_of=missing.get)
    assert "Missing cuda-tile" in result["issues"]


@pytest.mark.parametrize("tile", [None, "1.6.0", "1.6.0rc5"])
def test_serving_checks_exact_cuda_tile_wheel(tile):
    versions = {**SERVE, "cuda-tile": tile}
    with patch.object(doctor.shutil, "which", return_value="/bin/tool"):
        result = doctor.inspect_workflow("auto", A100, version_of=versions.get)
    assert result["workflow"] == "serve"
    assert result["packages"]["cuda-tile"] == tile
    if tile == "1.6.0rc5":
        assert result["issues"] == []
    else:
        assert len(result["issues"]) == 1
        assert "cuda-tile" in result["issues"][0]
        if tile:
            assert f"found {tile}" in result["issues"][0]
        assert any("cuda-tile==1.6.0rc5 wheel" in hint for hint in result["hints"])


@pytest.mark.parametrize("mode", ["train", "vision", "reference"])
def test_speculators_and_connectors_are_checked_together(mode):
    versions = {"speculators": "0.9.0.dev45", "hs-connectors": "0.8.1a45"}
    result = doctor.inspect_workflow(mode, None, version_of=versions.get)
    assert not any("speculators" in issue for issue in result["issues"])
    assert "cuda-tile" not in result["packages"]
    versions["hs-connectors"] = "0.9.0"
    result = doctor.inspect_workflow(mode, None, version_of=versions.get)
    assert any("found 0.9.0.dev45 + 0.9.0" in issue for issue in result["issues"])
    versions["speculators"] = "0.9.0"
    result = doctor.inspect_workflow(mode, None, version_of=versions.get)
    assert not any("speculators" in issue for issue in result["issues"])


def test_preflight_detects_old_or_missing_training_packages():
    versions = {
        "torch": "2.13.0+cu130",
        "numpy": "1.26.4",
        "Pillow": "10.0.0",
        "pydantic": "1.10",
    }
    issues = doctor.inspect_workflow("vision", None, version_of=versions.get)["issues"]
    assert "Missing datasets" in issues
    assert "numpy: expected >=2.0, found 1.26.4" in issues
    assert "Pillow: expected >=10.1, found 10.0.0" in issues
    assert "pydantic: expected >=2, found 1.10" in issues
    assert not any(issue.startswith("torch:") for issue in issues)


def test_environment_issues_are_actionable():
    versions = {"torch": "2.13.0+cu130", "transformers": "5.16.1", "sglang": "0.5.21"}
    with patch.object(doctor.shutil, "which", return_value=None):
        result = doctor.inspect_workflow("serve", None, version_of=versions.get)
    assert result["device"] is None
    assert "Missing executable: nvcc" in result["issues"]
    assert "Missing sglang-kernel" in result["issues"]
    assert any("SM80" in issue and "persistent" in issue for issue in result["issues"])
    assert any("transformers: expected 5.12.1" in issue for issue in result["issues"])
    assert not any(issue.startswith("torch:") for issue in result["issues"])
