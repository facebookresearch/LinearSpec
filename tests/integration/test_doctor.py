# Copyright (c) Meta Platforms, Inc. and affiliates.

from unittest.mock import patch

import pytest

from linear_spec import doctor


@pytest.mark.parametrize(
    "device,has_sglang,expected",
    [
        (None, False, "reference"),
        (doctor.Device((9, 0), 132, True), True, "reference"),
        (doctor.Device((8, 0), 14, True), True, "reference"),
        (doctor.Device((8, 0), 108, True), False, "reference"),
        (doctor.Device((8, 0), 108, True), True, "serve"),
    ],
)
def test_workflow_depends_on_device_and_environment(device, has_sglang, expected):
    with patch.object(
        doctor, "package_version", return_value="0.5.21" if has_sglang else None
    ):
        assert doctor.inspect_workflow("auto", device)["workflow"] == expected


def test_preflight_detects_old_or_missing_training_packages():
    versions = {
        "torch": "2.13.0+cu130",
        "numpy": "1.26.4",
        "Pillow": "10.0.0",
        "pydantic": "1.10",
    }
    with patch.object(doctor, "package_version", side_effect=versions.get):
        issues = doctor.inspect_workflow("vision", None)["issues"]
    assert "Missing datasets" in issues
    assert "numpy: expected >=2.0, found 1.26.4" in issues
    assert "Pillow: expected >=10.1, found 10.0.0" in issues
    assert "pydantic: expected >=2, found 1.10" in issues
    assert not any(issue.startswith("torch:") for issue in issues)


def test_environment_issues_are_actionable():
    versions = {"torch": "2.13.0+cu130", "transformers": "5.16.1", "sglang": "0.5.21"}
    with (
        patch.object(doctor, "package_version", side_effect=versions.get),
        patch.object(doctor.shutil, "which", return_value=None),
    ):
        result = doctor.inspect_workflow("serve", None)
    assert "Missing executable: nvcc" in result["issues"]
    assert "Missing sglang-kernel" in result["issues"]
    assert any("SM80" in issue for issue in result["issues"])
    assert any("transformers: expected 5.12.1" in issue for issue in result["issues"])
    assert not any(issue.startswith("torch:") for issue in result["issues"])
