# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Train a local LinearSpec, DFlash or DSpark draft from labeled captures."""

import os
from pathlib import Path


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from linear_spec.speculators_ext.train import main

    main(default_arms=Path(__file__).resolve().parents[2] / "configs/e3/arms.json")
