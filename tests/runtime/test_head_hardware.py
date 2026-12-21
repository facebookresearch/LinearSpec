# Copyright (c) Meta Platforms, Inc. and affiliates.

"""CPU checks for device selection, tile layouts and inline CUDA build contracts."""

import json
import os
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from linear_spec.runtime import hardware, serve, sglang_gdnb

A100 = NS(major=8, minor=0, multi_processor_count=108)
H100 = NS(
    major=9,
    minor=0,
    multi_processor_count=132,
    name="NVIDIA H100",
    total_memory=int(95.1 * 2**30),
)


@pytest.fixture
def hopper(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kw: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: H100)
    monkeypatch.setenv(hardware.SM90_OPT_IN, "1")


@pytest.mark.parametrize("width,depth", [(2048, 24), (2560, 32), (4096, 32)])
@pytest.mark.parametrize("mm", [False, True])
def test_launch_checks_target_before_importing_sglang(
    tmp_path, hopper, monkeypatch, capsys, width, depth, mm
):
    # Exercise the real CLI, including VLM text_config and the generated stub.
    # The directory name is deliberately unrelated to the target size.
    target, draft = tmp_path / "model", tmp_path / "draft"
    text = {
        "model_type": "qwen3_5_text",
        "hidden_size": width,
        "num_hidden_layers": depth,
        "vocab_size": 248320,
    }
    cfg = {
        "top_layers": list(range(depth - 4, depth)),
        "markov_pointer": True,
        "transformer_layer_config": {"hidden_size": width},
    }
    for directory, config in (
        (target, {"text_config": text} if mm else text),
        (draft, cfg),
    ):
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(config))
        save_file({"unused": torch.ones(1)}, directory / "model.safetensors")
    rank = tmp_path / "rank.safetensors"
    save_file({"token_rank": torch.arange(65536)}, rank)
    cli = [
        "serve",
        "--method",
        "linearspec",
        "--target",
        str(target),
        "--draft",
        str(draft),
        "--token-rank",
        str(rank),
    ]
    if mm:
        cli.append("--multimodal")

    for name in ("auto", "persistent", "torch"):
        with monkeypatch.context() as m:
            # Isolate main's process-wide mutations, not just the argv patch.
            m.setattr(os, "environ", os.environ.copy())
            m.setattr(sys, "argv", [*cli, "--head-backend", name])
            m.setattr(serve, "version", lambda _: "0.5.21")
            install, launch = Mock(), Mock()
            m.setattr(serve.overlay, "install", install)
            m.setattr(serve.runpy, "run_module", launch)
            if name == "persistent" and width != 2560:
                with pytest.raises(SystemExit) as exc:
                    serve.main()
                assert exc.value.code == 2
                error = capsys.readouterr().err
                assert (
                    "H100" in error
                    and "4B" in error
                    and "--head-backend torch" in error
                )
                install.assert_not_called()
                launch.assert_not_called()
            else:
                serve.main()
                expected = (
                    "persistent" if width == 2560 and name != "torch" else "torch"
                )
                assert os.environ["LINEAR_SPEC_HEAD_BACKEND"] == expected
                install.assert_called_once()
                launch.assert_called_once()


def test_hopper_never_assumes_a_missing_or_incompatible_target_is_4b(
    hopper, monkeypatch
):
    target = {"hidden_size": 2560, "num_hidden_layers": 32, "vocab_size": 248320}
    for other in (
        None,
        {},
        target | {"vocab_size": 65536},
        target | {"num_hidden_layers": 24},
    ):
        assert serve.select_head("auto", target=other) == "torch"
        with pytest.raises(ValueError, match="4B"):
            serve.select_head("persistent", target=other)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kw: False)
    with pytest.raises(ValueError, match="BF16"):
        serve.select_head("auto", target=target | {"hidden_size": 4096})


@pytest.mark.parametrize("width,depth", [(2048, 24), (2560, 32), (4096, 32)])
def test_hopper_opt_in_does_not_change_a100_or_unopted_hopper(
    hopper, monkeypatch, width, depth
):
    target = {"hidden_size": width, "num_hidden_layers": depth, "vocab_size": 248320}
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "get_device_properties", lambda _: A100)
        assert serve.select_head("auto", target=target) == "persistent"
        assert serve.select_head("persistent", target=target) == "persistent"
    monkeypatch.delenv(hardware.SM90_OPT_IN)
    assert serve.select_head("auto", target=target) == "torch"
    with pytest.raises(ValueError, match=hardware.SM90_OPT_IN):
        serve.select_head("persistent", target=target)


@pytest.mark.parametrize("mm", ["0", "1"])
def test_experimental_head_is_opt_in_in_both_launcher_and_worker(
    hopper, monkeypatch, mm
):
    monkeypatch.setenv("LINEAR_SPEC_MULTIMODAL", mm)
    monkeypatch.setenv("LINEAR_SPEC_MROPE", mm)
    monkeypatch.setenv("LINEAR_SPEC_BATCH_MAX", "2")
    monkeypatch.setattr(sglang_gdnb, "_check_model", lambda _: None)
    base = NS(batch_max=2, fast=NS(lm_w=NS(device=torch.device("cuda:0"))))
    assert sglang_gdnb.batch_limit(40960, "persistent") == 2
    target = {"hidden_size": 2560, "num_hidden_layers": 32, "vocab_size": 248320}
    assert serve.select_head("auto", target=target) == "persistent"
    assert serve.select_head("persistent", target=target) == "persistent"
    assert serve.select_head("torch") == "torch"
    sglang_gdnb.check_runner(base, NS())
    with pytest.raises(ValueError, match="A100"):
        serve._check_fused_device(allow_sm90=False)
    for flag in (None, "", "0", "true", "01", "1 "):
        if flag is None:
            monkeypatch.delenv(hardware.SM90_OPT_IN)
        else:
            monkeypatch.setenv(hardware.SM90_OPT_IN, flag)
        assert serve.select_head("auto") == "torch"
        with pytest.raises(ValueError, match=hardware.SM90_OPT_IN):
            serve.select_head("persistent")
        with pytest.raises(ValueError, match="132 SMs"):
            sglang_gdnb.check_runner(base, NS())
        assert hardware.fused_arch(A100) == 80


@pytest.mark.parametrize(
    "change",
    [
        {"minor": 1},
        {"major": 10},
        {"multi_processor_count": 14},
        {"multi_processor_count": 114},
        {"multi_processor_count": 144},
        {"name": "NVIDIA H200"},
        {"name": "NVIDIA H100 MIG 7g.96gb"},
        {"total_memory": 80 * 2**30},
        {"total_memory": 141 * 2**30},
    ],
)
def test_opt_in_is_not_a_generic_hopper_override(hopper, change):
    with pytest.raises(ValueError, match="H100"):
        hardware.fused_arch(NS(**(vars(H100) | change)))


def test_native_jit_and_arch_specific_caches(hopper, monkeypatch):
    pytest.importorskip("triton")
    from torch.utils import cpp_extension
    from linear_spec.runtime import fast_markov_ptr as ptr, sglang_gdnb_head as batch

    load = Mock(side_effect=lambda **kwargs: NS(**kwargs))
    monkeypatch.setattr(ptr, "load_inline", load)
    monkeypatch.setattr(cpp_extension, "load_inline", load)
    monkeypatch.setattr(ptr, "_MODULES", {})
    batch._build.cache_clear()
    try:
        for props, arch in ((A100, 80), (H100, 90), (A100, 80), (H100, 90)):
            monkeypatch.setattr(
                torch.cuda, "get_device_properties", lambda _, device=props: device
            )
            for mod in (ptr._module(0, 1, 1, 0, 0), batch._module()):
                assert f"sm{arch}_" in mod.name
                assert [f for f in mod.extra_cuda_cflags if "arch=" in f] == [
                    f"-gencode=arch=compute_{arch},code=sm_{arch}"
                ]
                assert (
                    f"-DLS_SMS={props.multi_processor_count}" in mod.extra_cuda_cflags
                )
        assert load.call_count == 4
        with pytest.raises(ValueError, match="current device"):
            batch._module(torch.device("cuda:1"))
        with pytest.raises(ValueError, match="4B"):
            ptr._module(0, 1, 1, 0, 0, kv_heads=2, hv=16)
        # Already compiled modules must not bypass the device policy.
        monkeypatch.delenv(hardware.SM90_OPT_IN)
        with pytest.raises(ValueError, match="EXPERIMENTAL"):
            ptr._module(0, 1, 1, 0, 0)
        with pytest.raises(ValueError, match="EXPERIMENTAL"):
            batch._module()
    finally:
        batch._build.cache_clear()


@pytest.mark.parametrize(
    "blocks,limit,cache,tmax,smem",
    [
        (108, 166912, (0, 0), 38, 166592),
        (132, 232448, (1, 1), 32, 206592),
        (132, 166912, (0, 1), 34, 165952),
    ],
)
def test_every_polling_block_has_work_and_fits(blocks, limit, cache, tmax, smem):
    pytest.importorskip("triton")
    from linear_spec.runtime.fast_markov_smem import FastMarkovSmemLoop

    loop = FastMarkovSmemLoop.__new__(FastMarkovSmemLoop)
    loop.w = NS(rows=8256, num_v_heads=32)
    loop.subset = torch.arange(65536)
    loop.ntiles = loop.subset.numel() // 16
    loop.blocks, loop.limit, loop.fmt = blocks, limit, "fp8"
    for variant in ((1, 1), (1, 0), (0, 1), (0, 0)):
        plan = loop._plan(*variant)
        if plan is not None:
            break
    assert variant == cache and plan is not None
    starts, max_tiles, shared = plan
    assert (max_tiles, shared) == (tmax, smem)
    assert starts.shape == (blocks + 1,)
    assert starts[0] == 0 and starts[-1] == loop.ntiles
    assert 1 <= starts.diff().min() <= starts.diff().max() <= max_tiles <= 64
    assert shared <= limit
    assert (blocks - 32) * 16 >= 256 + 128  # one warp per pointer GEMV row
    loop.limit = 48 * 1024
    assert loop._plan(0, 0) is None


def test_inline_launch_contract(hopper):
    pytest.importorskip("triton")
    from linear_spec.runtime import fast_markov_ptr as ptr, sglang_gdnb_head as batch

    # Source checks only: actual occupancy and graph replay require a GPU.
    src = ptr._ptr_source()
    assert "smem_loop_kernel<<<" not in src
    checks = (
        "nblocks == props.multiProcessorCount && props.cooperativeLaunch",
        "C10_CUDA_CHECK(cudaFuncSetAttribute(smem_loop_kernel",
        "C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, smem_loop_kernel",
        "cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, smem_loop_kernel, NT, (size_t)smem)",
        "active > 0 && nblocks <=",
        "C10_CUDA_CHECK(cudaLaunchCooperativeKernel(smem_loop_kernel",
        "C10_CUDA_KERNEL_LAUNCH_CHECK()",
    )
    positions = [src.index(check) for check in checks]
    assert positions == sorted(positions)
    src = batch._CUDA_SRC
    assert src.count("<<<") == src.count("C10_CUDA_KERNEL_LAUNCH_CHECK()") == 7
    assert "nscore == props.multiProcessorCount" in src
    assert "score_kernel<GG><<<(unsigned)nscore" in src
    assert "(int)nscore, bkeys" in src
    smem = NS(
        w=NS(w_tok=NS(device=torch.device("cuda:0"))),
        fmt="fp8",
        n=65536,
        vocab=248320,
        blocks=108,
    )
    with pytest.raises(ValueError, match="one block per SM"):
        batch.BatchedHeadLoop(smem, 2)
