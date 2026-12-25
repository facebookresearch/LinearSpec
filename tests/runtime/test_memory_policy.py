# Copyright (c) Meta Platforms, Inc. and affiliates.

"""CPU contracts for the launcher and SGLang worker lifecycle, without SGLang."""

import json
import logging
import sys
import weakref
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from linear_spec.runtime import memory_policy as policy
from linear_spec.runtime import prepare, serve, sglang_gdn

FLAG = "LINEAR_SPEC_MEMORY_EFFICIENT"


def test_launcher(tmp_path, monkeypatch):
    target, draft = tmp_path / "target", tmp_path / "draft"
    text = {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 24,
        "hidden_size": 2048,
        "vocab_size": 248320,
    }
    cfg = {
        "top_layers": [20, 21, 22, 23],
        "markov_pointer": True,
        "transformer_layer_config": text,
    }
    for folder, config in ((target, text), (draft, cfg)):
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config))
        save_file({"unused": torch.ones(1)}, folder / "model.safetensors")
    rank = tmp_path / "rank.safetensors"
    save_file({"token_rank": torch.arange(65536)}, rank)
    cli = [
        "--target",
        str(target),
        "--draft",
        str(draft),
        "--token-rank",
        str(rank),
        "--dry-run",
        "--method",
        "linearspec",
    ]
    monkeypatch.setenv(FLAG, "1")
    default_argv, default_env = serve.server_config(serve.parser().parse_args(cli))
    assert default_env[FLAG] == "0"
    args = serve.parser().parse_args([*cli, "--memory-efficient"])
    argv, env = serve.server_config(args)
    assert argv == default_argv and env == default_env | {FLAG: "1"}
    assert "dummy" in argv and "--memory-efficient" not in argv
    args.stub = tmp_path / "stub"
    prepare.prepare_stub(target, args.stub)
    assert serve.server_config(args)[1][FLAG] == "1"
    args.stub = target
    with pytest.raises(ValueError, match="dummy stub"):
        serve.server_config(args)
    for method in ("plain", "stock-dflash", "dspark", "dflash"):
        args.method = method
        with pytest.raises(ValueError, match="--memory-efficient"):
            serve.server_config(args)


def test_worker_opt_in(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setattr(policy, "version", lambda _: "0.5.22")
    assert not policy.enabled()
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("LINEAR_SPEC_METHOD", "dflash")
    with pytest.raises(ValueError, match="linearspec"):
        policy.enabled()
    monkeypatch.setenv("LINEAR_SPEC_METHOD", "linearspec")
    with pytest.raises(RuntimeError, match="0.5.21"):
        policy.enabled()
    monkeypatch.setenv(FLAG, "true")
    with pytest.raises(ValueError, match=FLAG):
        policy.enabled()


def _inputs(tied=False):
    embedding = nn.Parameter(torch.arange(128, dtype=torch.bfloat16).reshape(16, 8))
    head = embedding if tied else nn.Parameter(embedding.detach().neg())
    model = nn.Module()
    model.embed_tokens = nn.Embedding.from_pretrained(embedding.detach().clone())
    model.verifier_lm_head = nn.Module()
    model.verifier_lm_head.weight = (
        model.embed_tokens.weight
        if tied
        else nn.Parameter(head.detach().clone(), requires_grad=False)
    )
    drafter = NS(
        model=model,
        fast=NS(model=model, lm_w=model.verifier_lm_head.weight),
        graphs={},
        ptr_loop=None,
        batched=None,
        torch_head=False,
        attach=Mock(),
        capture=Mock(),
    )
    empty = {
        "memory_pool_config": None,
        "req_to_token_pool": None,
        "token_to_kv_pool_allocator": None,
    }
    runner = NS(
        **empty,
        model=NS(get_embed_and_head=lambda: (embedding, head)),
        model_config=NS(
            vocab_size=16, hidden_size=8, context_len=2048, quantization=None
        ),
        spec_algorithm=NS(is_dflash=lambda: True),
        spec_aux_config=NS(
            dflash_use_aux_hidden_state=False,
            dflash_target_layer_ids=None,
            dflash_draft_num_layers=1,
            dflash_draft_cell_size_per_token=512,
        ),
        is_draft_worker=False,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        startup_weight_load=None,
        lora_manager=None,
    )
    stub = NS(
        **empty,
        is_draft_worker=True,
        draft_load_format="dummy",
        model_config=NS(hf_config=NS(linear_spec_stub="dflash-dummy-v1")),
    )
    return drafter, runner, stub


@pytest.mark.parametrize("tied", [True, False])
def test_alias_preserves_roles_and_releases_old_references(tied):
    drafter, runner, _ = _inputs(tied)
    model = drafter.model
    target_emb, target_head = runner.model.get_embed_and_head()
    old = [weakref.ref(model.embed_tokens.weight), weakref.ref(drafter.fast.lm_w)]
    rows = torch.tensor([0, 4, 7])
    before = model.embed_tokens(rows) @ drafter.fast.lm_w.T
    assert policy._alias_vocab(drafter, runner) == target_emb.nbytes * (
        1 if tied else 2
    )
    assert all(ref() is None for ref in old)
    assert model.embed_tokens.weight.data_ptr() == target_emb.data_ptr()
    assert model.verifier_lm_head.weight is drafter.fast.lm_w
    assert drafter.fast.lm_w.data_ptr() == target_head.data_ptr()
    assert (model.embed_tokens.weight is drafter.fast.lm_w) == tied
    assert (
        not model.embed_tokens.weight.requires_grad
        and not drafter.fast.lm_w.requires_grad
    )
    assert target_emb.requires_grad and target_head.requires_grad
    assert torch.equal(model.embed_tokens(rows) @ drafter.fast.lm_w.T, before)


@pytest.mark.parametrize(
    "bad", ["shape", "dtype", "layout", "device", "signed-zero", "different", "missing"]
)
def test_bad_head_never_partially_aliases(bad):
    drafter, runner, _ = _inputs()
    target_emb, target_head = runner.model.get_embed_and_head()
    head = target_head.detach().clone()
    if bad == "shape":
        head = head[:-1]
    elif bad == "dtype":
        head = head.float()
    elif bad == "layout":
        head = head.T.contiguous().T
    elif bad == "device":
        head = head.to("meta")
    elif bad == "signed-zero":
        head[0, 0] = 0.0
        assert torch.equal(head, target_head)
    elif bad == "different":
        head[-1, -1] = 0.0
    else:
        head = None
    runner.model.get_embed_and_head = lambda: (target_emb, head)
    original = drafter.model.embed_tokens.weight
    with pytest.raises(ValueError, match="LM head"):
        policy._alias_vocab(drafter, runner)
    assert drafter.model.embed_tokens.weight is original
    assert drafter.fast.lm_w is drafter.model.verifier_lm_head.weight


class _Stock:
    def __init__(self, runner, stub):
        self.model_runner, self.draft_model_runner = runner, stub
        self.block_size, self.use_compact_draft_cache = 16, False
        self._need_mamba_verify_commit = False
        self._additional_graph_memory_usage = {"decode": 1.0}
        self._additional_graph_time_usage = {"decode": 2.0}
        self.calls = []

    def alloc_memory_pool(self, **kwargs):
        self.calls.append("pool")

    def init_attention_backends(self):
        self.calls.append("backend")

    def init_cuda_graphs(self):
        self.calls.append("graphs")


@pytest.fixture
def worker_factory(monkeypatch):
    """Run the actual LinearSpec subclass over a CPU double for DFlashWorkerV2."""
    monkeypatch.setenv("LINEAR_SPEC_METHOD", "linearspec")
    monkeypatch.setenv("LINEAR_SPEC_GDN_CKPT", "draft")
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(policy, "version", lambda _: "0.5.21+local")
    module = NS(
        mambaish_config=lambda cfg: cfg,
        Backend=NS(DISABLED="disabled"),
        get_exec=lambda: NS(graph=NS(cuda_graph_config=NS(decode=NS(backend="full")))),
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.speculative", NS(dflash_worker_v2=module)
    )

    def build(drafter, runner, stub):
        monkeypatch.setattr(sglang_gdn, "SGLangGDNDrafter", lambda *_: drafter)
        return sglang_gdn._make_worker_class(_Stock)(runner, stub)

    return build


def _allocate(worker):
    runner = worker.model_runner
    runner.memory_pool_config = object()
    runner.req_to_token_pool = object()
    runner.token_to_kv_pool_allocator = object()
    runner.token_to_kv_pool = object()
    worker.alloc_memory_pool(
        memory_pool_config=runner.memory_pool_config,
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
    )


@pytest.mark.parametrize("efficient", [False, True])
@pytest.mark.parametrize("torch_head", [False, True])
def test_worker_lifecycle(worker_factory, monkeypatch, caplog, efficient, torch_head):
    drafter, runner, stub = _inputs()
    drafter.torch_head = torch_head
    monkeypatch.setenv(FLAG, str(int(efficient)))
    caplog.set_level(logging.INFO, logger=policy.__name__)
    worker = worker_factory(drafter, runner, stub)
    aux = runner.spec_aux_config
    assert aux.dflash_draft_num_layers == (0 if efficient else 1)
    assert aux.dflash_draft_cell_size_per_token == (None if efficient else 512)
    # The same class must handle all four phases even if the environment changes.
    monkeypatch.setenv(FLAG, str(int(not efficient)))
    _allocate(worker)
    runner.attn_backend = NS(update_mamba_state_after_mtp_verify=Mock())
    worker.init_attention_backends()
    worker.init_cuda_graphs()
    drafter.attach.assert_called_once_with(runner)
    drafter.capture.assert_called_once_with(graphs=not torch_head)
    assert ("memory policy active" in caplog.text) == efficient
    if efficient:
        assert worker.calls == [] and worker._need_mamba_verify_commit
        assert worker.spec_v2_attn_backends == (runner.attn_backend,)
        assert worker._draft_model_runners() == ()
        assert worker.graph_memory_usage == {"decode": 1.0}
        assert worker.graph_time_usage == {"decode": 2.0}
        assert "vocab_alias_bytes=512" in caplog.text
        assert "stub_kv_pool=off" in caplog.text
    else:
        assert worker.calls == ["pool", "backend", "graphs"]
        assert (
            drafter.fast.lm_w.data_ptr()
            != runner.model.get_embed_and_head()[1].data_ptr()
        )


@pytest.mark.parametrize(
    "issue", ["pool", "tp", "overlap", "stub", "capture", "head", "aux"]
)
def test_reject_before_pool_budget_changes(worker_factory, issue):
    drafter, runner, stub = _inputs()
    if issue == "pool":
        runner.memory_pool_config = object()
    elif issue == "tp":
        runner.tp_size = 2
    elif issue == "overlap":
        runner.startup_weight_load = object()
    elif issue == "stub":
        stub.draft_load_format = "auto"
    elif issue == "capture":
        drafter.graphs[1024] = object()
    elif issue == "head":
        drafter.fast.lm_w = drafter.fast.lm_w.clone()
    else:
        runner.spec_aux_config.dflash_use_aux_hidden_state = True
    old = drafter.model.embed_tokens.weight
    with pytest.raises(RuntimeError):
        worker_factory(drafter, runner, stub)
    assert drafter.model.embed_tokens.weight is old
    assert runner.spec_aux_config.dflash_draft_num_layers == 1
    assert runner.spec_aux_config.dflash_draft_cell_size_per_token == 512


def test_missing_target_commit_stops_startup(worker_factory):
    worker = worker_factory(*_inputs())
    with pytest.raises(RuntimeError, match="target pool"):
        worker.alloc_memory_pool()
    _allocate(worker)
    worker.model_runner.attn_backend = object()
    with pytest.raises(RuntimeError, match="verify commit"):
        worker.init_attention_backends()
    with pytest.raises(RuntimeError, match="graph initialization"):
        worker.init_cuda_graphs()
    worker._ls.capture.assert_not_called()


@pytest.mark.parametrize("issue", ["stub", "alias"])
def test_recheck_before_capture(worker_factory, issue):
    drafter, runner, stub = _inputs()
    worker = worker_factory(drafter, runner, stub)
    _allocate(worker)
    runner.attn_backend = NS(update_mamba_state_after_mtp_verify=Mock())
    worker.init_attention_backends()
    if issue == "stub":
        stub.token_to_kv_pool = object()
    else:
        drafter.fast.lm_w = drafter.fast.lm_w.clone()
    with pytest.raises(RuntimeError, match="graph initialization|alias lost"):
        worker.init_cuda_graphs()
    drafter.attach.assert_not_called()


def test_memory_flag_does_not_bypass_hopper_gate(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: NS(major=9, minor=0, multi_processor_count=132),
    )
    with pytest.raises(ValueError, match="108 SMs"):
        serve.select_head("persistent")
