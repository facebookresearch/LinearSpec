# Copyright (c) Meta Platforms, Inc. and affiliates.

"""LinearSpec and the DFlash/DSpark reproductions on Qwen3.5 text captures."""

from dataclasses import fields
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple

import torch
import torch.nn.functional as F
from pydantic import Field
from safetensors.torch import load_file, save_file
from speculators import SpeculatorModelConfig
from speculators.model import SpeculatorModel
from speculators.models.dflash import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dflash.utils import get_base_indices_for_anchored_blocks
from speculators.models.dspark.model_definitions import MarkovHead
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from ..models import pointer as pointer_lib, target_top
from ..target_model import checkpoint
from ..target_model.qwen35_gdn import GDNDims, GDNWeights
from ..target_model.state_recompute import AnchorBundle, anchor_bundle_fast
from .label_loss import compute_metrics_from_hidden, project_logits
from .markov import GDNMarkovHead


@SpeculatorModelConfig.register("linear_spec")
class LinearSpecConfig(DFlashSpeculatorConfig):
    """Configuration shared by the paper's three decoder families."""

    _auto_class: ClassVar[str | None] = None
    speculators_model_type: Literal["linear_spec"] = "linear_spec"
    architectures: list[str] = Field(default_factory=lambda: ["LinearSpecSpeculator"])
    gdn_layers: list[int] = Field(default_factory=list)
    state_layer_map: list[int] = Field(default_factory=list)
    target_gdn: dict[str, int] = Field(default_factory=dict)
    state_source: Literal["target"] = "target"
    decay_init: Literal["fla"] = "fla"
    gdn_init: Literal["target"] = "target"
    conv_history: Literal["target"] = "target"
    slot_embedding: bool = True
    fla_scan: bool = True
    top_layers: list[int] = Field(default_factory=list)
    top_init: Literal["target_ft"] = "target_ft"
    top_reinit: bool = False  # Table 5: randomize the readout, not the state writers.
    top_estimate: Literal["normed"] = "normed"
    top_lr_scale: float = 0.1
    freeze_top_kv: bool = True
    lag_heads: int = 4
    lag_topk: int = 8
    top_feature_at: list[int] = Field(default_factory=list)
    top_feature_rows: Literal["anchor"] = "anchor"
    top_feature_loss: float = 0.0
    top_lift_kv: list[int] = Field(default_factory=list)
    top_lift_conv: list[int] = Field(default_factory=list)
    top_lift_mode: Literal["replace"] = "replace"
    top_lift_rank: int = 0
    top_lift_init: str | None = None
    markov_head: Literal["none", "vanilla", "gdn"] = "none"
    markov_rank: int = 256
    markov_state_layer: int = 30
    markov_pointer: bool = False
    markov_pointer_layer: int = 31
    markov_pointer_width: int = 128


# Resolve inherited torch.dtype annotations for this late-registered subclass.
LinearSpecConfig.reload_schema()


class OfflineReads(NamedTuple):
    """One fixed anchor batch for evaluation only, never serialized or trained."""

    anchors: Tensor
    bundles: dict[int, AnchorBundle]
    pointer: bool
    window: int = 0
    context_rows: Tensor | None = None


class _Blocks(NamedTuple):
    hidden: Tensor
    indices: Tensor
    aligned: Tensor
    targets: Tensor
    low: Tensor | None
    boost: tuple[Tensor, Tensor] | None
    feature_loss: Tensor | None


def _cu_seqlens(document_ids: Tensor) -> list[int]:
    ids = document_ids.reshape(-1)
    change = torch.nonzero(ids[1:] != ids[:-1]).reshape(-1) + 1
    return [0, *change.tolist(), ids.numel()]


def _autocast_dtype(device: torch.device) -> torch.dtype | None:
    # The state reads are matmuls, which autocast casts to this dtype anyway.
    if torch.is_autocast_enabled(device.type):
        return torch.get_autocast_dtype(device.type)
    return None


def _anchor_gap(x: Tensor, want: Tensor, valid: Tensor) -> Tensor:
    cos = F.cosine_similarity(x.float(), want.float(), dim=-1)
    gap = 1.0 - cos
    return (gap * valid).sum() / valid.sum().clamp(min=1)


@torch.compiler.disable
def _checkpoint_attention(layer: nn.Module, *args: Any) -> Tensor:
    # Keep the original graph boundary without storing unused refinement state.
    # The attention layer selects its own compiled FlexAttention callable here.
    return activation_checkpoint(layer, *args, use_reentrant=False)


@SpeculatorModel.register("linear_spec")
class LinearSpecDraftModel(DFlashDraftModel):
    config_class: ClassVar[type[LinearSpecConfig]] = LinearSpecConfig

    def __init__(self, config: LinearSpecConfig) -> None:
        if config.sample_from_anchor or config.gdn_layers or config.state_layer_map:
            raise ValueError("Expected an anchor at slot zero and no extra GDN layers")
        if not Path(config.speculators_config.verifier.name_or_path).is_dir():
            raise ValueError("Provide a local verifier directory")
        super().__init__(config)
        if self.use_draft_vocab:
            raise ValueError("Expected the full verifier vocabulary")
        self._checkpoint_blocks = False
        self._paper_version: Literal["v2", "v3", "dspark-v3"] | None = None
        self._target_dims: dict[int, GDNDims] = {}
        self.top = nn.ModuleList()
        self.slot_embedding = None
        if config.top_layers:
            self._build_top(config)
        elif not self.layers or config.markov_pointer or config.top_reinit:
            raise ValueError("DFlash needs draft layers and has no inherited attention")
        elif config.markov_head == "gdn":
            # DFlash + GDN head uses just the last captured target state.
            text = target_top.text_config(
                config.speculators_config.verifier.name_or_path
            )
            layer = config.markov_state_layer
            if (
                layer not in self.target_layer_ids
                or layer != text.num_hidden_layers - 2
                or text.layer_types[layer] != "linear_attention"
            ):
                raise ValueError("DFlash + GDN head needs the last target GDN capture")
        self._build_top_lift(config)
        self.markov = self._build_markov(config)

    def _build_top(self, config: LinearSpecConfig) -> None:
        text = target_top.text_config(config.speculators_config.verifier.name_or_path)
        end = text.num_hidden_layers - 1
        expected = list(range(end - 3, end + 1))
        if (
            self.layers
            or config.top_layers != expected
            or config.top_lift_kv != [end - 4, end]
            or config.top_lift_conv != expected[:-1]
            or config.top_lift_rank <= 0
            or not config.freeze_top_kv
            or config.top_feature_at != expected[:1]
            or config.markov_head not in ("none", "gdn")
            or (config.markov_head == "gdn" and config.markov_state_layer != end - 1)
            or (
                config.markov_pointer
                and (config.markov_head != "gdn" or config.markov_pointer_layer != end)
            )
            or not set(expected).issubset(self.target_layer_ids)
            or text.layer_types[-4:] != ["linear_attention"] * 3 + ["full_attention"]
        ):
            raise ValueError(
                "Expected the final three GDN layers and one attention layer with a cache lift; a pointer requires the GDN head"
            )
        self.fc = self.hidden_norm = None
        # The lift replaces the base draft inputs. Keep the original frozen
        # parameters for checkpoint compatibility; neither participates in CE.
        self.norm.requires_grad_(False)
        if config.slot_embedding:
            self.slot_embedding = nn.Embedding(config.block_size, text.hidden_size)
            nn.init.zeros_(self.slot_embedding.weight)
            self.slot_embedding.requires_grad_(False)
        for _ in expected[:-1]:
            self.top.append(target_top.GDNContinuation(text))
        cont = target_top.AttentionContinuation(
            text, end, lag_heads=config.lag_heads, lag_topk=config.lag_topk
        )
        self.top.append(cont)
        attn = cont.layer.self_attn
        for mod in (attn.k_proj, attn.v_proj, attn.k_norm, cont.layer.input_layernorm):
            mod.requires_grad_(False)

    def _readout_parameters(self):
        """Table 5 reset order: (layer, parameter, first rows or all, init)."""
        for m, mod in zip(self.config.top_layers, self.top):
            layer = mod.layer
            if isinstance(mod, target_top.GDNContinuation):
                mix = layer.mixer
                q = mix.spec.num_k_heads * mix.spec.head_k_dim
                # Keep K/V and the gates that wrote the inherited memory.
                yield m, mix.in_proj_qkv.weight, q, "normal"
                yield m, mix.conv1d, q, "conv"
                yield m, mix.in_proj_z.weight, None, "normal"
                yield m, mix.norm, None, "ones"
                yield m, mix.out_proj.weight, None, "normal"
                yield m, layer.post_attention_layernorm.weight, None, "ones"
                mlp = layer
            else:
                attn = layer.self_attn
                # Qwen3.5 uses (1 + weight) for these two norms.
                yield m, attn.q_norm.weight, None, "zeros"
                yield m, layer.post_attention_layernorm.weight, None, "zeros"
                yield m, attn.q_proj.weight, None, "normal"
                yield m, attn.o_proj.weight, None, "normal"
                mlp = layer.mlp
            for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                yield m, proj.weight, None, "normal"

    @torch.no_grad()
    def _reset_readout(self, std: float) -> None:
        # Independent CPU streams preserve the other modules' initialization.
        generators = {
            m: torch.Generator().manual_seed(20261113 + m)
            for m in self.config.top_layers
        }
        for m, param, rows, init in self._readout_parameters():
            dest = param if rows is None else param[:rows]
            if init == "ones":
                dest.fill_(1)
            elif init == "zeros":
                dest.zero_()
            else:
                x = torch.randn(
                    dest.shape,
                    generator=generators[m],
                    device="cpu",
                    dtype=torch.float32,
                )
                dest.copy_(x / dest.shape[-1] ** 0.5 if init == "conv" else x * std)

    def _low_lr_parameters(self) -> list[tuple[str, nn.Parameter]]:
        # As in the experiment, partially reset tensors use full LR as a unit.
        reset = (
            {p for _, p, _, _ in self._readout_parameters()}
            if self.config.top_reinit
            else set()
        )
        return [
            (n, p)
            for n, p in self.named_parameters()
            if p.requires_grad
            and n.startswith("top.")
            and ".lag_" not in n
            and p not in reset
        ]

    def enable_paper_training(self) -> str:
        """Opt in before checkpointing and DDP, without changing checkpoint keys."""
        from .paper_loss import paper_version

        version = paper_version(self.config)
        if not self.top or version is None:
            raise ValueError(
                "Paper training needs a supported 2B, 4B or 9B LinearSpec recipe"
            )
        return self._enable_compiled_training(version)

    def enable_dspark_training(self) -> str:
        """Opt in to the paper's DSpark V3 path before checkpointing and DDP."""
        from .dspark_loss import is_dspark_recipe

        if not is_dspark_recipe(self.config) or not isinstance(self.markov, MarkovHead):
            raise ValueError("Expected a supported 2B, 4B or 9B DSpark recipe")
        return self._enable_compiled_training("dspark-v3")

    def _enable_compiled_training(
        self, version: Literal["v2", "v3", "dspark-v3"]
    ) -> str:
        if self._paper_version is not None:
            return self._paper_version
        if (
            not self.verifier_lm_head.weight.is_cuda
            or not torch.cuda.is_bf16_supported(including_emulation=False)
        ):
            raise ValueError("Move the model to a native BF16 CUDA device first")
        if self._checkpoint_blocks:
            raise ValueError(
                "Select the training backend before enabling gradient checkpointing"
            )
        self._paper_version = version
        if self.top:
            self._compiled_anchor_gap = torch.compile(_anchor_gap)
        self._set_block_checkpointing(False)
        # The research code compiles the training forward, not the evaluation
        # backbone or the DDP wrapper. Compile only this instance on opt-in.
        self.forward = torch.compile(self.forward)
        return version

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        if self._paper_version is not None and not self._checkpoint_blocks:
            # The base hook marks the frozen embedding output as requiring a
            # gradient, which also determines the compiled lift graph boundary.
            super().gradient_checkpointing_enable(gradient_checkpointing_kwargs)
        self._set_block_checkpointing(True)

    def gradient_checkpointing_disable(self) -> None:
        if self._paper_version is not None and self._checkpoint_blocks:
            super().gradient_checkpointing_disable()
            if getattr(self, "_require_grads_hook", None) is not None:
                self.disable_input_require_grads()
        self._set_block_checkpointing(False)

    def _set_block_checkpointing(self, on: bool) -> None:
        self._checkpoint_blocks = on
        if self._paper_version is not None:
            for mod in self.modules():
                if isinstance(mod, target_top.AttentionContinuation):
                    mod.compiled_attention = on

    def _block(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """``fn(*args, **kwargs)``, recomputed in backward when checkpointing."""
        if self._checkpoint_blocks and self.training and torch.is_grad_enabled():
            if self._paper_version is not None and isinstance(
                fn, target_top.AttentionContinuation
            ):
                return _checkpoint_attention(fn, *args)
            return activation_checkpoint(fn, *args, use_reentrant=False, **kwargs)
        return fn(*args, **kwargs)

    def _build_markov(self, config: LinearSpecConfig) -> nn.Module | None:
        """The Markov head (``markov_head``), biasing the logits the drafter
        produces: over the verifier's vocabulary with top layers."""
        if config.markov_head == "none":
            return None
        vocab = self.verifier_vocab_size if config.top_layers else self.draft_vocab_size
        hidden = config.transformer_layer_config.hidden_size
        if config.markov_head == "vanilla":
            return MarkovHead(
                verifier_vocab_size=self.verifier_vocab_size,
                draft_vocab_size=vocab,
                markov_rank=config.markov_rank,
                hidden_size=hidden,
                head_type=config.markov_head,
            )
        t = config.target_gdn
        pointer_kv = None
        if config.markov_pointer:
            if self.verifier_vocab_size > 1 << pointer_lib.VOCAB_BITS:
                raise ValueError("markov_pointer packs token ids into 18 bits")
            top = self.top[config.top_layers.index(config.markov_pointer_layer)]
            if not isinstance(top, target_top.AttentionContinuation):
                raise ValueError(
                    f"markov_pointer_layer {config.markov_pointer_layer} is not an "
                    "attention layer"
                )
            attn = top.layer.self_attn
            pointer_kv = (attn.config.num_key_value_heads, attn.head_dim)
        head = GDNMarkovHead(
            vocab_in=self.verifier_vocab_size,
            vocab_out=vocab,
            hidden=hidden,
            rank=config.markov_rank,
            num_k_heads=int(t["num_k_heads"]),
            num_v_heads=int(t["num_v_heads"]),
            head_k_dim=int(t["head_k_dim"]),
            head_v_dim=int(t["head_v_dim"]),
            eps=config.transformer_layer_config.rms_norm_eps,
            pointer_kv=pointer_kv,
            pointer_width=config.markov_pointer_width,
        )
        return head

    def _top_lift_features(self) -> list[tuple[str, int]]:
        """``(name, width)`` of the all-row lift's inputs, in order."""
        config = self.config
        out = [("emb", config.transformer_layer_config.hidden_size)]
        for m in config.top_lift_kv:
            if m in config.top_layers:
                attn = self.top[config.top_layers.index(m)].layer.self_attn
                kv = attn.config.num_key_value_heads * attn.head_dim
            else:
                kv = self.top_lift_paths[str(m)].width
            out += [(f"k{m}", kv), (f"v{m}", kv)]
        t = config.target_gdn
        conv = int(
            2 * t["num_k_heads"] * t["head_k_dim"] + t["num_v_heads"] * t["head_v_dim"]
        )
        out += [(f"conv{m}", conv) for m in config.top_lift_conv]
        return out

    def _build_top_lift(self, config: LinearSpecConfig) -> None:
        """The all-row lift's encoder E and decoder D (bias c), from
        ``top_lift_init`` or with D = 0, c = 0."""
        self.top_lift_enc: nn.Linear | None = None
        self.top_lift_dec: nn.Linear | None = None
        self.top_lift_paths: nn.ModuleDict | None = None
        if config.top_lift_rank <= 0:
            if config.top_lift_kv or config.top_lift_conv or config.top_lift_init:
                raise ValueError("the top lift's options need top_lift_rank > 0")
            return
        if not config.top_layers:
            raise ValueError("top_lift_rank needs top_layers")
        attention = {
            m
            for m, mod in zip(config.top_layers, self.top)
            if isinstance(mod, target_top.AttentionContinuation)
        }
        below = [m for m in config.top_lift_kv if m not in config.top_layers]
        if not set(config.top_lift_kv) - set(below) <= attention:
            raise ValueError(
                f"top_lift_kv must be top attention layers {sorted(attention)}"
            )
        if set(config.top_lift_kv) - set(below) and not config.freeze_top_kv:
            raise ValueError(
                "top_lift_kv reads the copies' K/V path: needs freeze_top_kv"
            )
        if below:
            if not set(below) <= set(config.aux_hidden_state_layer_ids or []):
                raise ValueError(
                    f"top_lift_kv layers {below} outside the top must be captured"
                )
            text = target_top.text_config(
                config.speculators_config.verifier.name_or_path
            )
            if any(text.layer_types[m] != "full_attention" for m in below):
                raise ValueError(f"top_lift_kv layers {below} must be attention layers")
            self.top_lift_paths = nn.ModuleDict(
                {str(m): target_top.KVPath(text, m) for m in below}
            )
        if not set(config.top_lift_conv) <= set(
            config.aux_hidden_state_layer_ids or []
        ):
            raise ValueError("top_lift_conv layers must be captured")
        feats = self._top_lift_features()
        hidden, rows = config.transformer_layer_config.hidden_size, config.block_size
        d = sum(w for _, w in feats)
        self.top_lift_enc = nn.Linear(d, config.top_lift_rank, bias=False)
        self.top_lift_dec = nn.Linear(config.top_lift_rank, rows * hidden, bias=True)
        nn.init.zeros_(self.top_lift_dec.weight)
        nn.init.zeros_(self.top_lift_dec.bias)
        self.register_buffer("top_lift_mx", torch.zeros(d))
        self.register_buffer("top_lift_sx", torch.ones(d))
        if config.top_lift_init is None:
            return
        path = config.top_lift_init
        init = torch.load(path, map_location="cpu", weights_only=True)
        if list(init["features"]) != [n for n, _ in feats]:
            raise ValueError(f"top_lift_init features {init['features']} != {feats}")
        if not (torch.isfinite(init["sx"]) & (init["sx"] > 0)).all():
            raise ValueError("Lift standard deviations must be finite and positive")
        expected = {
            "E": (d, config.top_lift_rank),
            "D": (config.top_lift_rank, rows * hidden),
            "mx": (d,),
            "sx": (d,),
        }
        for key, shape in expected.items():
            if init[key].shape != shape:
                raise ValueError(f"Lift {key} must have shape {shape}")
        with torch.no_grad():
            self.top_lift_enc.weight.copy_(init["E"].float().T)
            self.top_lift_dec.weight.copy_(init["D"].float().T)
            self.top_lift_dec.bias.copy_(init["c"].float().reshape(-1))
            self.top_lift_mx.copy_(init["mx"].float())
            self.top_lift_sx.copy_(init["sx"].float())

    def _top_lift_rows(
        self,
        hidden_states: Tensor,
        input_ids: Tensor,
        document_ids: Tensor,
        anchors: Tensor,
        bundles: dict[int, AnchorBundle],
    ) -> Tensor:
        """``[N, C, hidden]``: c_j + D_j (E (z - mx) / sx) for every block (z's
        cache rows zero where a - 1 is in another document; the conv rows are zero
        there already)."""
        assert self.top_lift_enc is not None and self.top_lift_dec is not None
        n = anchors.shape[0]
        docs = document_ids[0]
        prev = (anchors - 1).clamp(min=0)
        same = ((anchors > 0) & (docs[prev] == docs[anchors]))[:, None]
        parts = [self.embed_tokens(input_ids[0, anchors]).float()]
        for m in self.config.top_lift_kv:
            rows = self._captured(hidden_states, m)[prev]
            if m in self.config.top_layers:
                cont = self.top[self.config.top_layers.index(m)]
                attn = cont.layer.self_attn
                h = cont.layer.input_layernorm(rows)
                k = attn.k_norm(attn.k_proj(h).view(n, -1, attn.head_dim)).reshape(
                    n, -1
                )
                v = attn.v_proj(h)
            else:
                assert self.top_lift_paths is not None
                k, v = self.top_lift_paths[str(m)](rows)
            parts += [k.float() * same, v.float() * same]
        parts += [
            bundles[m].conv_history[:, -1].float() for m in self.config.top_lift_conv
        ]
        z = (torch.cat(parts, -1) - self.top_lift_mx.float()) / self.top_lift_sx.float()
        z = z.to(self.top_lift_enc.weight.dtype)
        return self.top_lift_dec(self.top_lift_enc(z)).view(n, self.block_size, -1)

    def _state_layers(self) -> list[int]:
        if not self.top and self.config.markov_head == "gdn":
            return [self.config.markov_state_layer]
        return self.config.top_lift_conv

    def set_target_gdn(self, layer: int, w: GDNWeights) -> None:
        """Frozen target GDN weights for the recompute (not saved with the draft)."""
        for f in fields(w):
            if f.name != "dims":
                self.register_buffer(
                    f"target_gdn_{layer}_{f.name}",
                    getattr(w, f.name).float(),
                    persistent=False,
                )
        self._target_dims[layer] = w.dims

    def target_gdn(self, layer: int) -> GDNWeights:
        names = [f.name for f in fields(GDNWeights) if f.name != "dims"]
        return GDNWeights(
            dims=self._target_dims[layer],
            **{n: getattr(self, f"target_gdn_{layer}_{n}") for n in names},
        )

    @torch.no_grad()
    def load_verifier_weights(self, *, restoring: bool = False) -> None:
        """Initialize fresh layers from a local verifier before applying a draft."""
        path = self.config.speculators_config.verifier.name_or_path
        files = checkpoint.weight_map(path)
        emb, norm, head = checkpoint.verifier_keys(path, files)
        tensors = checkpoint.load_tensors(path, {emb, norm, head}, files)
        self.embed_tokens.weight.copy_(tensors[emb])
        self.verifier_norm.weight.copy_(tensors[norm])
        self.verifier_lm_head.weight.copy_(tensors[head])
        self.lm_head.weight = self.verifier_lm_head.weight
        del tensors
        for layer in self._state_layers():
            self.set_target_gdn(layer, checkpoint.load_gdn_weights(path, layer))
        for m, mod in zip(self.config.top_layers, self.top):
            mod.load_target(path, m)
        if self.config.top_reinit and not restoring:
            self._reset_readout(target_top.text_config(path).initializer_range)
        if self.top_lift_paths is not None:
            for m, kv_path in self.top_lift_paths.items():
                kv_path.load_target(path, int(m))

    def _draft_state(self) -> dict[str, Tensor]:
        # Only the verifier's embedding, output norm/head and recomputed
        # target states are reloaded externally. Keep the complete draft.
        return {
            name: value
            for name, value in self.state_dict().items()
            if not name.startswith(
                ("embed_tokens.", "verifier_lm_head.", "lm_head.", "verifier_norm.")
            )
        }

    def save_draft(self, directory: str | Path) -> None:
        """Write a local draft. Do not require the calibration file on reload."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        config = self.config.model_copy(deep=True)
        config.top_lift_init = None
        config.save_pretrained(str(directory))
        save_file(
            self._draft_state(),
            str(directory / "model.safetensors"),
            metadata={"format": "pt"},
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *,
        verifier: str | None = None,
        config: LinearSpecConfig | None = None,
        local_files_only: bool = True,
    ):
        """Restore a local training checkpoint and its frozen verifier tensors."""
        directory = Path(pretrained_model_name_or_path).resolve(strict=True)
        if config is None:
            config = cls.config_class.from_pretrained(
                str(directory), local_files_only=True
            )
        if verifier is not None:
            config.speculators_config.verifier.name_or_path = str(
                Path(verifier).resolve(strict=True)
            )
        config.top_lift_init = None
        model = cls(config)
        model.load_verifier_weights(restoring=True)
        saved = load_file(str(directory / "model.safetensors"))
        mismatch = saved.keys() ^ model._draft_state().keys()
        if mismatch:
            raise ValueError(f"Draft checkpoint keys differ: {sorted(mismatch)}")
        model.load_state_dict(saved, strict=False)
        return model.eval()

    @torch.compiler.disable
    @torch.no_grad()
    def target_bundles(
        self,
        hidden_states: Tensor,
        document_ids: Tensor,
        anchors: Tensor,
        state_dtype: torch.dtype | None = None,
    ) -> dict[int, AnchorBundle]:
        """Per-anchor target states and conv history of every mapped layer (fp32;
        states cast to ``state_dtype`` layer by layer when given)."""
        hidden = self.config.transformer_layer_config.hidden_size
        cu = _cu_seqlens(document_ids)
        scan_fn = states_fn = None
        if self.config.fla_scan and hidden_states.is_cuda:
            from ..target_model.anchor_states import (  # noqa: PLC0415 (GPU-only dependency)
                anchor_states,
            )
            from ..target_model.fla_scan import (  # noqa: PLC0415 (GPU-only dependency)
                fla_chunk_scan,
            )

            scan_fn, states_fn = fla_chunk_scan, anchor_states
        out = {}
        for layer in self._state_layers():
            slot = self.target_layer_ids.index(layer)
            x = hidden_states[0, :, slot * hidden : (slot + 1) * hidden].float()
            out[layer] = anchor_bundle_fast(
                self.target_gdn(layer),
                x,
                cu,
                anchors,
                scan_fn=scan_fn,
                state_dtype=state_dtype,
                states_fn=states_fn,
            )
        return out

    def _captured(self, hidden_states: Tensor, layer: int) -> Tensor:
        """The captured input of target layer ``layer`` at every row ``[T, hidden]``."""
        width = self.config.transformer_layer_config.hidden_size
        slot = self.target_layer_ids.index(layer)
        return hidden_states[0, :, slot * width : (slot + 1) * width]

    def _pointer_inputs(
        self,
        h: Tensor,
        input_ids: Tensor,
        block_indices: Tensor,
        hidden_states: Tensor,
        document_ids: Tensor,
    ) -> pointer_lib.PointerInputs:
        """The head pointer's teacher-forced inputs for the blocks (slot hidden
        states ``h [N, C, H]``): the successors (``models.pointer.slot_pointers``),
        the values there of the top attention layer ``markov_pointer_layer`` (the
        KV rows it reads; zero for a successor in the block), the slot features
        and the successors' base logits."""
        block = self.block_size
        n = block_indices.numel() // block
        anchors = block_indices.view(n, block)[:, 0]
        ids = input_ids[0]
        found, successor, features = pointer_lib.slot_pointers(
            ids, document_ids[0], anchors, block
        )
        succ_ids = torch.where(found, ids[successor], 0)
        layer = self.config.markov_pointer_layer
        attn = self.top[self.config.top_layers.index(layer)]
        assert isinstance(attn, target_top.AttentionContinuation)
        head = self.verifier_lm_head if self.config.top_layers else self.lm_head
        with torch.no_grad():
            rows = self._captured(hidden_states, layer)[successor.reshape(-1)]
            values = attn.context_values(rows.to(h.dtype))
            values = values.view(n, block, *values.shape[1:])
            in_context = features[..., pointer_lib.IN_CONTEXT] > 0
            values = values * in_context[..., None, None].to(values.dtype)
            succ_rows = head.weight[succ_ids].to(h.dtype)
            base = torch.einsum("ncd,ncd->nc", h, succ_rows).float()
        features = torch.cat([features, (base * found)[..., None] / 16], dim=-1)
        return pointer_lib.PointerInputs(succ_ids, found, values, features)

    @torch.compiler.disable
    def _paper_feature_gap(self, hidden_states, idx, x, valid):
        # Give the cosine reduction its own graph, as in the original training
        # forward. Fusing it with the lift can change BF16 decoder gradients.
        want = self._captured(hidden_states, self.config.top_layers[0])[idx]
        return self._compiled_anchor_gap(x, want, valid)

    def _run_top(
        self,
        hidden_states,
        input_ids,
        anchors,
        document_ids,
        bundles,
        positions,
        block_positions,
        anchor_valid=None,
        reads: OfflineReads | None = None,
    ):
        x = self._top_lift_rows(
            hidden_states, input_ids, document_ids, anchors, bundles
        )
        # Preserve the embedding stream's residual precision under autocast.
        x = x.to(self.embed_tokens.weight.dtype)
        if self._paper_version is not None:
            # Preserve the research reduction over the full block. Only the
            # anchor column contributes, but reducing a slice changes rounding.
            block = self.block_size
            pos = anchors[:, None] + torch.arange(block, device=x.device)
            total = input_ids.shape[1]
            idx = pos.clamp(max=total - 1)
            docs = document_ids[0]
            valid = (pos < total) & (docs[idx] == docs[anchors][:, None])
            valid = valid & (torch.arange(block, device=x.device) == 0)
            if anchor_valid is not None:
                valid = valid & anchor_valid[:, None]
            feature = self._paper_feature_gap(hidden_states, idx, x, valid)
        else:
            reference = self._captured(hidden_states, self.config.top_layers[0])
            feature = 1.0 - F.cosine_similarity(
                x[:, 0].float(), reference[anchors].float(), dim=-1
            )
        for layer, mod in zip(self.config.top_layers, self.top):
            if isinstance(mod, target_top.GDNContinuation):
                b = bundles[layer]
                x = self._block(mod, x, b.states, b.conv_history)
            else:
                args = (
                    x,
                    self._captured(hidden_states, layer).to(x.dtype),
                    anchors,
                    document_ids[0],
                    positions[0],
                    block_positions.view(-1, self.block_size),
                )
                if reads is None:
                    x = self._block(mod, *args)
                else:
                    x = mod(
                        *args, read_window=reads.window, context_rows=reads.context_rows
                    )
        # Row j predicts the token after j. Slot zero is the known anchor.
        shifted = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        return self.verifier_norm(shifted.flatten(0, 1)[None]), feature

    def _run_dflash(
        self, hidden_states, input_ids, anchors, masks, positions, block_positions
    ):
        masked = torch.full(
            (anchors.numel(), self.block_size),
            self.mask_token_id,
            device=input_ids.device,
            dtype=torch.long,
        )
        masked[:, 0] = input_ids[0, anchors]
        x = self.embed_tokens(masked.view(1, -1))
        context = self.hidden_norm(self.fc(hidden_states))
        pos = torch.cat((positions, block_positions[None]), dim=1)
        rotary = self.rotary_emb(hidden_states, pos)
        for i, layer in enumerate(self.layers):
            x = self._block(
                layer,
                hidden_states=x,
                target_hidden=context,
                attention_mask=masks[int(i in self.sliding_window_indices)],
                position_ids=pos,
                use_cache=False,
                position_embeddings=rotary,
            )
        return self.norm(x)

    def _markov_factors(
        self,
        hidden,
        input_ids,
        indices,
        bundles,
        hidden_states,
        document_ids,
        *,
        use_pointer=True,
    ):
        if self.markov is None:
            return None, None
        tokens = input_ids[0, indices].view(-1, self.block_size)
        prev = torch.cat([tokens[:, :1], tokens[:, :-1]], dim=1)
        if isinstance(self.markov, MarkovHead):
            return self.markov.prev_embeddings(prev).flatten(0, 1)[None], None
        h = hidden.view(len(tokens), self.block_size, -1)
        state = bundles[self.config.markov_state_layer].states
        if not use_pointer or self.markov.pointer is None or self.markov.pointer.closed:
            # Bypass both the value correction and the exact-token logit boost.
            low = self._block(self.markov.low_rank, prev, h, state)
            return low.flatten(0, 1)[None], None
        pointer = self._pointer_inputs(
            h, input_ids, indices, hidden_states, document_ids
        )
        low, boost = self._block(self.markov.low_rank, prev, h, state, pointer=pointer)
        return low.flatten(0, 1)[None], (
            pointer.ids.reshape(1, -1),
            boost.reshape(1, -1),
        )

    def _markov_low_head(self):
        if self.markov is None:
            return None
        if isinstance(self.markov, MarkovHead):
            return self.markov.markov_w2
        return self.markov.bias

    def _blocks(
        self,
        hidden_states,
        input_ids,
        loss_mask,
        verifier_last_hidden_states,
        document_ids,
        position_ids,
        target_ids,
        max_anchors,
        reads: OfflineReads | None = None,
    ) -> _Blocks:
        total = input_ids.shape[1]
        width = self.config.transformer_layer_config.hidden_size
        if hidden_states.shape != (1, total, len(self.target_layer_ids) * width):
            raise ValueError(
                "Expected one sequence of concatenated captured layer inputs"
            )
        if total <= self.block_size or max_anchors <= 0:
            raise ValueError(
                "Need a full block, at least one following token and a positive anchor count"
            )
        if position_ids is not None and position_ids.shape not in (
            (1, total),
            (1, 3, total),
        ):
            raise ValueError("Expected text [1, T] or multimodal [1, 3, T] positions")
        # DFlash and DSpark use physical text positions even for image prompts.
        # LinearSpec rotates the context with all three axes. Answer slots are
        # text: each starts at the anchor's shared rotary coordinate. Never use
        # these coordinates to index the stored tokens or target states.
        if position_ids is None or (not self.top and position_ids.ndim == 3):
            position_ids = torch.arange(total, device=input_ids.device)[None]
        if reads is None:
            full, sliding, anchors, valid = self._build_attention_mask(
                loss_mask, max_anchors, document_ids, input_ids.device
            )
            if (
                self._paper_version == "dspark-v3"
                and self._attn_impl == "simple_flex_attention"
                and anchors.numel() * self.block_size < 128
            ):
                from .dspark_loss import pad_short_queries

                full, sliding, anchors, valid = pad_short_queries(
                    self, document_ids, anchors, valid
                )
        else:
            if self.training or not self.top:
                raise ValueError(
                    "Offline reads require an inherited draft in eval mode"
                )
            if reads.pointer and not self.config.markov_pointer:
                raise ValueError("Cannot enable a pointer missing from the checkpoint")
            anchors = reads.anchors
            valid = torch.ones_like(anchors, dtype=torch.bool)
        if self._paper_version == "dspark-v3":
            # The embedding hook breaks the compiled graph. Keep rotary coordinates,
            # decoder and Markov lookup together after that break, as in training.
            # Moving the decoder to _run_dflash changes compiled BF16 rounding.
            # The base model already checkpoints the six decoder layers.
            n, block = anchors.numel(), self.block_size
            token_ids = torch.full(
                (1, n * block),
                self.mask_token_id,
                device=input_ids.device,
                dtype=torch.long,
            )
            token_ids[:, ::block] = input_ids[:, anchors]
            x = self.embed_tokens(token_ids)
            context = self.hidden_norm(self.fc(hidden_states))
            block_positions = get_base_indices_for_anchored_blocks(
                position_ids[0, anchors], block
            )
            pos = torch.cat([position_ids, block_positions.unsqueeze(0)], dim=1)
            rotary = self.rotary_emb(hidden_states, pos)
            indices = get_base_indices_for_anchored_blocks(anchors, block)
            previous = (indices - 1) % total
            if target_ids is not None:
                targets = target_ids[:, previous].long()
            elif verifier_last_hidden_states is not None:
                from .dspark_loss import verifier_argmax

                targets = verifier_argmax(
                    verifier_last_hidden_states,
                    previous,
                    self.verifier_norm,
                    self.verifier_lm_head,
                )
            else:
                raise ValueError("Missing target labels")
            for i, layer in enumerate(self.layers):
                x = layer(
                    hidden_states=x,
                    target_hidden=context,
                    attention_mask=(
                        sliding if i in self.sliding_window_indices else full
                    ),
                    position_ids=pos,
                    use_cache=False,
                    position_embeddings=rotary,
                )
            hidden = self.norm(x)
            tokens = input_ids[0, indices].view(n, block)
            prev = torch.cat([tokens[:, :1], tokens[:, :-1]], dim=1)
            low = (
                self.markov.prev_embeddings(prev)
                .to(self.markov.markov_w2.weight.dtype)
                .reshape(1, n * block, -1)
            )
            aligned = loss_mask.bool().clone()[:, indices]
            aligned = aligned * valid.repeat_interleave(block).unsqueeze(0).to(
                aligned.dtype
            )
            aligned &= document_ids[:, indices] == document_ids[
                :, anchors
            ].repeat_interleave(block, dim=1)
            aligned[:, ::block] = 0
            return _Blocks(hidden, indices, aligned, targets, low, None, None)
        text_axis = position_ids[0, 0] if position_ids.ndim == 3 else position_ids[0]
        block_positions = get_base_indices_for_anchored_blocks(
            text_axis[anchors], self.block_size
        )
        indices = get_base_indices_for_anchored_blocks(anchors, self.block_size)
        aligned = (
            loss_mask[:, indices].bool()
            & valid.repeat_interleave(self.block_size)[None]
        )
        aligned &= document_ids[:, indices] == document_ids[
            :, anchors
        ].repeat_interleave(self.block_size, dim=1)
        aligned[:, :: self.block_size] = False
        previous = (indices - 1) % total
        if target_ids is not None:
            targets = target_ids[:, previous].long()
        elif verifier_last_hidden_states is not None:
            with torch.no_grad():
                targets = torch.cat(
                    [
                        self.verifier_lm_head(
                            self.verifier_norm(verifier_last_hidden_states[:, part])
                        ).argmax(-1)
                        for part in previous.split(256)
                    ],
                    dim=1,
                )
        else:
            raise ValueError("Expected target_ids or verifier_last_hidden_states")
        feature, bundles = None, {}
        if reads is not None:
            bundles = reads.bundles
        elif self.top or self.config.markov_head == "gdn":
            bundles = self.target_bundles(
                hidden_states,
                document_ids,
                anchors,
                _autocast_dtype(hidden_states.device),
            )
        if self.top:
            hidden, feature = self._run_top(
                hidden_states,
                input_ids,
                anchors,
                document_ids,
                bundles,
                position_ids,
                block_positions,
                anchor_valid=valid,
                reads=reads,
            )
            if self._paper_version is None:
                feature = (feature * valid).sum() / valid.sum().clamp_min(1)
        else:
            hidden = self._run_dflash(
                hidden_states,
                input_ids,
                anchors,
                (full, sliding),
                position_ids,
                block_positions,
            )
        low, boost = self._markov_factors(
            hidden,
            input_ids,
            indices,
            bundles,
            hidden_states,
            document_ids,
            use_pointer=reads is None or reads.pointer,
        )
        return _Blocks(hidden, indices, aligned, targets, low, boost, feature)

    def _backbone_forward(
        self,
        hidden_states,
        input_ids,
        loss_mask,
        verifier_last_hidden_states,
        document_ids,
        position_ids=None,
        *,
        target_ids=None,
        max_anchors=512,
        reads: OfflineReads | None = None,
    ):
        """Evaluation path returning full logits for a bounded anchor batch."""
        b = self._blocks(
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            target_ids,
            max_anchors,
            reads=reads,
        )
        logits = project_logits(
            b.hidden, self.verifier_lm_head, b.low, self._markov_low_head(), b.boost
        )
        return b.hidden, logits, b.targets, b.aligned, b.indices

    def forward(
        self,
        hidden_states: Tensor,
        input_ids: Tensor,
        loss_mask: Tensor,
        document_ids: Tensor,
        verifier_last_hidden_states: Tensor | None = None,
        target_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        *,
        max_anchors: int = 512,
        ce_rows: int | None = None,
        dpace_alpha: float = 0.5,
    ):
        """Teacher-forced CE against the verifier argmax, plus anchor feature loss."""
        if ce_rows is None:
            ce_rows = 2048 if self._paper_version is not None else 256
        b = self._blocks(
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            target_ids,
            max_anchors,
        )
        if self._paper_version == "dspark-v3":
            from .dspark_loss import compute_dspark_loss

            # Pass the lookup result explicitly across the loss boundary.
            # Keep its gradient connected to W1, with W2 as a separate input.
            loss, metrics = compute_dspark_loss(
                b.hidden,
                self.lm_head,
                b.targets,
                b.aligned,
                self.block_size,
                low=b.low,
                low_head=self.markov.markov_w2,
                rows=ce_rows,
                dpace_alpha=dpace_alpha,
            )
            return None, loss, metrics
        if self._paper_version is None:
            score = compute_metrics_from_hidden
            options = {}
        else:
            from .paper_loss import compute_paper_loss

            score = compute_paper_loss
            options = {"version": self._paper_version}
        loss, metrics = score(
            b.hidden,
            self.verifier_lm_head,
            b.targets,
            b.aligned,
            self.block_size,
            rows=ce_rows,
            low=b.low,
            low_head=self._markov_low_head(),
            boost=b.boost,
            dpace_alpha=dpace_alpha,
            **options,
        )
        if b.feature_loss is not None:
            metrics["top_feature_sum"] = b.feature_loss.detach()
            loss = loss + self.config.top_feature_loss * b.feature_loss
        return None, loss, metrics
