"""Offline CPU mock verification suite for bugfixes, loop_guards, and Form-A U-1 quant.

Strictly CPU-only (CUDA_VISIBLE_DEVICES="", synthetic tiny tensors, < 200 MiB RAM).
Zero bare asserts, zero unseeded RNG, deterministic output across:
  python3 -I -B tests/test_loop_guards_and_compat.py
  python3 -I -O -B tests/test_loop_guards_and_compat.py
  python3 -I -B -W error tests/test_loop_guards_and_compat.py
"""
from __future__ import annotations

import ast
import contextlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_LOOPED_NO_AUTO_DOWNLOAD", "1")
sys.dont_write_bytecode = True

import numpy as np
import safetensors.torch as st_torch
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
VLLM_PKG_ROOT = ROOT / "vllm_looped_qwen38"
if str(VLLM_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(VLLM_PKG_ROOT))

from vllm_looped_qwen38.form_a_u1_quant import (  # noqa: E402
    U1QuantLinear,
    apply_had16_3,
    check_a16_syndrome_torch,
    compute_input_actgram,
    dequantize_linear_u1,
    estimate_qwen38_27b_u1_footprint,
    load_u1_state_safetensors,
    measure_output_sqnr_db,
    pack_u1_group32_45bpw,
    quantize_a16_fast_torch,
    quantize_linear_u1,
    save_u1_state_safetensors,
    unpack_u1_group32_45bpw,
    verify_had16_3_orthogonality,
)
from vllm_looped_qwen38.layers import SlicedLoRALinear, _clamp_slot  # noqa: E402
from vllm_looped_qwen38.loop_guards import (  # noqa: E402
    RICCATI_RHO_MAX,
    EchoLockHaltingConfig,
    EchoLockHaltingState,
    compute_thinking_token_mask,
    norm_gated_echolock_halt,
    orthonormalize_double_gs_torch,
    outlier_guarded_loopcd_hidden,
    riccati_damp_step,
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _install_mock_qwen35_vllm() -> None:
    """Register minimal mock `vllm` + `qwen3_5` modules for CPU unit testing."""
    vllm = types.ModuleType("vllm")
    comp = types.ModuleType("vllm.compilation")
    decs = types.ModuleType("vllm.compilation.decorators")
    decs.support_torch_compile = lambda **_kw: (lambda cls: cls)

    cfg_mod = types.ModuleType("vllm.config")

    class VllmConfig:
        def __init__(self, hf_config, hf_text_config=None):
            text_cfg = hf_text_config if hf_text_config is not None else getattr(hf_config, "text_config", hf_config)
            self.model_config = types.SimpleNamespace(hf_config=hf_config, hf_text_config=text_cfg)
            self.scheduler_config = None
            self.quant_config = None

    cfg_mod.VllmConfig = VllmConfig

    dist_mod = types.ModuleType("vllm.distributed")
    dist_mod.get_tensor_model_parallel_world_size = lambda: 1
    dist_mod.get_pp_group = lambda: types.SimpleNamespace(world_size=1, is_first_rank=True, is_last_rank=True)

    log_mod = types.ModuleType("vllm.logger")
    log_mod.init_logger = lambda name: logging.getLogger(name)

    seq_mod = types.ModuleType("vllm.sequence")

    class IntermediateTensors(dict):
        pass

    seq_mod.IntermediateTensors = IntermediateTensors

    me_mod = types.ModuleType("vllm.model_executor")
    layers_mod = types.ModuleType("vllm.model_executor.layers")
    lp_mod = types.ModuleType("vllm.model_executor.layers.logits_processor")
    vpe_mod = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")

    class LogitsProcessor(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.vocab_size = vocab_size

    class ParallelLMHead(nn.Linear):
        def __init__(self, vocab_size: int, hidden_size: int, quant_config=None, prefix: str = ""):
            super().__init__(hidden_size, vocab_size, bias=False)

        def tie_weights(self, embed_tokens: nn.Embedding):
            self.weight = embed_tokens.weight
            return self

    lp_mod.LogitsProcessor = LogitsProcessor
    vpe_mod.ParallelLMHead = ParallelLMHead

    models_mod = types.ModuleType("vllm.model_executor.models")
    reg_mod = types.ModuleType("vllm.model_executor.models.registry")
    reg_mod.ModelRegistry = types.SimpleNamespace(register_model=lambda *_a, **_kw: None)
    vllm.ModelRegistry = reg_mod.ModelRegistry

    utils_mod = types.ModuleType("vllm.model_executor.models.utils")

    class WeightsMapper:
        def __init__(self, orig_to_new_prefix=None):
            self.orig_to_new_prefix = orig_to_new_prefix or {}

    class AutoWeightsLoader:
        def __init__(self, model):
            self.model = model

        def load_weights(self, weights, mapper=None):
            return set()

    utils_mod.WeightsMapper = WeightsMapper
    utils_mod.AutoWeightsLoader = AutoWeightsLoader
    utils_mod.maybe_prefix = lambda p, s: f"{p}.{s}" if p else s

    q35_mod = types.ModuleType("vllm.model_executor.models.qwen3_5")

    class Qwen3_5DecoderLayer(nn.Module):
        def __init__(self, vllm_config, layer_type: str = "linear_attention", prefix: str = ""):
            super().__init__()
            cfg = vllm_config.model_config.hf_text_config
            h = cfg.hidden_size
            inter = cfg.intermediate_size
            self.layer_type = layer_type
            self.prefix = prefix
            self.input_layernorm = nn.LayerNorm(h)
            self.post_attention_layernorm = nn.LayerNorm(h)
            mlp = nn.Module()
            mlp.gate_up_proj = nn.Linear(h, 2 * inter, bias=False)
            mlp.down_proj = nn.Linear(inter, h, bias=False)
            self.mlp = mlp
            if layer_type == "linear_attention":
                kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
                vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
                nv = cfg.linear_num_value_heads
                la = nn.Module()
                la.in_proj_qkvz = nn.Linear(h, 2 * kd + 2 * vd, bias=False)
                la.in_proj_ba = nn.Linear(h, 2 * nv, bias=False)
                la.out_proj = nn.Linear(vd, h, bias=False)
                la.conv1d = nn.Identity()
                la.A_log = nn.Parameter(torch.zeros(nv))
                la.dt_bias = nn.Parameter(torch.zeros(nv))
                la.norm = nn.LayerNorm(vd)
                self.linear_attn = la
            else:
                qd = cfg.num_attention_heads * cfg.head_dim * 2
                kvd = cfg.num_key_value_heads * cfg.head_dim
                sa = nn.Module()
                sa.qkv_proj = nn.Linear(h, qd + 2 * kvd, bias=False)
                sa.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, h, bias=False)
                sa.q_norm = nn.LayerNorm(cfg.head_dim)
                sa.k_norm = nn.LayerNorm(cfg.head_dim)
                sa.rotary_emb = nn.Identity()
                self.self_attn = sa

        def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None = None):
            x = hidden_states if residual is None else (hidden_states + residual)
            nx = self.input_layernorm(x)
            if self.layer_type == "linear_attention":
                qkvz = self.linear_attn.in_proj_qkvz(nx)
                ba = self.linear_attn.in_proj_ba(nx)
                vd = self.linear_attn.out_proj.in_features
                v = qkvz[..., -vd:] * torch.sigmoid(ba.mean(dim=-1, keepdim=True))
                attn_out = self.linear_attn.out_proj(self.linear_attn.norm(v))
            else:
                qkv = self.self_attn.qkv_proj(nx)
                od = self.self_attn.o_proj.in_features
                attn_out = self.self_attn.o_proj(qkv[..., :od])
            h_mid = x + 0.1 * attn_out
            g, u = self.mlp.gate_up_proj(self.post_attention_layernorm(h_mid)).chunk(2, dim=-1)
            mlp_out = self.mlp.down_proj(torch.nn.functional.silu(g) * u)
            return mlp_out * 0.1, h_mid

    class Qwen3_5Model(nn.Module):
        def __init__(self, *, vllm_config, prefix: str = ""):
            super().__init__()
            self.config = vllm_config.model_config.hf_text_config
            self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
            self.layers = nn.ModuleList(
                [
                    Qwen3_5DecoderLayer(
                        vllm_config,
                        layer_type=self.config.layer_types[i],
                        prefix=f"{prefix}.layers.{i}",
                    )
                    for i in range(self.config.num_hidden_layers)
                ]
            )
            self.norm = lambda h, r: (h + (r if r is not None else 0.0), None)

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.embed_tokens(input_ids)

        def make_empty_intermediate_tensors(self, *a, **kw):
            return {}

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
            hs = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            res = None
            for lyr in self.layers:
                hs, res = lyr(positions=positions, hidden_states=hs, residual=res)
            hs, _ = self.norm(hs, res)
            return hs

    q35_mod.Qwen3_5DecoderLayer = Qwen3_5DecoderLayer
    q35_mod.Qwen3_5Model = Qwen3_5Model
    q35_mod.Qwen3_5ForCausalLMBase = nn.Module
    q35_mod.Qwen3_5ForConditionalGeneration = nn.Module

    q4_mod = types.ModuleType("vllm.model_executor.models.qwen4_exp")
    q4_mod.Qwen4ExpModel = nn.Module
    q4_mod.Qwen4ExpDecoderLayer = nn.Module
    q4_mod.Qwen4ExpForCausalLM = nn.Module
    q4_mod.Qwen4ExpForConditionalGeneration = nn.Module

    for name, mod in {
        "vllm": vllm,
        "vllm.compilation": comp,
        "vllm.compilation.decorators": decs,
        "vllm.config": cfg_mod,
        "vllm.distributed": dist_mod,
        "vllm.logger": log_mod,
        "vllm.sequence": seq_mod,
        "vllm.model_executor": me_mod,
        "vllm.model_executor.layers": layers_mod,
        "vllm.model_executor.layers.logits_processor": lp_mod,
        "vllm.model_executor.layers.vocab_parallel_embedding": vpe_mod,
        "vllm.model_executor.models": models_mod,
        "vllm.model_executor.models.registry": reg_mod,
        "vllm.model_executor.models.utils": utils_mod,
        "vllm.model_executor.models.qwen3_5": q35_mod,
        "vllm.model_executor.models.qwen4_exp": q4_mod,
    }.items():
        sys.modules[name] = mod


@contextlib.contextmanager
def _isolated_mock_vllm():
    """Isolate mock `vllm` and lazy `modeling_*` imports across pytest file ordering."""
    def _is_isolated_key(name: str) -> bool:
        return (
            name == "vllm"
            or name.startswith("vllm.")
            or name.startswith("vllm_looped_qwen38.modeling_")
            or name == "vllm_looped_qwen38.worker_ext"
        )

    pkg = sys.modules.get("vllm_looped_qwen38")
    saved_pkg_attrs = {
        attr: getattr(pkg, attr)
        for attr in ("modeling_looped_qwen3_5", "modeling_looped_qwen4_exp", "worker_ext")
        if pkg is not None and hasattr(pkg, attr)
    }
    saved = {k: sys.modules[k] for k in list(sys.modules) if _is_isolated_key(k)}
    for k in list(saved):
        sys.modules.pop(k, None)
    if pkg is not None:
        for attr in saved_pkg_attrs:
            delattr(pkg, attr)
    try:
        _install_mock_qwen35_vllm()
        yield
    finally:
        for k in list(sys.modules):
            if _is_isolated_key(k):
                sys.modules.pop(k, None)
        if pkg is not None:
            for attr in ("modeling_looped_qwen3_5", "modeling_looped_qwen4_exp", "worker_ext"):
                if hasattr(pkg, attr):
                    delattr(pkg, attr)
            for attr, val in saved_pkg_attrs.items():
                setattr(pkg, attr, val)
        sys.modules.update(saved)


def _make_qwen35_cfg(**overrides):
    base = dict(
        hidden_size=32,
        intermediate_size=48,
        vocab_size=64,
        num_hidden_layers=12,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 3,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        attn_output_gate=True,
        tie_word_embeddings=False,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def _build_mock_ckpt(
    *,
    hidden: int = 32,
    core_len: int = 4,
    coda_loras: int = 4,
    max_slots: int = 7,
    t_max: int = 4,
    include_qkv: bool = True,
    seed: int = 199,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t: dict[str, torch.Tensor] = {
        "workspace_entry.norm_s.weight": torch.ones(hidden),
        "workspace_entry.norm_a.weight": torch.ones(hidden),
        "workspace_entry.entry_a": torch.randn(8, hidden * 2, generator=g) * 0.05,
        "workspace_entry.entry_b": torch.randn(hidden, 8, generator=g) * 0.05,
        "workspace_entry.g_state_base": torch.full((hidden,), 0.2),
        "workspace_entry.g_mix_base": torch.full((hidden,), 0.1),
        "workspace_entry.g_state_pass": torch.zeros(max_slots, hidden),
        "workspace_entry.g_state_rem": torch.zeros(max_slots, hidden),
        "workspace_entry.g_mix_pass": torch.zeros(max_slots, hidden),
        "workspace_entry.g_mix_rem": torch.zeros(max_slots, hidden),
    }
    # Trained slots 0..(t_max-2) have active weights; slots (t_max-1)..6 remain zero
    trained_slots = min(max_slots, max(1, t_max - 1))
    t["workspace_entry.g_state_pass"][:trained_slots] = torch.randn(trained_slots, hidden, generator=g) * 0.05
    t["workspace_entry.g_state_rem"][:trained_slots] = torch.randn(trained_slots, hidden, generator=g) * 0.05

    def add_lora(pfx: str, in_f: int, out_f: int, per_pass: bool, rank: int = 4) -> None:
        t[f"{pfx}.lora_a"] = torch.randn(rank, in_f, generator=g) * 0.05
        t[f"{pfx}.lora_b"] = torch.randn(out_f, rank, generator=g) * 0.05
        if per_pass:
            pd = torch.zeros(max_slots, rank)
            rd = torch.zeros(max_slots, rank)
            pd[:trained_slots] = torch.randn(trained_slots, rank, generator=g) * 0.05
            rd[:trained_slots] = torch.randn(trained_slots, rank, generator=g) * 0.05
            t[f"{pfx}.pass_delta"] = pd
            t[f"{pfx}.rem_delta"] = rd

    for i in range(core_len):
        mp = f"core_steps.{i}.mixer."
        t[f"{mp}norm.weight"] = torch.ones(hidden)
        t[f"{mp}mix_a"] = torch.randn(8, hidden, generator=g) * 0.05
        t[f"{mp}mix_b"] = torch.randn(hidden, 8, generator=g) * 0.05
        t[f"{mp}gamma"] = torch.full((hidden,), 0.1)
        t[f"{mp}delta_kappa"] = torch.full((hidden,), 0.02)
        t[f"{mp}gamma_pass"] = torch.zeros(max_slots, hidden)
        t[f"{mp}gamma_rem"] = torch.zeros(max_slots, hidden)
        t[f"{mp}dkappa_pass"] = torch.zeros(max_slots, hidden)
        t[f"{mp}dkappa_rem"] = torch.zeros(max_slots, hidden)
        t[f"{mp}gamma_pass"][:trained_slots] = 0.03

        lp = f"core_steps.{i}.layer"
        if i < 3:
            if include_qkv:
                add_lora(f"{lp}.linear_attn.in_proj_qkv", hidden, 64, True)
                add_lora(f"{lp}.linear_attn.in_proj_b", hidden, 4, True)
                add_lora(f"{lp}.linear_attn.in_proj_a", hidden, 4, True)
            add_lora(f"{lp}.linear_attn.out_proj", hidden, hidden, True)
        else:
            if include_qkv:
                add_lora(f"{lp}.self_attn.q_proj", hidden, 32, True)
                add_lora(f"{lp}.self_attn.k_proj", hidden, 8, True)
                add_lora(f"{lp}.self_attn.v_proj", hidden, 8, True)
            add_lora(f"{lp}.self_attn.o_proj", 16, hidden, True)
        if include_qkv:
            add_lora(f"{lp}.mlp.up_proj", hidden, 48, True)
        add_lora(f"{lp}.mlp.down_proj", 48, hidden, True)

    for j in range(coda_loras):
        cp = f"coda.{j}"
        if j < 3:
            add_lora(f"{cp}.linear_attn.out_proj", hidden, hidden, False)
        else:
            add_lora(f"{cp}.self_attn.o_proj", 16, hidden, False)
        add_lora(f"{cp}.mlp.down_proj", 48, hidden, False)
    return t


def _test_b1_and_mlx_compat() -> dict[str, object]:
    """Verify B1: LoopConfig.from_metadata preserves max_passes=8 and strict shape mismatch raises."""
    # Mock mlx.core + mlx.nn so looped_qwen38.py imports offline on Linux CPU without mlx installed.
    mock_mx = types.ModuleType("mlx")
    mock_mx_core = types.ModuleType("mlx.core")
    mock_mx_nn = types.ModuleType("mlx.nn")
    mock_mx_nn_utils = types.ModuleType("mlx.nn.utils")
    mock_mx_utils = types.ModuleType("mlx.utils")
    mock_mx_core.array = np.ndarray
    mock_mx_core.Dtype = object
    mock_mx_core.float32 = np.float32
    mock_mx_core.zeros = lambda shape, dtype=np.float32: np.zeros(shape, dtype=dtype)
    mock_mx_core.random = types.SimpleNamespace(normal=lambda shape: np.zeros(shape, dtype=np.float32))
    mock_mx_core.eval = lambda *_a, **_kw: None
    mock_mx_nn.Module = object
    mock_mx_nn_utils.checkpoint = lambda fn: fn
    mock_mx_nn.utils = mock_mx_nn_utils
    mock_mx_utils.tree_flatten = lambda x: []
    mod_names = (
        "mlx", "mlx.core", "mlx.nn", "mlx.nn.utils", "mlx.utils",
        "mlx_lm", "mlx_lm.models", "mlx_lm.models.base", "mlx_lm.models.cache",
    )
    saved_mods = {k: sys.modules.get(k) for k in mod_names}
    sys.modules["mlx"] = mock_mx
    sys.modules["mlx.core"] = mock_mx_core
    sys.modules["mlx.nn"] = mock_mx_nn
    sys.modules["mlx.nn.utils"] = mock_mx_nn_utils
    sys.modules["mlx.utils"] = mock_mx_utils
    sys.modules["mlx_lm"] = types.ModuleType("mlx_lm")
    sys.modules["mlx_lm.models"] = types.ModuleType("mlx_lm.models")
    base_mod = types.ModuleType("mlx_lm.models.base")
    base_mod.create_attention_mask = lambda *_a, **_kw: None
    base_mod.create_ssm_mask = lambda *_a, **_kw: None
    sys.modules["mlx_lm.models.base"] = base_mod
    cache_mod = types.ModuleType("mlx_lm.models.cache")
    cache_mod.ArraysCache = object
    cache_mod.KVCache = object
    sys.modules["mlx_lm.models.cache"] = cache_mod
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import looped_qwen38  # noqa: E402

        ckpt_meta = {
            "version": 2,
            "T_max": 4,
            "loop_config": {
                "core_start": 24,
                "core_end": 40,
                "num_passes": 2,
                "max_passes": 8,
                "per_pass_conditioning": True,
                "lora_targets": "routing_and_out",
                "fp32_lora_eval": False,
            },
        }
        cfg = looped_qwen38.LoopConfig.from_metadata(
            ckpt_meta,
            num_passes=3,
            loop_cd_omega=0.15,
            loop_cd_thinking=True,
        )
        _require(cfg.max_passes == 8, f"B1 failed: expected max_passes=8, got {cfg.max_passes}")
        _require(cfg.t_max == 4 and cfg.max_trained_slot == 2, f"B5 failed: t_max={cfg.t_max}")
        _require(cfg.per_pass_conditioning is True and cfg.lora_targets == "routing_and_out", "B1 fields lost")

        # Flat v2/v3 metadata & nested T_max inside loop_config (H3)
        flat_cfg = looped_qwen38.LoopConfig.from_metadata(
            {"version": 2, "core_start": 24, "core_end": 40, "T_max": 4, "extra_ignored": True}
        )
        _require(flat_cfg.t_max == 4 and flat_cfg.max_trained_slot == 2, "H3 failed on flat LoopConfig metadata")
        nested_tmax_cfg = looped_qwen38.LoopConfig.from_metadata(
            {"version": 2, "loop_config": {"core_start": 24, "core_end": 40, "T_max": 4}}
        )
        _require(nested_tmax_cfg.t_max == 4, "H3 failed on nested T_max in LoopConfig")

        # LoRALinear._max_slot initialized & non-sticky reset (M3)
        ll = looped_qwen38.LoRALinear(base=lambda z: z, in_dims=8, out_dims=8, rank=2, max_extra_passes=3)
        _require(hasattr(ll, "_max_slot") and ll._max_slot is None, "M3 failed: LoRALinear._max_slot uninitialized")
        ll.set_pass_context(0, 0, max_slot=1)
        _require(ll._max_slot == 1, "M3 failed: max_slot not set")
        ll.set_pass_context(None, None)
        _require(ll._max_slot is None, "M3 failed: LoRALinear._max_slot remained sticky on None")

        # Verify FlashLoopConfig.from_metadata & LoRAPair (H3 + M3) without mlx installed
        q4_mod = types.ModuleType("qwen4_exp_mlx")
        q4_mod.GroupedRMSNorm = object
        q4_mod.QSACache = object
        q4_mod.Qwen4ExpMTP = object
        sys.modules["qwen4_exp_mlx"] = q4_mod
        sys.modules["mlx_lm.models.activations"] = types.ModuleType("mlx_lm.models.activations")
        sys.modules["mlx_lm.models.activations"].swiglu = lambda x: x
        import looped_qwen38_flash  # noqa: E402

        f_flat = looped_qwen38_flash.FlashLoopConfig.from_metadata(
            {"version": 3, "core_start": 16, "core_end": 32, "T_max": 4, "arch": "qwen4_exp"}
        )
        f_nest = looped_qwen38_flash.FlashLoopConfig.from_metadata(
            {"version": 3, "loop_config": {"core_start": 16, "core_end": 32, "T_max": 4}}
        )
        f_v1 = looped_qwen38_flash.FlashLoopConfig.from_metadata({"version": 1, "core_start": 16, "core_end": 32})
        f_absent = looped_qwen38_flash.FlashLoopConfig.from_metadata({"core_start": 16, "core_end": 32})
        _require(f_flat.t_max == 4 and f_nest.t_max == 4, "H3 failed on FlashLoopConfig schemas")
        _require(f_v1.lora_targets == "out_only" and f_v1.lora_alpha == 0.0, "H3 failed on FlashLoopConfig v1 defaults")
        _require(
            f_absent.lora_targets == "routing_and_out" and f_absent.lora_alpha == 32.0,
            "L3 failed: FlashLoopConfig absent version should keep v3+ defaults",
        )
        lp_mod = looped_qwen38_flash.LoRAPair(8, 8, rank=2, max_extra_passes=3)
        _require(hasattr(lp_mod, "_max_slot") and lp_mod._max_slot is None, "M3 failed on LoRAPair._max_slot")
        lp_mod.set_pass_context(0, 0, max_slot=1)
        lp_mod.set_pass_context(None, None)
        _require(lp_mod._max_slot is None, "M3 failed: LoRAPair._max_slot sticky on None")

        # Verify strict=True load_adapters raises ValueError on shape mismatch (never silently drops)
        dummy_self = types.SimpleNamespace(
            trainable_state=lambda: {"workspace_entry.g_state_pass": np.zeros((3, 8), dtype=np.float32)},
            load_weights=lambda *_a, **_kw: None,
            trainable_parameters=lambda: {},
        )
        mock_mx_core.load = lambda _p: {"workspace_entry.g_state_pass": np.zeros((7, 8), dtype=np.float32)}
        raised = False
        try:
            looped_qwen38.LoopedQwen38.load_adapters(dummy_self, "dummy.safetensors", strict=True)
        except ValueError:
            raised = True
        _require(raised, "B1 failed: strict=True load_adapters did not raise ValueError on shape mismatch")

        # Verify _apply_loop_cd respects thinking=False (B3)
        c_outs = [np.ones((1, 4), dtype=np.float32), np.full((1, 4), 2.0, dtype=np.float32)]
        dummy_cd = types.SimpleNamespace(
            training=False,
            cfg=types.SimpleNamespace(loop_cd_omega=0.2, loop_cd_ref="prev", loop_cd_rms_match=False, loop_cd_thinking=False),
        )
        res_cd = looped_qwen38.LoopedQwen38._apply_loop_cd(dummy_cd, c_outs)
        _require(np.array_equal(res_cd, c_outs[-1]), "B3 failed in looped_qwen38._apply_loop_cd")
    finally:
        for extra_k in ("qwen4_exp_mlx", "mlx_lm.models.activations"):
            sys.modules.pop(extra_k, None)
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    run_mlx_src = (ROOT / "scripts" / "run_mlx.py").read_text(encoding="utf-8")
    _require("LoopConfig.from_metadata" in run_mlx_src and "max_passes=max(4" not in run_mlx_src,
             "B1 failed: run_mlx.py still hardcodes max_passes=4")
    return {"max_passes": 8, "strict_shape_raise": True, "mlx_thinking_gate": True}


def _test_b2_b6_hygiene_and_cli() -> dict[str, object]:
    """Verify B2 (TP=1 installer guard), B6 (ValueError, split('\\n'), pack bounds, 0 bare asserts)."""
    # B2: install_cuda.sh rejects --tp 2 cleanly and defaults auto -> TP=1
    proc_tp2 = subprocess.run(
        ["bash", str(ROOT / "install_cuda.sh"), "--dry-run", "--tp", "2"],
        capture_output=True,
        text=True,
        check=False,
    )
    _require(proc_tp2.returncode != 0 and "tensor_parallel_size == 1" in proc_tp2.stderr,
             f"B2 failed: install_cuda.sh did not fail closed on --tp 2: {proc_tp2.stderr!r}")
    proc_auto = subprocess.run(
        ["bash", str(ROOT / "install_cuda.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    _require(proc_auto.returncode == 0 and "--tensor-parallel-size 1" in proc_auto.stdout,
             f"B2 failed: install_cuda.sh auto mode did not use TP=1: {proc_auto.stdout!r}")

    # H1 + L2: generated looped-qwen-cuda launcher itself enforces TP=1 and --passes 1..8
    inst_txt = (ROOT / "install_cuda.sh").read_text(encoding="utf-8")
    m_launcher = inst_txt.split('cat > "$LAUNCHER" <<EOF\n', 1)[1].split("\nEOF\n", 1)[0]
    with tempfile.TemporaryDirectory() as td:
        stub_py = Path(td) / "stub_py.sh"
        stub_py.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\"\n", encoding="utf-8")
        stub_py.chmod(0o755)
        preamble = (
            f'PY_BIN="{stub_py}"\n'
            'VARIANT="v3.1"\nNUM_PASSES="3"\nCD_OMEGA="0.15"\n'
            'BASE_MODEL="Qwen/Qwen3.8-27B"\nTP_SIZE="1"\nMAX_MODEL_LEN="81920"\n'
            'PORT="8000"\nHOST="0.0.0.0"\nDTYPE_STR=""\n'
        )
        rendered = "#!/usr/bin/env bash\n" + preamble + m_launcher.split("\n", 1)[1].replace("\\$", "$")
        launcher_sh = Path(td) / "looped-qwen-cuda"
        launcher_sh.write_text(rendered, encoding="utf-8")
        launcher_sh.chmod(0o755)
        for bad_args in (
            ["--tp", "2"],
            ["--tp=2"],
            ["-tp", "2"],
            ["-tp=2"],
            ["-tp2"],
            ["--tensor", "2"],
            ["--tensor=2"],
            ["--tensor"],
            ["--tensor-parallel-size", "2"],
            ["--tensor-parallel-size=2"],
            ["--tensor_parallel_size", "2"],
            ["--tensor_parallel_size=2"],
            ["--tensor-parallel", "2"],
            ["--tensor-parallel=2"],
            ["--tensor_parallel", "2"],
            ["--tensor_parallel=2"],
            ["--tensor-p", "2"],
            ["--tp", "1", "--tensor_parallel_size", "2"],
            ["--tp", "1", "--tensor", "2"],
            ["--tp"],
            ["--passes"],
            ["--omega"],
            ["--passes", "9"],
        ):
            p_bad = subprocess.run(["bash", str(launcher_sh), *bad_args], capture_output=True, text=True, check=False)
            _require(p_bad.returncode != 0, f"H1/R2-M1/R3-M1 failed: launcher accepted {bad_args}")
            _require("unbound variable" not in p_bad.stderr, f"R3-L3 failed on {bad_args}: {p_bad.stderr!r}")
            if bad_args == ["--tp=2"]:
                _require("via --tp=2" in p_bad.stderr, f"R3-L3 failed: shifted before $1 in {p_bad.stderr!r}")
        for ok_args in (
            ["--tp", "1", "--passes", "4"],
            ["-tp", "1"],
            ["--tensor", "1"],
            ["--tensor=1"],
            ["--tensor_parallel_size=1"],
            ["--tensor-parallel=1"],
        ):
            p_ok = subprocess.run(["bash", str(launcher_sh), *ok_args], capture_output=True, text=True, check=False)
            _require(
                p_ok.returncode == 0 and "--tensor-parallel-size 1" in p_ok.stdout,
                f"H1 launcher TP=1 failed for {ok_args}: rc={p_ok.returncode} out={p_ok.stdout!r} err={p_ok.stderr!r}",
            )

    proc_inst_missing = subprocess.run(
        ["bash", str(ROOT / "install_cuda.sh"), "--passes"],
        capture_output=True,
        text=True,
        check=False,
    )
    _require(
        proc_inst_missing.returncode != 0 and "unbound variable" not in proc_inst_missing.stderr,
        f"R3-L3 failed on install_cuda.sh --passes: {proc_inst_missing.stderr!r}",
    )

    # L2: run_mlx.py --passes range guard & metadata omega preservation
    proc_mlx_bad = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "run_mlx.py"), "--passes", "9"],
        capture_output=True,
        text=True,
        check=False,
    )
    _require(proc_mlx_bad.returncode != 0 and "1..8" in proc_mlx_bad.stderr,
             f"L2 failed: run_mlx.py did not reject --passes 9: {proc_mlx_bad.stderr!r}")
    run_mlx_src = (ROOT / "scripts" / "run_mlx.py").read_text(encoding="utf-8")
    _require("has_meta_omega" in run_mlx_src and "effective_omega" in run_mlx_src,
             "L2 failed: run_mlx.py does not honor metadata loop_cd_omega")

    # R3-M2: SlicedLoRALinear.__init__ validates slice width, input dim, bounds, and rank (blocks (1, 4) broadcast)
    base_wide = nn.Linear(8, 32, bias=False)
    for bad_init in (
        [(0, 32, torch.ones(8, 4), torch.ones(4, 1))],
        [(0, 32, torch.ones(7, 4), torch.ones(4, 32))],
        [(0, 40, torch.ones(8, 4), torch.ones(4, 40))],
        [(8, 8, torch.ones(8, 4), torch.ones(4, 0))],
        [(0, 16, torch.ones(8, 4), torch.ones(4, 16)), (8, 24, torch.ones(8, 4), torch.ones(4, 16))],
    ):
        init_rejected = False
        try:
            SlicedLoRALinear(base_wide, bad_init)
        except ValueError:
            init_rejected = True
        _require(init_rejected, f"R3-M2 failed: SlicedLoRALinear.__init__ accepted invalid slices {bad_init!r}")

    # B6 + M4: SlicedLoRALinear.update_slices_ validates shape/range BEFORE mutating (both allow_partial=False/True)
    base_lin = nn.Linear(8, 16, bias=False)
    a_init = torch.full((8, 2), 3.0)
    b_init = torch.full((2, 8), 4.0)
    wrapped = SlicedLoRALinear(base_lin, [(0, 8, a_init.clone(), b_init.clone())])
    for bad_kw in (
        dict(slices=[(0, 8, torch.zeros(8, 2), torch.zeros(2, 8)), (8, 16, torch.zeros(8, 2), torch.zeros(2, 8))], allow_partial=False),
        dict(slices=[(0, 8, torch.ones(8, 1), torch.ones(1, 8))], allow_partial=False),
        dict(slices=[(0, 8, torch.ones(8, 1), torch.ones(1, 8))], allow_partial=True),
        dict(slices=[(8, 16, torch.ones(8, 2), torch.ones(2, 8))], allow_partial=True),
    ):
        raised_val = False
        try:
            wrapped.update_slices_(**bad_kw)
        except ValueError:
            raised_val = True
        _require(raised_val, f"M4/H2 failed: update_slices_ did not raise ValueError for {bad_kw.keys()}")
    _require(torch.equal(wrapped.a_t_0, a_init) and torch.equal(wrapped.b_t_0, b_init),
             "H2/M4 failed: failed update_slices_ mutated live buffers!")

    # B6 + L3: export_mlx_serve_pack.py rejects num_passes=9 cleanly even with --probe-local
    for extra in ([], ["--probe-local"]):
        proc_pack = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts" / "export_mlx_serve_pack.py"), "--num-passes", "9", *extra],
            capture_output=True,
            text=True,
            check=False,
        )
        _require(proc_pack.returncode != 0 and "--num-passes must be in 1..8" in proc_pack.stderr,
                 f"B6/L3 failed: export_mlx_serve_pack.py did not reject --num-passes 9 ({extra}): {proc_pack.stderr!r}")

    # B6 + L3: eval_v31_regressions_m2.py avoids .splitlines() on JSONL and strips \r cleanly
    eval_src = (ROOT / "scripts" / "eval_v31_regressions_m2.py").read_text(encoding="utf-8")
    _require(".splitlines()" not in eval_src and '.split("\\n")' in eval_src and 'rstrip("\\r")' in eval_src,
             "B6/L3 failed: eval_v31_regressions_m2.py missing CRLF-safe .split('\\n')")

    readme_txt = (ROOT / "README.md").read_text(encoding="utf-8")
    _require("~/" not in readme_txt, "R2-L3 failed: found ~/ host-home tilde dependency in README.md")

    # Zero bare asserts across guarded modules and this test
    for rel in (
        "vllm_looped_qwen38/vllm_looped_qwen38/layers.py",
        "vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py",
        "vllm_looped_qwen38/vllm_looped_qwen38/form_a_u1_quant.py",
        "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py",
        "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py",
        "tests/test_loop_guards_and_compat.py",
    ):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            _require(not isinstance(node, ast.Assert), f"Bare assert forbidden in {rel}:{getattr(node, 'lineno', 0)}")
    return {"tp1_guard": True, "pack_bounds": True, "zero_bare_asserts": True}


def _test_b3_b4_b5_vllm_runtime() -> dict[str, object]:
    """Verify B3 (thinking=False gate), B4 (reload hot-swap), B5 (T_max clamp), and Riccati/Outlier integration."""
    with _isolated_mock_vllm():
        return _run_b3_b4_b5_vllm_runtime()


def _run_b3_b4_b5_vllm_runtime() -> dict[str, object]:
    from vllm.config import VllmConfig  # noqa: E402
    from vllm_looped_qwen38.modeling_looped_qwen3_5 import LoopedQwen3_5ForCausalLM  # noqa: E402

    torch.manual_seed(42)
    cfg_ns = _make_qwen35_cfg(
        looped_qwen={
            "num_passes": 5,
            "core_start": 4,
            "core_end": 8,
            "coda_lora_layers": 4,
            "mixer_rank": 8,
            "entry_rank": 8,
            "lora_alpha": 16.0,
            "loop_cd_omega": 0.15,
            "per_pass_conditioning": True,
        }
    )
    causal = LoopedQwen3_5ForCausalLM(vllm_config=VllmConfig(cfg_ns))
    lm = causal.model
    lm.eval()

    ids = torch.tensor([1, 5, 9, 13, 17], dtype=torch.long)
    pos = torch.arange(5, dtype=torch.long)

    # T=1 identity check before loading adapters
    lm.loop_cfg.num_passes = 1
    out_t1 = lm(ids, pos)
    lm.loop_cfg.num_passes = 5
    out_zero = lm(ids, pos)
    _require(float(torch.max(torch.abs(out_t1 - out_zero)).item()) == 0.0, "Zero-init T=5 != T=1")

    with tempfile.TemporaryDirectory() as td:
        dense_path = Path(td) / "dense.safetensors"
        dense_t = _build_mock_ckpt(include_qkv=True, t_max=4, max_slots=7, seed=101)
        st_torch.save_file(dense_t, str(dense_path))
        dense_path.with_suffix(".json").write_text(json.dumps({
            "version": 2,
            "T_max": 4,
            "loop_config": {"lora_alpha": 32.0, "per_pass_conditioning": True, "loop_cd_omega": 0.22},
        }))

        sparse_path = Path(td) / "sparse.safetensors"
        sparse_t = _build_mock_ckpt(include_qkv=False, t_max=4, max_slots=7, seed=202)
        st_torch.save_file(sparse_t, str(sparse_path))
        sparse_path.with_suffix(".json").write_text(json.dumps({
            "version": 2,
            "T_max": 4,
            "loop_config": {"lora_alpha": 16.0, "per_pass_conditioning": True, "loop_cd_omega": 0.08},
        }))

        # Load dense checkpoint via hot-swap
        causal.reload_loop_adapters(str(dense_path))
        _require(abs(float(lm.cd_omega_buf.item()) - 0.22) < 1e-6, "B4 failed: sibling .json omega not loaded")
        _require(lm.loop_cfg.t_max == 4, "B5 failed: T_max not propagated on reload")

        # B5: _clamp_slot with T_max=4 clamps p_idx=3 (T=5 pass 4) to 2, never zero slot 3..6
        _require(_clamp_slot(3, 7, max_slot=2) == 2 and _clamp_slot(6, 7, max_slot=2) == 2, "B5 _clamp_slot failed")
        expected_gs = torch.tanh(
            dense_t["workspace_entry.g_state_base"]
            + dense_t["workspace_entry.g_state_pass"][2]
            + dense_t["workspace_entry.g_state_rem"][0]
        )
        _require(float(torch.max(torch.abs(lm.workspace_entries[3].gs_eff - expected_gs)).item()) < 1e-6,
                 "B5 failed: T=5 pass p=4 indexed zeroed slot 3 instead of clamping to T_max slot 2")

        # B3: thinking=False gates LoopCD identically to omega=0.0
        out_think = lm(ids, pos)
        causal.set_loop_cd_thinking(False)
        out_nothink = lm(ids, pos)
        causal.set_loop_cd_thinking(True)
        causal.set_loop_cd_omega(0.0)
        out_omega0 = lm(ids, pos)
        _require(float(torch.max(torch.abs(out_nothink - out_omega0)).item()) == 0.0,
                 "B3 failed: thinking=False output differs from omega=0.0")
        _require(float(torch.max(torch.abs(out_think - out_omega0)).item()) > 1e-5,
                 "B3 non-vacuity failed: thinking=True with omega=0.22 matched omega=0.0")

        # B4: dense -> sparse hot-swap preserves data_ptr() AND zeroes stale qkv/up_proj slices!
        qkv_mod = lm.loop_pass_layers[0][0].linear_attn.in_proj_qkvz
        out_mod = lm.loop_pass_layers[0][0].linear_attn.out_proj
        ptr_qkv = qkv_mod.a_t_0.data_ptr()
        ptr_out = out_mod.a_t_0.data_ptr()
        causal.reload_loop_adapters(str(sparse_path))
        _require(qkv_mod.a_t_0.data_ptr() == ptr_qkv and out_mod.a_t_0.data_ptr() == ptr_out,
                 "B4 failed: data_ptr() changed across reload")
        _require(float(torch.max(torch.abs(qkv_mod.a_t_0)).item()) == 0.0 and float(torch.max(torch.abs(qkv_mod.b_t_0)).item()) == 0.0,
                 "B4 failed: stale qkv LoRA slice remained non-zero after dense -> sparse hot-swap")
        _require(abs(float(lm.cd_omega_buf.item()) - 0.08) < 1e-6,
                 "B4 failed: cd_omega_buf not refreshed from sparse.json")

        # B4: reload("none") zeroes all buffers & cd_omega_buf, preserving data_ptr()
        causal.reload_loop_adapters("none")
        _require(float(torch.max(torch.abs(out_mod.a_t_0)).item()) == 0.0 and float(lm.cd_omega_buf.item()) == 0.0,
                 "B4 failed: reload('none') left non-zero adapters or omega")
        out_after_none = lm(ids, pos)
        _require(float(torch.max(torch.abs(out_after_none - out_t1)).item()) < 1e-6,
                 "B4 failed: reload('none') did not restore T=1 identity")

        # B4 + H2 + M1: sparse-init -> dense reload fails closed AND preserves live weights bit-exact!
        causal_sp = LoopedQwen3_5ForCausalLM(vllm_config=VllmConfig(cfg_ns))
        causal_sp.reload_loop_adapters(str(sparse_path))
        lm_sp = causal_sp.model
        lm_sp.eval()
        out_sp_before = lm_sp(ids, pos)
        sp_out_mod = lm_sp.loop_pass_layers[0][0].linear_attn.out_proj
        sp_w_before = sp_out_mod.a_t_0.clone()
        omega_before = float(lm_sp.cd_omega_buf.item())
        topo_blocked = False
        try:
            causal_sp.reload_loop_adapters(str(dense_path))
        except RuntimeError:
            topo_blocked = True
        _require(topo_blocked, "B4 failed: sparse -> dense topology mutation was not blocked on reload")
        _require(float(torch.max(torch.abs(lm_sp(ids, pos) - out_sp_before)).item()) == 0.0,
                 "H2 failed: failed reload altered forward output (non-atomic wipe)!")
        _require(torch.equal(sp_out_mod.a_t_0, sp_w_before) and float(lm_sp.cd_omega_buf.item()) == omega_before,
                 "H2 failed: failed reload mutated live adapter buffers or cd_omega_buf!")

        # H2: missing ckpt path raises FileNotFoundError atomically without zeroing live weights
        missing_failed = False
        try:
            causal_sp.reload_loop_adapters(str(Path(td) / "does_not_exist.safetensors"))
        except FileNotFoundError:
            missing_failed = True
        _require(missing_failed and torch.equal(sp_out_mod.a_t_0, sp_w_before),
                 "H2 failed: missing checkpoint path mutated live buffers!")

        # R2-M2: sync_loop_cd_buffers failure (simulated device mismatch after topology freeze) MUST be atomic (0.0 diff)!
        saved_cd_buf = lm_sp._buffers["cd_omega_buf"]
        saved_cfg = lm_sp.loop_cfg
        lm_sp._buffers["cd_omega_buf"] = types.SimpleNamespace(device=torch.device("cuda:0"), is_meta=False)
        sync_failed = False
        try:
            causal_sp.reload_loop_adapters(str(sparse_path))
        except RuntimeError:
            sync_failed = True
        finally:
            lm_sp._buffers["cd_omega_buf"] = saved_cd_buf
        _require(sync_failed, "R2-M2 failed: device-mismatched cd_omega_buf did not raise RuntimeError")
        _require(
            torch.equal(sp_out_mod.a_t_0, sp_w_before)
            and float(lm_sp.cd_omega_buf.item()) == omega_before
            and lm_sp.loop_cfg is saved_cfg
            and float(torch.max(torch.abs(lm_sp(ids, pos) - out_sp_before)).item()) == 0.0,
            "R2-M2 failed: sync_loop_cd_buffers failure left torn adapter weights or mutated loop_cfg!",
        )

        # R2-L1: refresh_loop_cfg_from_ckpt_json preserves defaults.t_max when .json omits T_max, and handles None cleanly
        from dataclasses import replace as dc_replace  # noqa: E402
        from vllm_looped_qwen38.modeling_looped_qwen3_5 import refresh_loop_cfg_from_ckpt_json  # noqa: E402

        no_tmax_path = Path(td) / "no_tmax.safetensors"
        st_torch.save_file(sparse_t, str(no_tmax_path))
        no_tmax_path.with_suffix(".json").write_text(json.dumps({"version": 2, "loop_config": {"loop_cd_omega": 0.12}}))
        cfg_with_def = dc_replace(lm_sp._init_loop_cfg, t_max=4)
        refresh_loop_cfg_from_ckpt_json(cfg_with_def, str(no_tmax_path), defaults=dc_replace(lm_sp._init_loop_cfg, t_max=4))
        _require(cfg_with_def.t_max == 4, f"R2-L1 failed: expected defaults.t_max=4, got {cfg_with_def.t_max}")
        cfg_no_def = dc_replace(lm_sp._init_loop_cfg, t_max=4)
        refresh_loop_cfg_from_ckpt_json(cfg_no_def, str(no_tmax_path), defaults=dc_replace(lm_sp._init_loop_cfg, t_max=None))
        _require(cfg_no_def.t_max is None, f"R2-L1 failed: expected None when defaults.t_max=None, got {cfg_no_def.t_max}")
        causal_sp.reload_loop_adapters(str(no_tmax_path))
        _require(lm_sp.loop_cfg.t_max is None and bool(torch.isfinite(lm_sp(ids, pos)).all().item()),
                 "R2-L1 failed: reload with omitted T_max=None crashed or mis-clamped")

        # R3-L4: refresh_loop_cfg_from_ckpt_json stages all fields atomically before mutating loop_cfg
        bad_json_path = Path(td) / "bad_meta.safetensors"
        st_torch.save_file(sparse_t, str(bad_json_path))
        bad_json_path.with_suffix(".json").write_text(json.dumps({
            "version": 2,
            "T_max": 7,
            "loop_config": {"lora_alpha": 99.0, "loop_cd_omega": "not-a-float"},
        }))
        cfg_atomic = dc_replace(lm_sp._init_loop_cfg, lora_alpha=12.0, t_max=4, loop_cd_omega=0.15)
        cfg_snap = dc_replace(cfg_atomic)
        cfg_failed = False
        try:
            refresh_loop_cfg_from_ckpt_json(cfg_atomic, str(bad_json_path), defaults=cfg_snap)
        except ValueError:
            cfg_failed = True
        _require(cfg_failed and cfg_atomic == cfg_snap,
                 f"R3-L4 failed: malformed json partially mutated loop_cfg: {cfg_atomic} != {cfg_snap}")

        # R3-M2: First-load _stage rejects width-1 (1, 4) broadcast in Phase 1 before committing any wrappers
        bad_bcast_t = dict(dense_t)
        bad_bcast_t["core_steps.0.layer.linear_attn.out_proj.lora_b"] = torch.ones((1, 4), dtype=torch.float32)
        bad_bcast_path = Path(td) / "bad_bcast.safetensors"
        st_torch.save_file(bad_bcast_t, str(bad_bcast_path))
        causal_bcast = LoopedQwen3_5ForCausalLM(vllm_config=VllmConfig(cfg_ns))
        bcast_rejected = False
        try:
            causal_bcast.reload_loop_adapters(str(bad_bcast_path))
        except ValueError:
            bcast_rejected = True
        _require(
            bcast_rejected
            and (not causal_bcast.model._loop_adapters_loaded)
            and (not causal_bcast.model._loras_topology_frozen)
            and (not isinstance(causal_bcast.model.loop_pass_layers[0][0].linear_attn.out_proj, SlicedLoRALinear)),
            "R3-M2 failed: first-load (1, 4) lora_b broadcast was not rejected atomically in Phase 1!",
        )

        # M1: dense (omega=0.22, thinking=False) -> sparse_nojson refreshes cd_omega_buf & cd_thinking_buf in-place
        dense_nothink_path = Path(td) / "dense_nt.safetensors"
        st_torch.save_file(dense_t, str(dense_nothink_path))
        dense_nothink_path.with_suffix(".json").write_text(json.dumps({
            "version": 2,
            "T_max": 4,
            "loop_config": {"lora_alpha": 32.0, "per_pass_conditioning": True, "loop_cd_omega": 0.22, "loop_cd_thinking": False},
        }))
        sparse_nojson_path = Path(td) / "sparse_nojson.safetensors"
        st_torch.save_file(sparse_t, str(sparse_nojson_path))

        causal_m1 = LoopedQwen3_5ForCausalLM(vllm_config=VllmConfig(cfg_ns))
        ptr_omega = causal_m1.model.cd_omega_buf.data_ptr()
        ptr_think = causal_m1.model.cd_thinking_buf.data_ptr()
        causal_m1.reload_loop_adapters(str(dense_nothink_path))
        _require(abs(float(causal_m1.model.cd_omega_buf.item()) - 0.22) < 1e-6 and float(causal_m1.model.cd_thinking_buf.item()) == 0.0,
                 "M1 setup failed")
        causal_m1.reload_loop_adapters(str(sparse_nojson_path))
        _require(causal_m1.model.cd_omega_buf.data_ptr() == ptr_omega and causal_m1.model.cd_thinking_buf.data_ptr() == ptr_think,
                 "M1 failed: buffer data_ptr changed across reload")
        _require(abs(float(causal_m1.model.cd_omega_buf.item()) - 0.15) < 1e-6 and float(causal_m1.model.cd_thinking_buf.item()) == 1.0,
                 f"M1 failed: stale cd_omega_buf/cd_thinking_buf after reload without json: omega={causal_m1.model.cd_omega_buf.item()}, think={causal_m1.model.cd_thinking_buf.item()}")

        # M2: "none" startup freezes topology so subsequent reload_loop_adapters(dense) fails closed
        causal_none = LoopedQwen3_5ForCausalLM(vllm_config=VllmConfig(cfg_ns))
        causal_none.model.load_loop_adapters()
        _require(causal_none.model._loras_topology_frozen is True, "M2 failed: 'none' startup did not freeze topology")
        none_blocked = False
        try:
            causal_none.reload_loop_adapters(str(dense_path))
        except RuntimeError:
            none_blocked = True
        _require(none_blocked, "M2 failed: post-'none' startup allowed wrapper creation on reload")

        # H4 + H5 + M6: Guard-enabled vLLM mock (outlier_thresh=8.0, riccati_rho_guard=0.58) + mixed-batch thinking_mask + torch.compile(fullgraph=True)
        guard_cfg_ns = _make_qwen35_cfg(
            looped_qwen={
                "num_passes": 4,
                "core_start": 4,
                "core_end": 8,
                "coda_lora_layers": 4,
                "mixer_rank": 8,
                "entry_rank": 8,
                "lora_alpha": 16.0,
                "loop_cd_omega": 0.25,
                "loop_cd_outlier_thresh": 8.0,
                "riccati_rho_guard": 0.58,
                "per_pass_conditioning": True,
                "think_start_token_id": 2,
                "think_end_token_id": 3,
            }
        )
        causal_g = LoopedQwen3_5ForCausalLM(vllm_config=VllmConfig(guard_cfg_ns))
        causal_g.reload_loop_adapters(str(dense_path))
        lm_g = causal_g.model
        lm_g.eval()
        ids_2d = torch.tensor([[1, 2, 5, 3, 9], [10, 11, 12, 13, 14]], dtype=torch.long)
        pos_2d = torch.arange(5, dtype=torch.long).unsqueeze(0).expand(2, 5)
        out_g_auto = lm_g(ids_2d, pos_2d)
        _require(bool(torch.isfinite(out_g_auto).all().item()), "M6 guard-enabled Qwen3_5 output non-finite")
        # Mixed-batch explicit thinking_mask via ForCausalLM.forward (and overriding cd_thinking_buf=0!)
        t_mask_explicit = torch.tensor([[True, True, True, False, False], [False, False, False, False, False]], dtype=torch.bool)
        out_g_masked = causal_g(ids_2d, pos_2d, thinking_mask=t_mask_explicit)
        saved_om = float(lm_g.cd_omega_buf.item())
        causal_g.set_loop_cd_omega(0.0)
        out_g_omega0 = causal_g(ids_2d, pos_2d)
        causal_g.set_loop_cd_omega(saved_om)
        _require(float(torch.max(torch.abs(out_g_masked[1] - out_g_omega0[1])).item()) == 0.0,
                 "H4 failed: non-thinking row in mixed batch was modified by LoopCD!")
        _require(float(torch.max(torch.abs(out_g_masked[0, :3] - out_g_omega0[0, :3])).item()) > 1e-5,
                 "H4 non-vacuity failed: thinking tokens in mixed batch matched omega=0!")

        # R2-H1: explicit thinking_mask overrides set_loop_cd_thinking(False) cleanly
        causal_g.set_loop_cd_thinking(False)
        out_g_override = causal_g(ids_2d, pos_2d, thinking_mask=t_mask_explicit)
        causal_g.set_loop_cd_thinking(True)
        _require(float(torch.max(torch.abs(out_g_override - out_g_masked)).item()) == 0.0,
                 "R2-H1 failed: explicit thinking_mask did not override cd_thinking_buf=0")

        # R2-H1: 1D flattened packed batch boundary isolation (positions == 0 & cu_seqlens) + tagless decode slice
        packed_open = torch.tensor([2, 5, 10, 11], dtype=torch.long)
        packed_pos = torch.tensor([0, 1, 0, 1], dtype=torch.long)
        out_packed_open = causal_g(packed_open, packed_pos)
        causal_g.set_loop_cd_omega(0.0)
        out_packed_open_om0 = causal_g(packed_open, packed_pos)
        causal_g.set_loop_cd_omega(saved_om)
        _require(float(torch.max(torch.abs(out_packed_open[2:] - out_packed_open_om0[2:])).item()) == 0.0,
                 "R2-H1 failed: <think> in seq A bled across boundary into non-thinking seq B!")
        _require(float(torch.max(torch.abs(out_packed_open[:2] - out_packed_open_om0[:2])).item()) > 1e-5,
                 "R2-H1 non-vacuity failed: thinking seq A in packed batch matched omega=0!")

        packed_closed = torch.tensor([2, 5, 3, 10, 11], dtype=torch.long)
        packed_closed_pos = torch.tensor([0, 1, 2, 0, 1], dtype=torch.long)
        out_packed_closed = causal_g(packed_closed, packed_closed_pos)
        causal_g.set_loop_cd_omega(0.0)
        out_packed_closed_om0 = causal_g(packed_closed, packed_closed_pos)
        causal_g.set_loop_cd_omega(saved_om)
        _require(float(torch.max(torch.abs(out_packed_closed[2:] - out_packed_closed_om0[2:])).item()) == 0.0,
                 "R2-H1 failed: seq B or </think> in closed packed batch was mutated")
        _require(float(torch.max(torch.abs(out_packed_closed[:2] - out_packed_closed_om0[:2])).item()) > 1e-5,
                 "R2-H1 non-vacuity failed: thinking prefix in closed packed batch matched omega=0!")

        # Tagless decode continuation slice without explicit thinking_mask must stay gated off (0.0 diff)
        dec_ids = torch.tensor([10, 11], dtype=torch.long)
        dec_pos = torch.tensor([4, 5], dtype=torch.long)
        out_dec = causal_g(dec_ids, dec_pos)
        causal_g.set_loop_cd_omega(0.0)
        out_dec_om0 = causal_g(dec_ids, dec_pos)
        causal_g.set_loop_cd_omega(saved_om)
        _require(float(torch.max(torch.abs(out_dec - out_dec_om0)).item()) == 0.0,
                 "R2-H1 failed: tagless decode continuation slice mutated without tags or explicit mask!")

        # R3-H1: 1D packed decode / mixed prefill+decode with [45, 120], [45, 45], [0, 1, 2, 12] AND ForwardContext query_start_loc
        for pk_ids, pk_pos, n_req_a in (
            (torch.tensor([2, 7], dtype=torch.long), torch.tensor([45, 120], dtype=torch.long), 1),
            (torch.tensor([2, 7], dtype=torch.long), torch.tensor([45, 45], dtype=torch.long), 1),
            (torch.tensor([2, 5, 6, 7], dtype=torch.long), torch.tensor([0, 1, 2, 12], dtype=torch.long), 3),
        ):
            out_pk = causal_g(pk_ids, pk_pos)
            causal_g.set_loop_cd_omega(0.0)
            out_pk_om0 = causal_g(pk_ids, pk_pos)
            causal_g.set_loop_cd_omega(saved_om)
            _require(float(torch.max(torch.abs(out_pk[n_req_a:] - out_pk_om0[n_req_a:])).item()) == 0.0,
                     f"R3-H1 failed: req-B bled for positions={pk_pos.tolist()}")
            _require(float(torch.max(torch.abs(out_pk[:n_req_a] - out_pk_om0[:n_req_a])).item()) > 1e-5,
                     f"R3-H1 non-vacuity failed for positions={pk_pos.tolist()}")

        # R3-H1: Even contiguous positions [45, 46] stay isolated when ForwardContext supplies query_start_loc=[0, 1, 2]
        fc_mod = types.ModuleType("vllm.forward_context")
        fc_mod.get_forward_context = lambda: types.SimpleNamespace(
            attn_metadata={"layers.0": types.SimpleNamespace(query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32))}
        )
        saved_fc = sys.modules.get("vllm.forward_context")
        sys.modules["vllm.forward_context"] = fc_mod
        try:
            pk_contig_ids = torch.tensor([2, 7], dtype=torch.long)
            pk_contig_pos = torch.tensor([45, 46], dtype=torch.long)
            out_fc = causal_g(pk_contig_ids, pk_contig_pos)
            causal_g.set_loop_cd_omega(0.0)
            out_fc_om0 = causal_g(pk_contig_ids, pk_contig_pos)
            causal_g.set_loop_cd_omega(saved_om)
            _require(float(torch.max(torch.abs(out_fc[1:] - out_fc_om0[1:])).item()) == 0.0,
                     "R3-H1 failed: ForwardContext query_start_loc did not isolate [45, 46] req-B")
            _require(float(torch.max(torch.abs(out_fc[:1] - out_fc_om0[:1])).item()) > 1e-5,
                     "R3-H1 non-vacuity failed for ForwardContext [45, 46]")
        finally:
            if saved_fc is None:
                sys.modules.pop("vllm.forward_context", None)
            else:
                sys.modules["vllm.forward_context"] = saved_fc

        # R3-L1: set_loop_cd_omega rejects NaN/inf across model and worker_ext without mutating live buffers
        from vllm_looped_qwen38.worker_ext import LoopedWorkerExtension  # noqa: E402
        wext = LoopedWorkerExtension()
        wext.model = causal_g
        for bad_om in (float("nan"), float("inf"), float("-inf")):
            for setter in (causal_g.set_loop_cd_omega, wext.set_loop_cd_omega):
                om_rejected = False
                try:
                    setter(bad_om)
                except ValueError:
                    om_rejected = True
                _require(om_rejected and float(lm_g.cd_omega_buf.item()) == saved_om,
                         f"R3-L1 failed: {setter} accepted {bad_om!r}")

        # H5 + R2-H1: torch.compile(fullgraph=True, backend="eager") on 2D explicit override, ForCausalLM.forward, & 1D packed batch!
        compiled_lm_fwd = torch.compile(lm_g.forward, fullgraph=True, backend="eager")
        compiled_causal_fwd = torch.compile(causal_g.forward, fullgraph=True, backend="eager")
        causal_g.set_loop_cd_thinking(False)
        out_eager = causal_g(ids_2d, pos_2d, thinking_mask=t_mask_explicit)
        out_comp = compiled_lm_fwd(ids_2d, pos_2d, thinking_mask=t_mask_explicit)
        out_comp_causal = compiled_causal_fwd(ids_2d, pos_2d, thinking_mask=t_mask_explicit)
        causal_g.set_loop_cd_thinking(True)
        _require(float(torch.max(torch.abs(out_eager - out_comp)).item()) < 1e-5,
                 "H5/R2-H1 failed: compiled guard-enabled LoopedQwen3_5Model.forward diverged from eager")
        _require(float(torch.max(torch.abs(out_eager - out_comp_causal)).item()) < 1e-5,
                 "R2-H1 failed: compiled LoopedQwen3_5ForCausalLM.forward diverged from eager")
        out_comp_1d = compiled_lm_fwd(packed_open, packed_pos)
        _require(float(torch.max(torch.abs(out_packed_open - out_comp_1d)).item()) < 1e-5,
                 "R2-H1 failed: compiled 1D packed-batch LoopedQwen3_5Model.forward diverged from eager")

    return {"b3_thinking_gate": True, "b4_zero_and_ptr_safe": True, "b5_tmax_clamp": True, "atomic_reload": True}


def _test_loop_guards() -> dict[str, object]:
    """Verify FP32 outlier mask, Riccati contraction < 0.618034, EchoLock, and torch.compile(fullgraph=True)."""
    # 1. FP32 outlier mask preserves massive outlier channel untouched while extrapolating normal coords
    # Use non-uniform normal coordinates so RMS-matching on active channels preserves non-trivial extrapolation (M5)
    g_out = torch.Generator().manual_seed(19905)
    m_ref = torch.randn(2, 5, 256, generator=g_out, dtype=torch.float32) * 0.8 + 1.0
    m_prev = m_ref + torch.randn(2, 5, 256, generator=g_out, dtype=torch.float32) * 0.5 + 1.0
    m_prev[:, :, 199] = 141.0
    ids = torch.tensor([[10, 100, 20, 101, 30], [40, 50, 60, 70, 80]], dtype=torch.long)
    t_mask = compute_thinking_token_mask(ids, think_start_id=100, think_end_id=101, default_thinking=False)
    _require(t_mask[0].tolist() == [False, True, True, True, False] and not bool(t_mask[1].any().item()),
             f"Unexpected thinking mask: {t_mask.tolist()}")

    # R2-H1 unit tests for compute_thinking_token_mask on 1D packed batches & tagless continuations
    m_closed_1d = compute_thinking_token_mask(
        torch.tensor([2, 5, 3, 10, 11]), 2, 3,
        positions=torch.tensor([0, 1, 2, 0, 1]),
        default_thinking=True,
        include_end_token=False,
    )
    _require(m_closed_1d.tolist() == [True, True, False, True, True],
             f"R2-H1 failed on packed closed+default_thinking=True: {m_closed_1d.tolist()}")
    m_open_1d = compute_thinking_token_mask(
        torch.tensor([2, 5, 10, 11]), 2, 3,
        positions=torch.tensor([0, 1, 0, 1]),
        default_thinking=False,
        include_end_token=False,
    )
    _require(m_open_1d.tolist() == [True, True, False, False],
             f"R2-H1 failed on packed open+default_thinking=False: {m_open_1d.tolist()}")
    m_cu_1d = compute_thinking_token_mask(
        torch.tensor([2, 5, 10, 11]), 2, 3,
        positions=torch.tensor([0, 1, 4, 5]),
        cu_seqlens=torch.tensor([0, 2, 4]),
        default_thinking=True,
        include_end_token=False,
    )
    _require(m_cu_1d.tolist() == [True, True, False, False],
             f"R2-H1 failed on cu_seqlens+continuation decode slice: {m_cu_1d.tolist()}")
    m_cont_1d = compute_thinking_token_mask(
        torch.tensor([10, 11]), 2, 3,
        positions=torch.tensor([4, 5]),
        default_thinking=True,
        include_end_token=False,
    )
    _require(m_cont_1d.tolist() == [False, False],
             f"R2-H1 failed on tagless decode slice default guard: {m_cont_1d.tolist()}")

    # R3-H1: Exact contiguous-sequence boundary rule positions[i] != positions[i-1] + 1 & query_start_loc
    m_jump_1d = compute_thinking_token_mask(
        torch.tensor([2, 7]), 2, 3,
        positions=torch.tensor([45, 120]),
        default_thinking=False,
        include_end_token=False,
    )
    _require(m_jump_1d.tolist() == [True, False], f"R3-H1 failed on [45, 120]: {m_jump_1d.tolist()}")
    m_eq_1d = compute_thinking_token_mask(
        torch.tensor([2, 7]), 2, 3,
        positions=torch.tensor([45, 45]),
        default_thinking=False,
        include_end_token=False,
    )
    _require(m_eq_1d.tolist() == [True, False], f"R3-H1 failed on [45, 45]: {m_eq_1d.tolist()}")
    m_mix_1d = compute_thinking_token_mask(
        torch.tensor([2, 5, 6, 7]), 2, 3,
        positions=torch.tensor([0, 1, 2, 12]),
        default_thinking=False,
        include_end_token=False,
    )
    _require(m_mix_1d.tolist() == [True, True, True, False], f"R3-H1 failed on [0, 1, 2, 12]: {m_mix_1d.tolist()}")
    m_qsl_1d = compute_thinking_token_mask(
        torch.tensor([2, 7]), 2, 3,
        positions=torch.tensor([45, 46]),
        query_start_loc=torch.tensor([0, 1, 2]),
        default_thinking=False,
        include_end_token=False,
    )
    _require(m_qsl_1d.tolist() == [True, False], f"R3-H1 failed on query_start_loc [45, 46]: {m_qsl_1d.tolist()}")

    # R3-L2: Reject unsorted / out-of-range / non-integer cu_seqlens & query_start_loc
    for bad_cu in (
        torch.tensor([0, 3, 2]),
        torch.tensor([-1, 2]),
        torch.tensor([0, 99]),
        torch.tensor([0.0, 2.0]),
    ):
        cu_rejected = False
        try:
            compute_thinking_token_mask(torch.tensor([2, 5, 6, 7]), 2, 3, cu_seqlens=bad_cu)
        except ValueError:
            cu_rejected = True
        _require(cu_rejected, f"R3-L2 failed: invalid cu_seqlens {bad_cu.tolist()} did not raise ValueError")

    # R3-L1: outlier_guarded_loopcd_hidden rejects non-finite Tensor omega
    nan_om_rejected = False
    try:
        outlier_guarded_loopcd_hidden(m_prev, m_ref, omega=torch.tensor([float("nan")]))
    except ValueError:
        nan_om_rejected = True
    _require(nan_om_rejected, "R3-L1 failed: outlier_guarded_loopcd_hidden accepted NaN tensor omega")

    h_out, info = outlier_guarded_loopcd_hidden(
        m_prev, m_ref, omega=0.25, rms_match_enabled=True, outlier_rms_thresh=8.0, thinking=t_mask
    )
    _require(info["outlier_count"] > 0 and info["thinking_gated"] is True, "Outlier/thinking detection failed")
    _require(float(torch.max(torch.abs(h_out[:, :, 199] - 141.0)).item()) == 0.0,
             "FP32 outlier channel was perturbed by LoopCD!")
    _require(float(torch.max(torch.abs(h_out[1] - m_prev[1])).item()) == 0.0,
             "Non-thinking sequence was modified by LoopCD!")
    _require(float(torch.max(torch.abs(h_out[0, 2, :10] - m_prev[0, 2, :10])).item()) > 1e-3,
             "Thinking token normal channels were not extrapolated!")

    # M5: Changing outlier magnitude 141 -> 1410 must NOT distort normal-channel RMS scaling!
    m_prev_huge = m_prev.clone()
    m_prev_huge[:, :, 199] = 1410.0
    h_out_huge, _ = outlier_guarded_loopcd_hidden(
        m_prev_huge, m_ref, omega=0.25, rms_match_enabled=True, outlier_rms_thresh=8.0, thinking=t_mask
    )
    _require(float(torch.max(torch.abs(h_out_huge[:, :, :199] - h_out[:, :, :199])).item()) < 1e-6,
             "M5 failed: outlier magnitude distorted normal-channel RMS scaling!")

    # 2. Riccati orbit damper: passes p < 3 untouched, p >= 3 contractive < 0.618034 with Double-GS QR
    g = torch.Generator().manual_seed(77)
    dim = 64
    q_keep = orthonormalize_double_gs_torch(torch.randn(4, dim, generator=g))
    h_prev = torch.zeros(1, 4, dim, dtype=torch.float32)
    prev_delta = torch.randn(1, 4, dim, generator=g)
    h_cand = h_prev + prev_delta * 2.5

    h_p2, st_p2 = riccati_damp_step(h_prev, h_cand, prev_delta, pass_idx=2, rho_guard=0.58)
    _require(not st_p2.damped and torch.equal(h_p2, h_cand), "Riccati should leave pass_idx=2 untouched")

    h_p3, st_p3 = riccati_damp_step(
        h_prev, h_cand, prev_delta, pass_idx=3, rho_guard=0.58, q_keep=q_keep, contract_keep_scale=0.5
    )
    _require(st_p3.damped and st_p3.rho_hat < RICCATI_RHO_MAX and st_p3.g3_bound <= 2.0,
             f"Riccati p=3 contraction failed: {st_p3}")
    _require(st_p3.keep_subspace_leak <= 1e-7, f"Double-GS QR leak too large: {st_p3.keep_subspace_leak}")

    # M5: Zero prev_delta must contract non-zero step to zero (never bypass!)
    h_zero_d, st_zero_d = riccati_damp_step(
        h_prev, h_prev + 3.0, torch.zeros_like(prev_delta), pass_idx=3, rho_guard=0.58
    )
    _require(st_zero_d.damped and torch.equal(h_zero_d, h_prev) and st_zero_d.rho_hat == 0.0,
             f"M5 failed: zero prev_delta bypassed Riccati damping: {st_zero_d}")

    bad_rho_caught = False
    try:
        riccati_damp_step(h_prev, h_cand, prev_delta, pass_idx=3, rho_guard=0.62)
    except ValueError:
        bad_rho_caught = True
    _require(bad_rho_caught, "Riccati failed to reject rho_guard >= 0.618034")

    # H5: torch.compile(fullgraph=True, backend="eager") across all guard primitives
    def _compiled_guard_fn(mp, mr, hp, hc, pd, tok_ids, tok_pos):
        tm = compute_thinking_token_mask(
            tok_ids, think_start_id=100, think_end_id=101,
            positions=tok_pos, default_thinking=False,
        )
        h_cd, _ = outlier_guarded_loopcd_hidden(mp, mr, omega=0.25, rms_match_enabled=True, outlier_rms_thresh=8.0, thinking=tm)
        h_r, _ = riccati_damp_step(hp, hc, pd, pass_idx=3, rho_guard=0.58, q_keep=q_keep, contract_keep_scale=0.5)
        return h_cd, h_r

    ids_pos = torch.arange(ids.shape[-1], dtype=torch.long).unsqueeze(0).expand_as(ids)
    ids_1d_c = torch.tensor([10, 100, 20, 101, 30, 40, 50], dtype=torch.long)
    pos_1d_c = torch.tensor([0, 1, 2, 3, 4, 0, 1], dtype=torch.long)
    cu_1d_c = torch.tensor([0, 5, 7], dtype=torch.long)
    compiled_tm_1d = torch.compile(
        lambda x, p, c: compute_thinking_token_mask(x, 100, 101, positions=p, cu_seqlens=c, default_thinking=False),
        fullgraph=True,
        backend="eager",
    )
    _require(
        torch.equal(
            compiled_tm_1d(ids_1d_c, pos_1d_c, cu_1d_c),
            compute_thinking_token_mask(ids_1d_c, 100, 101, positions=pos_1d_c, cu_seqlens=cu_1d_c, default_thinking=False),
        ),
        "R2-H1 compiled 1D cu_seqlens compute_thinking_token_mask mismatch",
    )
    compiled_qsl = torch.compile(
        lambda x, p, q: compute_thinking_token_mask(x, 2, 3, positions=p, query_start_loc=q, default_thinking=False, include_end_token=False),
        fullgraph=True,
        backend="eager",
    )
    _require(
        compiled_qsl(torch.tensor([2, 7]), torch.tensor([45, 120]), torch.tensor([0, 1, 2])).tolist() == [True, False],
        "R3-H1 compiled query_start_loc / [45, 120] mismatch",
    )

    compiled_guards = torch.compile(_compiled_guard_fn, fullgraph=True, backend="eager")
    cg_cd, cg_r = compiled_guards(m_prev, m_ref, h_prev, h_cand, prev_delta, ids, ids_pos)
    _require(float(torch.max(torch.abs(cg_cd - h_out)).item()) < 1e-5, "H5 compiled outlier_guarded mismatch")
    _require(float(torch.max(torch.abs(cg_r - h_p3)).item()) < 1e-5, "H5 compiled riccati_damp_step mismatch")

    # 3. EchoLock adaptive halting enforces T_min=2, holds burst hysteresis, and halts early when T < t_max (M5)
    halt_cfg = EchoLockHaltingConfig(t_min=2, t_max=6, tau_sr=0.25, tau_cos=0.80, burst_thresh=0.35, burst_hold_passes=2)
    st = EchoLockHaltingState()
    p_low = torch.ones(128)
    c_low = torch.full((128,), 1.02)
    d1 = norm_gated_echolock_halt(p_low, c_low, passes_run=1, config=halt_cfg, state=st)
    _require(not d1.should_halt, "EchoLock halted below T_min=2!")

    # Spike burst prevents immediate early halt on pass 2, then decays cleanly by pass 4 -> early halt < t_max=6!
    c_burst = torch.full((128,), 1.60)
    d2 = norm_gated_echolock_halt(p_low, c_burst, passes_run=2, config=halt_cfg, state=st)
    _require(not d2.should_halt and st.burst_lock == 2, "EchoLock did not latch burst_lock")
    c_quiet = p_low * 1.01
    c_quiet[42] = 90.0  # outlier spike ignored by sr_clean
    d3 = norm_gated_echolock_halt(p_low, c_quiet, passes_run=3, config=halt_cfg, state=st)
    _require(d3.sr_clean < 0.05 and d3.step_ratio > 0.5 and d3.outlier_count == 1 and not d3.should_halt,
             "Outlier-cleaned sr_clean or burst hold failed")
    c_settled = p_low * 1.01
    d4 = norm_gated_echolock_halt(p_low, c_settled, passes_run=4, config=halt_cfg, state=st)
    _require(d4.should_halt and d4.passes_run < halt_cfg.t_max,
             f"M5 failed: EchoLock did not halt early before t_max after burst decay: {d4}")

    # Direct quiet convergence halts immediately at T_min=2 (< t_max=6)
    st_clean = EchoLockHaltingState()
    _ = norm_gated_echolock_halt(p_low, c_low, passes_run=1, config=halt_cfg, state=st_clean)
    d_min2 = norm_gated_echolock_halt(p_low, c_low, passes_run=2, config=halt_cfg, state=st_clean)
    _require(d_min2.should_halt, f"M5 failed: quiet EchoLock did not halt at T_min=2: {d_min2}")
    return {"outlier_preserved": True, "riccati_rho_p3": round(st_p3.rho_hat, 6), "echolock_t_min2": True, "fullgraph_compile": True}


def _test_form_a_u1_quant() -> dict[str, object]:
    """Verify Had.16.3 exact orthogonality, 4.500 bpw safetensors round-trip, and ActGram-EF SQNR gain."""
    orth = verify_had16_3_orthogonality()
    _require(orth["exact_hth_int"] and orth["max_orth_err_f64"] < 1e-14, f"Had.16.3 failed: {orth}")

    # Synthetic correlated activation slab (dominant shared modes + rank-1 sink channel)
    rng = np.random.default_rng(199001)
    n_tok, k_in, m_out = 512, 128, 64
    u_lat = rng.standard_normal((n_tok, 8))
    proj = rng.standard_normal((8, k_in))
    x_cal_np = u_lat @ proj + 0.08 * rng.standard_normal((n_tok, k_in))
    x_cal_np[:, 0] += 8.0 * u_lat[:, 0]
    x_cal = torch.from_numpy(x_cal_np).to(torch.float64)
    u_eval = rng.standard_normal((n_tok, 8))
    x_eval_np = u_eval @ proj + 0.08 * rng.standard_normal((n_tok, k_in))
    x_eval_np[:, 0] += 8.0 * u_eval[:, 0]
    x_eval = torch.from_numpy(x_eval_np).to(torch.float64)

    h_cal = compute_input_actgram(x_cal)
    h_eval = compute_input_actgram(x_eval)
    w = torch.from_numpy(rng.standard_normal((m_out, k_in)) * 0.25).to(torch.float64)
    w[:, 0] *= 4.0  # concentrated weight/activation sink column

    st_contig = quantize_linear_u1(w, mode="contiguous")
    st_had = quantize_linear_u1(w, mode="had16_3")
    st_u1 = quantize_linear_u1(w, h_cal=h_cal, mode="u1_actgram_ef")

    sqnr_contig = measure_output_sqnr_db(w, dequantize_linear_u1(st_contig), h_eval)
    sqnr_had = measure_output_sqnr_db(w, dequantize_linear_u1(st_had), h_eval)
    sqnr_u1 = measure_output_sqnr_db(w, dequantize_linear_u1(st_u1), h_eval)
    _require(sqnr_u1 > sqnr_had and sqnr_u1 > sqnr_contig,
             f"ActGram-EF SQNR gain failed: u1={sqnr_u1:.3f}, had={sqnr_had:.3f}, contig={sqnr_contig:.3f}")

    # Verify exact 4.500 bpw safetensors round-trip + U1QuantLinear parity + A_16 0-syndrome
    with tempfile.TemporaryDirectory() as td:
        sf_path = save_u1_state_safetensors({"proj": st_u1}, Path(td) / "u1_mock.safetensors")
        loaded = load_u1_state_safetensors(sf_path)
    st_rt = loaded["proj"]
    _, y_int = unpack_u1_group32_45bpw(st_rt.packed_nibbles, st_rt.scales, return_int=True)
    _require(bool(check_a16_syndrome_torch(y_int.reshape(-1, 16)).all().item()), "A_16 syndrome error after round-trip")
    lin = U1QuantLinear(st_rt)
    x_probe = x_eval[:8].float()
    out_lin = lin(x_probe)
    out_ref = x_probe @ dequantize_linear_u1(st_rt, dtype=torch.float32).t()
    _require(float(torch.max(torch.abs(out_lin - out_ref)).item()) < 1e-5, "U1QuantLinear forward mismatch")

    bytes_per_32 = st_rt.packed_nibbles.numel() + st_rt.scales.numel() * 2
    actual_bpw = 8.0 * float(bytes_per_32) / float(m_out * k_in)
    _require(abs(actual_bpw - 4.5) < 1e-9, f"Expected exact 4.500 bpw, got {actual_bpw}")

    fp = estimate_qwen38_27b_u1_footprint()
    _require(fp["bf16_gb"] > 50.0 and 14.0 < fp["u1_total_gb"] < 17.0, f"Unexpected 27B footprint: {fp}")

    # L1: Exactness of A_16 4-quadrant trellis vs brute force over all 2^16 floor/ceil lattice points (200 blocks)
    g_a16 = torch.Generator().manual_seed(19909)
    x_bf = torch.randn(200, 16, generator=g_a16, dtype=torch.float64) * 2.1
    y_trellis = quantize_a16_fast_torch(x_bf).to(torch.float64)
    d_trellis = (x_bf - y_trellis).square().sum(dim=-1)
    # Enumerate all 2^11 = 2048 valid [16,11,4] coset parity patterns
    m16 = torch.arange(65536, dtype=torch.int64)
    bits16 = (m16.unsqueeze(1) >> torch.arange(16, dtype=torch.int64)) & 1
    syn_ok = check_a16_syndrome_torch(bits16)
    valid_bits = bits16[syn_ok]  # [2048, 16]
    e_bf = 2 * torch.round(0.5 * x_bf).to(torch.float64)
    o_bf = 2 * torch.floor(0.5 * x_bf).to(torch.float64) + 1
    de_bf = (x_bf - e_bf).square()
    do_bf = (x_bf - o_bf).square()
    # cost = sum_i de_i + sum_i b_i * (do_i - de_i)
    base_cost = de_bf.sum(dim=-1, keepdim=True)  # [200, 1]
    diff_cost = do_bf - de_bf  # [200, 16]
    all_costs = base_cost + diff_cost @ valid_bits.to(torch.float64).t()  # [200, 2048]
    d_opt = all_costs.min(dim=-1).values
    max_gap = float(torch.max(torch.abs(d_trellis - d_opt)).item())
    _require(max_gap < 1e-11, f"L1 failed: trellis decoder gap vs brute force = {max_gap}")

    # L1: FP16 scale overflow guard rejects extreme amax instead of returning inf/NaN
    overflow_caught = False
    try:
        pack_u1_group32_45bpw(torch.full((2, 32), 5.0e5, dtype=torch.float32))
    except ValueError:
        overflow_caught = True
    _require(overflow_caught, "L1 failed: pack_u1_group32_45bpw did not guard FP16 scale overflow")

    return {
        "sqnr_contig_db": round(sqnr_contig, 3),
        "sqnr_had_db": round(sqnr_had, 3),
        "sqnr_u1_db": round(sqnr_u1, 3),
        "actual_bpw": actual_bpw,
        "qwen38_27b_u1_gb": round(fp["u1_total_gb"], 2),
        "a16_trellis_max_gap": round(max_gap, 12),
    }


def _test_qwen4_guards_and_atomicity() -> dict[str, object]:
    """Verify M6/M2/M3/H2/H4/H5 on LoopedQwen4ExpForCausalLM (guards ON, residual_refine clamp, atomic reload)."""
    with _isolated_mock_vllm():
        q4_mod = sys.modules["vllm.model_executor.models.qwen4_exp"]

        class MockQ4Layer(nn.Module):
            def __init__(self, *, vllm_config, prefix: str = "", layer_idx: int = 0, **_kw):
                super().__init__()
                cfg = vllm_config.model_config.hf_text_config
                h, hc = cfg.hidden_size, cfg.hc_count
                self.layer_type = cfg.layer_types[layer_idx]
                self.attn_hyper_connection = nn.Linear(h * hc, h, bias=False)
                self.mlp_hyper_connection = nn.Linear(h * hc, h, bias=False)
                self.mlp = nn.Module()
                self.mlp.gate = nn.Linear(h, cfg.num_experts, bias=False)
                self.mlp.experts = nn.Parameter(torch.zeros(cfg.num_experts))
                self.mlp.shared_expert_gate = nn.Linear(h, 1, bias=False)
                se = nn.Module()
                se.gate_up_proj = nn.Linear(h, 2 * cfg.shared_expert_intermediate_size, bias=False)
                se.down_proj = nn.Linear(cfg.shared_expert_intermediate_size, h, bias=False)
                self.mlp.shared_expert = se
                if self.layer_type == "linear_attention":
                    la = nn.Module()
                    kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
                    vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
                    la.in_proj_qkvz = nn.Linear(h, 2 * kd + 2 * vd, bias=False)
                    la.in_proj_ba = nn.Linear(h, 2 * cfg.linear_num_value_heads, bias=False)
                    la.out_proj = nn.Linear(vd, h, bias=False)
                    self.linear_attn = la
                else:
                    sa = nn.Module()
                    sa.qkv_proj = nn.Linear(h, cfg.num_attention_heads * cfg.head_dim * 2 + 2 * cfg.num_key_value_heads * cfg.head_dim, bias=False)
                    sa.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, h, bias=False)
                    sa.indexer = nn.Module()
                    self.self_attn = sa

            def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, ple_input_ids=None):
                ax = self.attn_hyper_connection(hidden_states)
                if self.layer_type == "linear_attention":
                    v = self.linear_attn.in_proj_qkvz(ax)[..., : self.linear_attn.out_proj.in_features]
                    ao = self.linear_attn.out_proj(v)
                else:
                    ao = self.self_attn.o_proj(self.self_attn.qkv_proj(ax)[..., : self.self_attn.o_proj.in_features])
                hc = hidden_states.shape[-1] // ao.shape[-1]
                hs = hidden_states + 0.1 * ao.repeat(*([1] * (ao.ndim - 1)), hc)
                mx = self.mlp_hyper_connection(hs)
                g, u = self.mlp.shared_expert.gate_up_proj(mx).chunk(2, dim=-1)
                mo = self.mlp.shared_expert.down_proj(torch.nn.functional.silu(g) * u)
                return hs + 0.1 * mo.repeat(*([1] * (mo.ndim - 1)), hc)

        class MockQ4Model(nn.Module):
            def __init__(self, *, vllm_config, prefix: str = ""):
                super().__init__()
                self.config = vllm_config.model_config.hf_text_config
                h, hc = self.config.hidden_size, self.config.hc_count
                self.embed_tokens = nn.Embedding(self.config.vocab_size, h)
                self.layers = nn.ModuleList(
                    [MockQ4Layer(vllm_config=vllm_config, prefix=f"{prefix}.layers.{i}", layer_idx=i) for i in range(self.config.num_hidden_layers)]
                )
                self.hyper_connection_mixer = nn.Linear(h * hc, h, bias=False)

            def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
                return self.embed_tokens(input_ids)

            def make_empty_intermediate_tensors(self, *a, **kw):
                return {}

        q4_mod.Qwen4ExpDecoderLayer = MockQ4Layer
        q4_mod.Qwen4ExpModel = MockQ4Model
        q4_mod.Qwen4ExpForCausalLM = nn.Module
        q4_mod.Qwen4ExpForConditionalGeneration = nn.Module

        from vllm.config import VllmConfig  # noqa: E402
        from vllm_looped_qwen38.modeling_looped_qwen4_exp import build_qwen4_exp_classes  # noqa: E402

        _, LoopedQ4CausalLM, _ = build_qwen4_exp_classes()
        torch.manual_seed(99)
        q4_cfg = _make_qwen35_cfg(
            hidden_size=16,
            intermediate_size=24,
            linear_num_key_heads=2,
            linear_key_head_dim=4,
            linear_num_value_heads=2,
            linear_value_head_dim=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            hc_count=4,
            num_experts=4,
            shared_expert_intermediate_size=8,
            ple_layer_ids=[],
            looped_qwen={
                "num_passes": 5,
                "core_start": 2,
                "core_end": 4,
                "coda_lora_layers": 2,
                "mixer_rank": 4,
                "entry_rank": 4,
                "mode": "residual_refine",
                "loop_cd_omega": 0.2,
                "loop_cd_outlier_thresh": 8.0,
                "riccati_rho_guard": 0.58,
            },
        )
        causal_q4 = LoopedQ4CausalLM(vllm_config=VllmConfig(q4_cfg))
        with tempfile.TemporaryDirectory() as td:
            g = torch.Generator().manual_seed(1994)
            tensors = {"residual_gates.0": torch.full((64,), 0.25), "residual_gates.1": torch.full((64,), 0.4)}
            for i in range(2):
                mp = f"core_steps.{i}.mixer."
                tensors[f"{mp}norm.weight"] = torch.ones(64)
                tensors[f"{mp}mix_a"] = torch.randn(4, 64, generator=g) * 0.05
                tensors[f"{mp}mix_b"] = torch.randn(64, 4, generator=g) * 0.05
                tensors[f"{mp}gamma"] = torch.full((64,), 0.1)
                tensors[f"{mp}delta_kappa"] = torch.full((64,), 0.02)
                tensors[f"{mp}gamma_pass"] = torch.randn(5, 64, generator=g) * 0.02
                tensors[f"{mp}gamma_rem"] = torch.randn(5, 64, generator=g) * 0.02
                tensors[f"{mp}dkappa_pass"] = torch.randn(5, 64, generator=g) * 0.02
                tensors[f"{mp}dkappa_rem"] = torch.randn(5, 64, generator=g) * 0.02
                tensors[f"core_steps.{i}.layer.mlp.gate.lora_a"] = torch.randn(2, 16, generator=g) * 0.1
                tensors[f"core_steps.{i}.layer.mlp.gate.lora_b"] = torch.randn(4, 2, generator=g) * 0.1

            rr_p = Path(td) / "q4_rr.safetensors"
            st_torch.save_file(tensors, str(rr_p))
            rr_p.with_suffix(".json").write_text(json.dumps({"version": 3, "T_max": 3, "loop_config": {"mode": "residual_refine", "loop_cd_omega": 0.25, "loop_cd_outlier_thresh": 8.0, "riccati_rho_guard": 0.58}}))

            causal_q4.reload_loop_adapters(str(rr_p))
            lm4 = causal_q4.model
            lm4.eval()
            # M3: residual_gates[3] (pass 4) clamped to T_max=3 slot 1 (0.40)
            _require(torch.allclose(lm4.residual_gates[3].gate, torch.full((64,), 0.4)), "M3 failed: Q4 residual_gates not clamped")

            ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
            pos = torch.arange(4, dtype=torch.long).unsqueeze(0).expand(2, 4)
            t_mask = torch.tensor([[True, True, False, False], [False, False, False, False]], dtype=torch.bool)
            out_q4 = causal_q4(ids, pos, thinking_mask=t_mask)
            _require(bool(torch.isfinite(out_q4).all().item()), "M6 Q4 guard-enabled output non-finite")
            causal_q4.set_loop_cd_omega(0.0)
            out_q4_om0 = causal_q4(ids, pos)
            causal_q4.set_loop_cd_omega(0.25)
            _require(float(torch.max(torch.abs(out_q4[1] - out_q4_om0[1])).item()) == 0.0,
                     "H4 failed: Q4 non-thinking row modified by LoopCD")

            # R2-H1: Q4 ForCausalLM.forward explicit thinking_mask overrides set_loop_cd_thinking(False)
            causal_q4.set_loop_cd_thinking(False)
            out_q4_ov = causal_q4(ids, pos, thinking_mask=t_mask)
            causal_q4.set_loop_cd_thinking(True)
            _require(float(torch.max(torch.abs(out_q4_ov - out_q4)).item()) == 0.0,
                     "R2-H1 failed: Q4 explicit thinking_mask did not override cd_thinking_buf=0")

            # H2 + R2-M2: Atomic failure (missing file / bad topology / sync_loop_cd_buffers mismatch) preserves Q4 live state bit-exact
            out_live = causal_q4(ids, pos)
            saved_q4_buf = lm4._buffers["cd_omega_buf"]
            lm4._buffers["cd_omega_buf"] = types.SimpleNamespace(device=torch.device("cuda:0"), is_meta=False)
            q4_sync_failed = False
            try:
                causal_q4.reload_loop_adapters(str(rr_p))
            except RuntimeError:
                q4_sync_failed = True
            finally:
                lm4._buffers["cd_omega_buf"] = saved_q4_buf
            _require(q4_sync_failed and float(torch.max(torch.abs(causal_q4(ids, pos) - out_live)).item()) == 0.0,
                     "R2-M2 failed: Q4 sync_loop_cd_buffers failure mutated live weights!")

            bad_tensors = dict(tensors)
            bad_tensors["core_steps.0.layer.mlp.shared_expert.down_proj.lora_a"] = torch.randn(2, 8)
            bad_tensors["core_steps.0.layer.mlp.shared_expert.down_proj.lora_b"] = torch.randn(16, 2)
            bad_p = Path(td) / "q4_bad_topo.safetensors"
            st_torch.save_file(bad_tensors, str(bad_p))
            q4_blocked = False
            try:
                causal_q4.reload_loop_adapters(str(bad_p))
            except RuntimeError:
                q4_blocked = True
            _require(q4_blocked and float(torch.max(torch.abs(lm4(ids, pos) - out_live)).item()) == 0.0,
                     "H2 failed: Q4 failed reload mutated live weights!")

            # R3-L1: Q4 set_loop_cd_omega rejects NaN/inf
            q4_nan_rejected = False
            try:
                causal_q4.set_loop_cd_omega(float("nan"))
            except ValueError:
                q4_nan_rejected = True
            _require(q4_nan_rejected and abs(float(lm4.cd_omega_buf.item()) - 0.25) < 1e-6,
                     "R3-L1 failed: Q4 accepted NaN omega")

            # R3-H1: Q4 1D packed decode [45, 120] & ForwardContext query_start_loc [45, 46] -> 0.0 req-B diff
            saved_ts, saved_te = lm4.loop_cfg.think_start_token_id, lm4.loop_cfg.think_end_token_id
            lm4.loop_cfg.think_start_token_id, lm4.loop_cfg.think_end_token_id = 2, 3
            try:
                q4_pk = torch.tensor([2, 7], dtype=torch.long)
                q4_pos = torch.tensor([45, 120], dtype=torch.long)
                out_q4_pk = causal_q4(q4_pk, q4_pos)
                causal_q4.set_loop_cd_omega(0.0)
                out_q4_pk0 = causal_q4(q4_pk, q4_pos)
                causal_q4.set_loop_cd_omega(0.25)
                _require(float(torch.max(torch.abs(out_q4_pk[1:] - out_q4_pk0[1:])).item()) == 0.0,
                         "R3-H1 failed: Q4 req-B bled on positions=[45, 120]")
                _require(float(torch.max(torch.abs(out_q4_pk[:1] - out_q4_pk0[:1])).item()) > 1e-5,
                         "R3-H1 Q4 non-vacuity failed")

                fc_q4 = types.ModuleType("vllm.forward_context")
                fc_q4.get_forward_context = lambda: types.SimpleNamespace(
                    attn_metadata={"layers.0": types.SimpleNamespace(query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32))}
                )
                saved_fc4 = sys.modules.get("vllm.forward_context")
                sys.modules["vllm.forward_context"] = fc_q4
                try:
                    out_q4_fc = causal_q4(q4_pk, torch.tensor([45, 46], dtype=torch.long))
                    causal_q4.set_loop_cd_omega(0.0)
                    out_q4_fc0 = causal_q4(q4_pk, torch.tensor([45, 46], dtype=torch.long))
                    causal_q4.set_loop_cd_omega(0.25)
                    _require(float(torch.max(torch.abs(out_q4_fc[1:] - out_q4_fc0[1:])).item()) == 0.0,
                             "R3-H1 failed: Q4 ForwardContext query_start_loc did not isolate [45, 46]")
                finally:
                    if saved_fc4 is None:
                        sys.modules.pop("vllm.forward_context", None)
                    else:
                        sys.modules["vllm.forward_context"] = saved_fc4
            finally:
                lm4.loop_cfg.think_start_token_id, lm4.loop_cfg.think_end_token_id = saved_ts, saved_te

            # R3-M2: Q4 first-load (1, 2) broadcast rejected in Phase 1 before committing wrappers
            bad_q4_t = dict(tensors)
            bad_q4_t["core_steps.0.layer.mlp.gate.lora_b"] = torch.ones((1, 2), dtype=torch.float32)
            bad_q4_p = Path(td) / "q4_bad_bcast.safetensors"
            st_torch.save_file(bad_q4_t, str(bad_q4_p))
            causal_q4_bcast = LoopedQ4CausalLM(vllm_config=VllmConfig(q4_cfg))
            q4_bcast_rejected = False
            try:
                causal_q4_bcast.reload_loop_adapters(str(bad_q4_p))
            except ValueError:
                q4_bcast_rejected = True
            _require(
                q4_bcast_rejected
                and (not causal_q4_bcast.model._loop_adapters_loaded)
                and (not isinstance(causal_q4_bcast.model.loop_pass_layers[0][0].mlp.gate, SlicedLoRALinear)),
                "R3-M2 failed: Q4 first-load (1, 2) broadcast was not rejected in Phase 1!",
            )

        # M2: Q4 "none" startup freezes topology
        causal_q4_none = LoopedQ4CausalLM(vllm_config=VllmConfig(q4_cfg))
        causal_q4_none.model.load_loop_adapters()
        _require(causal_q4_none.model._loras_topology_frozen is True, "M2 failed on LoopedQwen4ExpModel")
    return {"q4_guards_and_atomicity": True}


def test_loop_guards_and_compat_suite() -> None:
    _test_b1_and_mlx_compat()
    _test_b2_b6_hygiene_and_cli()
    _test_b3_b4_b5_vllm_runtime()
    _test_qwen4_guards_and_atomicity()
    _test_loop_guards()
    _test_form_a_u1_quant()


def main() -> None:
    report = {
        "b1_and_mlx": _test_b1_and_mlx_compat(),
        "b2_b6_hygiene": _test_b2_b6_hygiene_and_cli(),
        "b3_b4_b5_vllm": _test_b3_b4_b5_vllm_runtime(),
        "qwen4_guards": _test_qwen4_guards_and_atomicity(),
        "loop_guards": _test_loop_guards(),
        "form_a_u1": _test_form_a_u1_quant(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
