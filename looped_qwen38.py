"""Looped Qwen3.8-27B v2: coding-focused recurrent-depth wrapper around the
frozen quantized/BF16 MLX checkpoint, with native MTP and DFlash2 hooks.

Default 64-layer structure (16 hybrid macro-blocks of 3x Gated DeltaNet + 1x Full Attn):

    prelude  layers  0..23   (6 macro-blocks, run once, frozen)
    core     layers 24..39   (4 macro-blocks, run T times)
    coda     layers 40..63   (6 macro-blocks, run once, frozen + optional LoRA)

Key v2 upgrades over Gate 3/4:
1. ``gated_workspace`` recurrence: carries the full 5120-d core state ``s_{p-1}``
   across passes via a zero-initialised RMS-matched anchor interpolation gate
   plus low-rank cross-pass mixing, avoiding the 64-rank reset bottleneck that
   collapsed T >= 3 to a fixed point while keeping exact step-0 bit-identity.
2. ``(pass_idx, remaining_passes)`` conditioning across entry gates, mixers, and
   LoRA rank scales (pure functional MLX tensor indexing, safe under
   ``mlx.nn.utils.checkpoint`` recomputation).
3. Routing + output LoRA on both Full Attention (``q/k/v/o``) and Gated DeltaNet
   (``in_proj_qkv``, ``in_proj_b``, ``in_proj_a``, ``out_proj``) plus MLP
   (``up_proj``, ``down_proj``), with a zero-cast ``bfloat16`` fast path in
   ``eval()`` mode.
4. Memory-frugal training hooks: ``compute_stem`` / ``forward_from_stem`` detach
   the 40-layer frozen stem (prelude + pass-0 core) from autograd and reuse
   ``s_0`` for ``T=1`` KL reference logits; ``logit_slice`` slices target token
   positions *before* ``lm_head``.
5. First-class speculative decoding hooks: ``return_hidden`` for Qwen3.8's
   native MTP head and ``capture_layers`` (e.g. ``[5, 19, 33, 47, 61]``) with
   optional residual feature bridges for ``DFlash2``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint as checkpoint_module
from mlx.utils import tree_flatten

from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, KVCache

DFLASH2_DEFAULT_LAYERS: Tuple[int, ...] = (5, 19, 33, 47, 61)


def _linear_dims(mod: nn.Module) -> Tuple[int, int]:
    """Infer ``(in_dims, out_dims)`` from ``nn.Linear`` or ``nn.QuantizedLinear``."""
    out_dims = int(mod.weight.shape[0])
    bits = getattr(mod, "bits", None)
    if bits is not None:
        in_dims = (int(mod.weight.shape[1]) * 32) // int(bits)
    else:
        in_dims = int(mod.weight.shape[1])
    return in_dims, out_dims


def _rms_match(src: mx.array, ref: mx.array, eps: float = 1e-6) -> mx.array:
    """Match per-token RMS norm of ``src`` to ``ref`` in FP32."""
    src_rms = mx.sqrt(mx.mean(src * src, axis=-1, keepdims=True) + eps)
    ref_rms = mx.sqrt(mx.mean(ref * ref, axis=-1, keepdims=True) + eps)
    return src * (ref_rms / src_rms)


_DELTA_SCAN_CACHE: Dict[int, Any] = {}
_ORIG_GATED_DELTA_OPS: Any = None
_ORIG_GATED_DELTA_UPDATE: Any = None


def _solve_unit_tril_batched(L: mx.array) -> mx.array:
    """Invert ``(I + L)`` where ``L [..., C, C]`` is strictly lower triangular
    (``C`` a power of 2, ``C >= 2``) via ``O(log C)`` 2x2 block recursion.

    Every intermediate block is a true contractive sub-chunk inverse, avoiding
    power-series growth on collinear keys while staying 100% in GPU matmuls.
    """
    C = int(L.shape[-1])
    prefix = L.shape[:-2]
    n_blk = C // 2
    b_offs = mx.arange(n_blk)[:, None] * 2 + mx.arange(2)[None, :]
    L_blk = L[..., b_offs[:, :, None], b_offs[:, None, :]]
    l10 = L_blk[..., 1:2, 0:1]
    z = mx.zeros_like(l10)
    o = mx.ones_like(l10)
    inv = mx.concatenate(
        [mx.concatenate([o, z], axis=-1), mx.concatenate([-l10, o], axis=-1)],
        axis=-2,
    )
    b = 2
    while b < C:
        n_next = C // (2 * b)
        inv = inv.reshape(*prefix, n_next, 2, b, b)
        T00_inv = inv[..., 0, :, :]
        T11_inv = inv[..., 1, :, :]
        r_idx = mx.arange(n_next)[:, None] * (2 * b) + b + mx.arange(b)[None, :]
        c_idx = mx.arange(n_next)[:, None] * (2 * b) + mx.arange(b)[None, :]
        L10 = L[..., r_idx[:, :, None], c_idx[:, None, :]]
        BL = -(T11_inv @ (L10 @ T00_inv))
        TR = mx.zeros_like(BL)
        inv = mx.concatenate(
            [
                mx.concatenate([T00_inv, TR], axis=-1),
                mx.concatenate([BL, T11_inv], axis=-1),
            ],
            axis=-2,
        )
        b *= 2
    return inv.squeeze(-3)


def _make_checkpointed_delta_scan(chunk_len: int):
    def _wy_scan_logg(q_c, k_c, v_c, log_g_c, beta_c, state):
        orig_dtype = q_c.dtype
        C = int(q_c.shape[1])
        q = q_c.transpose(0, 2, 1, 3).astype(mx.float32)
        k = k_c.transpose(0, 2, 1, 3).astype(mx.float32)
        v = v_c.transpose(0, 2, 1, 3).astype(mx.float32)
        log_g = mx.minimum(log_g_c.transpose(0, 2, 1).astype(mx.float32), 0.0)
        beta = beta_c.transpose(0, 2, 1).astype(mx.float32)

        csum = mx.cumsum(log_g, axis=-1)

        idx = mx.arange(C)
        strict_tril = idx[:, None] > idx[None, :]
        incl_tril = idx[:, None] >= idx[None, :]

        diff = csum[..., :, None] - csum[..., None, :]
        Gamma_strict = mx.exp(mx.where(strict_tril, diff, -1e30))
        Gamma_incl = mx.exp(mx.where(incl_tril, diff, -1e30))
        gamma_init = mx.exp(csum)[..., :, None]

        kk = k @ k.swapaxes(-1, -2)
        L = beta[..., :, None] * Gamma_strict * kk
        inv_I_plus_L = _solve_unit_tril_batched(L)

        sk = k @ state.swapaxes(-1, -2)
        rhs = beta[..., :, None] * (v - gamma_init * sk)
        delta = inv_I_plus_L @ rhs

        sq = q @ state.swapaxes(-1, -2)
        qk = q @ k.swapaxes(-1, -2)
        y = gamma_init * sq + (Gamma_incl * qk) @ delta

        decay_end = mx.exp(csum[..., -1:])[..., None]
        w_end = mx.exp(mx.minimum(csum[..., -1:] - csum, 0.0))[..., :, None]
        new_state = decay_end * state + (w_end * delta).swapaxes(-1, -2) @ k
        return y.transpose(0, 2, 1, 3).astype(orig_dtype), new_state

    return mx.checkpoint(_wy_scan_logg)


def _next_pow2_ge2(n: int) -> int:
    p = 2
    while p < n:
        p *= 2
    return p


def _run_wy_chunked_from_logg(q, k, v, log_g, beta, state, cs: int):
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    if (rf := Hv // Hk) > 1:
        q = mx.repeat(q, rf, -2)
        k = mx.repeat(k, rf, -2)
    ys = []
    pos = 0
    while pos + cs <= T:
        fn = _DELTA_SCAN_CACHE.get(cs)
        if fn is None:
            fn = _make_checkpointed_delta_scan(cs)
            _DELTA_SCAN_CACHE[cs] = fn
        y_c, state = fn(
            q[:, pos : pos + cs],
            k[:, pos : pos + cs],
            v[:, pos : pos + cs],
            log_g[:, pos : pos + cs],
            beta[:, pos : pos + cs],
            state,
        )
        ys.append(y_c)
        pos += cs

    if pos < T:
        rem = T - pos
        p2 = _next_pow2_ge2(rem)
        fn = _DELTA_SCAN_CACHE.get(p2)
        if fn is None:
            fn = _make_checkpointed_delta_scan(p2)
            _DELTA_SCAN_CACHE[p2] = fn
        if p2 == rem:
            y_r, state = fn(
                q[:, pos:], k[:, pos:], v[:, pos:], log_g[:, pos:], beta[:, pos:], state
            )
            ys.append(y_r)
        else:
            pad = p2 - rem
            q_p = mx.pad(q[:, pos:], [(0, 0), (0, pad), (0, 0), (0, 0)])
            k_p = mx.pad(k[:, pos:], [(0, 0), (0, pad), (0, 0), (0, 0)])
            v_p = mx.pad(v[:, pos:], [(0, 0), (0, pad), (0, 0), (0, 0)])
            # Identity decay in log space is log(1.0) == 0.0; beta == 0.0 leaves state unchanged
            lg_p = mx.pad(log_g[:, pos:], [(0, 0), (0, pad), (0, 0)], constant_values=0.0)
            b_p = mx.pad(beta[:, pos:], [(0, 0), (0, pad), (0, 0)], constant_values=0.0)
            y_p, state = fn(q_p, k_p, v_p, lg_p, b_p, state)
            ys.append(y_p[:, :rem])

    return mx.concatenate(ys, axis=1), state


def install_chunked_gated_delta_training(chunk_size: int = 64) -> None:
    """Patch ``gated_delta_update`` / ``gated_delta_ops`` with a checkpointed
    log-space WY matrix-parallel chunk scan (~12x faster than sequential token
    loops, immune to ``exp -> log`` float32 underflow ``1/g`` NaNs, and bounded
    in activation memory).
    """
    global _ORIG_GATED_DELTA_OPS, _ORIG_GATED_DELTA_UPDATE
    import mlx_lm.models.gated_delta as gd
    import mlx_lm.models.qwen3_5 as q35

    if _ORIG_GATED_DELTA_OPS is None:
        _ORIG_GATED_DELTA_OPS = gd.gated_delta_ops
    if _ORIG_GATED_DELTA_UPDATE is None:
        _ORIG_GATED_DELTA_UPDATE = gd.gated_delta_update

    orig_ops = _ORIG_GATED_DELTA_OPS
    orig_update = _ORIG_GATED_DELTA_UPDATE
    cs = _next_pow2_ge2(max(8, int(chunk_size)))

    def _chunked_gated_delta_ops(q, k, v, g, beta, state=None, mask=None):
        if g.ndim != 3 or q.shape[1] < 1:
            return orig_ops(q, k, v, g, beta, state, mask)
        # Safe floor 1e-12 prevents 1/g > FLT_MAX in VJP when called with pre-exponentiated g
        log_g = mx.log(mx.maximum(g.astype(mx.float32), 1e-12))
        if mask is not None:
            m3 = mask[..., None]
            m4 = mask[..., None, None]
            log_g = mx.where(m3, log_g, 0.0)
            beta = mx.where(m3, beta, 0.0)
            q = mx.where(m4, q, 0)
        return _run_wy_chunked_from_logg(q, k, v, log_g, beta, state, cs)

    def _chunked_gated_delta_update(
        q, k, v, a, b, A_log, dt_bias, state=None, mask=None, use_kernel: bool = True
    ):
        # Preserve exact fused Metal kernel fast path during eval() / inference / stem
        if use_kernel and mx.default_device() == mx.gpu and mx.metal.is_available():
            return orig_update(
                q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=True
            )
        if a.ndim != 3 or q.shape[1] < 1:
            return orig_update(
                q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=False
            )
        beta = mx.sigmoid(b)
        # Compute log_g directly in FP32 without exp() -> log() underflow!
        log_g = -mx.exp(A_log.astype(mx.float32)) * nn.softplus(
            a.astype(mx.float32) + dt_bias.astype(mx.float32)
        )
        if mask is not None:
            m3 = mask[..., None]
            m4 = mask[..., None, None]
            log_g = mx.where(m3, log_g, 0.0)
            beta = mx.where(m3, beta, 0.0)
            q = mx.where(m4, q, 0)
        return _run_wy_chunked_from_logg(q, k, v, log_g, beta, state, cs)

    gd.gated_delta_ops = _chunked_gated_delta_ops
    gd.gated_delta_update = _chunked_gated_delta_update
    q35.gated_delta_update = _chunked_gated_delta_update


def reset_runtime_state(*, restore_patches: bool = True) -> None:
    """Clear module-level caches and optionally undo ``install_chunked_*``.

    The training patch is process-global.  Tests and multi-experiment drivers
    should call this between runs so a chunked-scan patch or cached scan
    closure cannot leak into a later configuration.
    """
    global _ORIG_GATED_DELTA_OPS, _ORIG_GATED_DELTA_UPDATE
    _DELTA_SCAN_CACHE.clear()
    if restore_patches and _ORIG_GATED_DELTA_OPS is not None:
        import mlx_lm.models.gated_delta as gd
        import mlx_lm.models.qwen3_5 as q35

        gd.gated_delta_ops = _ORIG_GATED_DELTA_OPS
        gd.gated_delta_update = _ORIG_GATED_DELTA_UPDATE
        q35.gated_delta_update = _ORIG_GATED_DELTA_UPDATE
    _ORIG_GATED_DELTA_OPS = None
    _ORIG_GATED_DELTA_UPDATE = None


def runtime_state() -> Dict[str, Any]:
    """Introspect the process-global patch/cache state (for tests and doctor)."""
    return {
        "delta_scan_cache_entries": len(_DELTA_SCAN_CACHE),
        "chunked_patch_installed": _ORIG_GATED_DELTA_OPS is not None,
    }


@dataclass
class LoopConfig:
    core_start: int = 24
    core_end: int = 40
    num_passes: int = 2
    mode: str = "gated_workspace"  # "gated_workspace" | "anchor_reset" | "residual_refine"
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"  # "routing_and_out" | "out_only"
    coda_lora_rank: int = 16
    coda_lora_layers: int = 12
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    enable_dflash_bridges: bool = False
    deep_supervision: bool = True
    grad_checkpoint: bool = True
    max_passes: int = 8
    t_max: Optional[int] = None
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "prev"        # "prev" (m_{T-2}) | "first" (m_0)
    loop_cd_rms_match: bool = True
    loop_cd_thinking: bool = True
    delta_rms_match: bool = False
    anchor_dropout: float = 0.0
    control_t1: bool = False

    def __post_init__(self):
        if self.core_start <= 0 or self.core_start >= self.core_end:
            raise ValueError("require 0 < core_start < core_end")
        if self.num_passes < 1:
            raise ValueError("num_passes must be >= 1")
        if self.mode not in ("gated_workspace", "anchor_reset", "residual_refine"):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.lora_targets not in ("routing_and_out", "out_only"):
            raise ValueError(f"unknown lora_targets {self.lora_targets!r}")
        if self.num_passes > self.max_passes:
            raise ValueError("num_passes exceeds max_passes")
        if self.max_passes < 2:
            raise ValueError("max_passes must be >= 2")

    @property
    def max_trained_slot(self) -> Optional[int]:
        return max(0, int(self.t_max) - 2) if (self.t_max is not None and int(self.t_max) >= 2) else None

    @classmethod
    def from_metadata(cls, meta: dict, **overrides) -> "LoopConfig":
        """Build ``LoopConfig`` from a ``ckpt_*.json`` dict, preserving exact
        v1 Gate 3/4 layout when ``"version"`` is absent.
        """
        raw_lc = meta.get("loop_config")
        lc = dict(raw_lc) if isinstance(raw_lc, dict) else dict(meta)
        if meta.get("version", 1) < 2:
            lc.setdefault("lora_targets", "out_only")
            lc.setdefault("per_pass_conditioning", False)
            lc.setdefault("lora_alpha", 0.0)  # v1 used unscaled LoRA (scale = 1.0)
            lc.setdefault("fp32_lora_eval", True)
        raw_tmax = lc.pop("T_max", None)
        if raw_tmax is None and "T_max" in meta:
            raw_tmax = meta["T_max"]
        if raw_tmax is not None and lc.get("t_max") is None:
            lc["t_max"] = int(raw_tmax)
        lc.update(overrides)
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in lc.items() if k in valid_fields}
        return cls(**filtered)


class LoRALinear(nn.Module):
    """Frozen (possibly quantized) linear + rank-r delta with ``B = 0`` init.

    Supports pure-tensor ``(pass_idx, rem_idx)`` rank modulation so deeper
    passes can specialize without breaking ``mlx.nn.utils.checkpoint`` backward
    recomputation, and uses a cast-free ``x.dtype`` fast path during ``eval()``.
    """

    def __init__(
        self,
        base: nn.Module,
        in_dims: int,
        out_dims: int,
        rank: int,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
        fp32_eval: bool = False,
    ):
        super().__init__()
        self.base = base
        eff_rank = min(rank, in_dims, out_dims) if rank > 0 else 0
        self.rank = eff_rank
        self.scale = (
            (alpha / float(eff_rank)) if (eff_rank > 0 and alpha > 0.0) else (1.0 if eff_rank > 0 else 0.0)
        )
        self.fp32_eval = bool(fp32_eval)
        self.lora_a = (
            mx.random.normal((eff_rank, in_dims)) * (1.0 / math.sqrt(in_dims))
        ).astype(mx.float32)
        self.lora_b = mx.zeros((out_dims, eff_rank), dtype=mx.float32)
        self.has_pass_gates = bool(max_extra_passes > 0 and eff_rank > 0)
        if self.has_pass_gates:
            self.pass_delta = mx.zeros((max_extra_passes, eff_rank), dtype=mx.float32)
            self.rem_delta = mx.zeros((max_extra_passes, eff_rank), dtype=mx.float32)
        self._active = True
        self._p_idx: Optional[int] = None
        self._rem_idx: Optional[int] = None
        self._max_slot: Optional[int] = None

    def set_active(self, active: bool):
        self._active = active

    def _clamp_slot(self, idx: int) -> int:
        cap = int(self.pass_delta.shape[0]) - 1
        if self._max_slot is not None:
            cap = min(cap, max(0, int(self._max_slot)))
        return max(0, min(int(idx), cap))

    def set_pass_context(
        self, p_idx: Optional[int] = None, rem_idx: Optional[int] = None, max_slot: Optional[int] = None
    ):
        self._p_idx = int(p_idx) if p_idx is not None else None
        self._rem_idx = int(rem_idx) if rem_idx is not None else None
        self._max_slot = int(max_slot) if max_slot is not None else None

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        if not self._active or self.rank <= 0:
            return y

        if self.training or self.fp32_eval:
            h = x.astype(mx.float32) @ self.lora_a.T
            if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
                pi = self._clamp_slot(self._p_idx)
                ri = self._clamp_slot(self._rem_idx)
                gate = 1.0 + self.pass_delta[pi] + self.rem_delta[ri]
                h = h * gate
            delta = h @ self.lora_b.T
            if self.scale != 1.0:
                delta = delta * self.scale
            return y + delta.astype(y.dtype)

        # Eval fast path: avoid upcasting wide activations (e.g. MLP intermediate) to FP32.
        dt = x.dtype
        h = x @ self.lora_a.astype(dt).T
        if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
            pi = self._clamp_slot(self._p_idx)
            ri = self._clamp_slot(self._rem_idx)
            gate = (
                1.0 + self.pass_delta[pi] + self.rem_delta[ri]
            ).astype(dt)
            h = h * gate
        delta = h @ (self.lora_b * self.scale).astype(dt).T
        return y + delta


class WorkspaceEntry(nn.Module):
    """Zero-init full-width anchor-grounded recurrent entry gate for pass p >= 1.

    At pass p >= 1 with remaining passes r = T - 1 - p:
        s_hat = rms_match(norm_s(s_{p-1}), anchor)
        delta = B(A([norm_s(s_{p-1}), norm_a(anchor)]))
        x_0^{(p)} = anchor + g_state(p, r) * (s_hat - anchor) + g_mix(p, r) * delta

    At init, ``g_state = 0`` and ``g_mix = 0``, so ``x_0^{(p)} == anchor``
    bit-exactly (preserving Gate 1 identity across all T), while ``s_hat - anchor``
    is immediately full-rank (5120-d) so ``dL/dg_state != 0`` on step 0.
    """

    def __init__(
        self,
        hidden: int,
        rank: int,
        max_extra_passes: int,
        delta_rms_match: bool = False,
    ):
        super().__init__()
        self.delta_rms_match = bool(delta_rms_match)
        self.norm_s = nn.RMSNorm(hidden)
        self.norm_a = nn.RMSNorm(hidden)
        eff_rank = min(rank, hidden)
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.entry_a = (
            mx.random.normal((eff_rank, hidden * 2)) * (1.0 / math.sqrt(hidden * 2))
        ).astype(mx.float32)
        self.entry_b = (mx.random.normal((hidden, eff_rank)) * b_scale).astype(mx.float32)

        self.g_state_base = mx.zeros((hidden,), dtype=mx.float32)
        self.g_mix_base = mx.zeros((hidden,), dtype=mx.float32)
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.g_state_pass = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.g_state_rem = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.g_mix_pass = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.g_mix_rem = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)

    def __call__(
        self,
        anchor: mx.array,
        s_prev: mx.array,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
        force_carry: bool = False,
    ) -> mx.array:
        af = anchor.astype(mx.float32)
        sf = s_prev.astype(mx.float32)
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        ref_af = mx.stop_gradient(af) if self.delta_rms_match else af
        s_hat = _rms_match(ns, ref_af)

        cat = mx.concatenate([ns, na], axis=-1)
        delta = (cat @ self.entry_a.T) @ self.entry_b.T

        gs = self.g_state_base
        gm = self.g_mix_base
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = int(self.g_state_pass.shape[0]) - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            gs = gs + self.g_state_pass[pi] + self.g_state_rem[ri]
            gm = gm + self.g_mix_pass[pi] + self.g_mix_rem[ri]

        # Clamp effective state interpolation to [-1, 1] softly via tanh around 0
        # while preserving exact 0 at init and linear slope 1 near 0.
        gs_eff = mx.ones_like(gs) if force_carry else mx.tanh(gs)
        if self.delta_rms_match:
            delta_scaled = _rms_match(delta, ref_af)
            out = af + gs_eff * (s_hat - af) + mx.tanh(gm) * delta_scaled
        else:
            out = af + gs_eff * (s_hat - af) + gm * delta
        return out.astype(anchor.dtype)


class CrossPassMixer(nn.Module):
    """Zero-initialised FP32 low-rank cross-pass message from pass p-1.

    Uses ``delta_kappa = 0`` (multiplier ``1 + delta_kappa``) so decoupled
    weight decay never shrinks the frozen residual stream toward zero.
    """

    def __init__(
        self,
        hidden: int,
        rank: int,
        max_extra_passes: int = 0,
        delta_rms_match: bool = False,
    ):
        super().__init__()
        self.delta_rms_match = bool(delta_rms_match)
        self.norm = nn.RMSNorm(hidden)
        eff_rank = min(rank, hidden)
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.mix_a = (
            mx.random.normal((eff_rank, hidden)) * (1.0 / math.sqrt(hidden))
        ).astype(mx.float32)
        self.mix_b = (mx.random.normal((hidden, eff_rank)) * b_scale).astype(mx.float32)
        self.gamma = mx.zeros((hidden,), dtype=mx.float32)
        self.delta_kappa = mx.zeros((hidden,), dtype=mx.float32)
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.gamma_pass = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.gamma_rem = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.dkappa_pass = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.dkappa_rem = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)

    def __call__(
        self,
        x: mx.array,
        m_prev: mx.array,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> mx.array:
        u = self.norm(m_prev.astype(mx.float32))
        delta = (u @ self.mix_a.T) @ self.mix_b.T
        xf = x.astype(mx.float32)
        g = self.gamma
        dk = self.delta_kappa
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = int(self.gamma_pass.shape[0]) - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            g = g + self.gamma_pass[pi] + self.gamma_rem[ri]
            dk = dk + self.dkappa_pass[pi] + self.dkappa_rem[ri]
        if self.delta_rms_match:
            delta_scaled = _rms_match(delta, mx.stop_gradient(xf))
            out = xf + mx.tanh(dk) * xf + mx.tanh(g) * delta_scaled
        else:
            out = xf + dk * xf + g * delta
        return out.astype(x.dtype)


class ResidualTapBridge(nn.Module):
    """Zero-initialised low-rank residual projector to keep DFlash2 hidden taps
    aligned with the stock target representation space when needed.
    """

    def __init__(self, hidden: int, rank: int = 64):
        super().__init__()
        self.norm = nn.RMSNorm(hidden)
        r = min(rank, hidden)
        self.proj_a = (
            mx.random.normal((r, hidden)) * (1.0 / math.sqrt(hidden))
        ).astype(mx.float32)
        self.proj_b = mx.zeros((hidden, r), dtype=mx.float32)

    def __call__(self, h: mx.array) -> mx.array:
        u = self.norm(h.astype(mx.float32))
        delta = (u @ self.proj_a.T) @ self.proj_b.T
        return h + delta.astype(h.dtype)


class CoreStep(nn.Module):
    """One core layer for pass p >= 1: binds pass context, runs mixer, then layer."""

    def __init__(self, layer: nn.Module, mixer: CrossPassMixer, loras: List[LoRALinear]):
        super().__init__()
        self.layer = layer
        self.mixer = mixer
        self._loras = loras

    def bind_pass_context(
        self, p_idx: Optional[int], rem_idx: Optional[int], max_slot: Optional[int] = None
    ):
        for lora in self._loras:
            lora.set_pass_context(p_idx, rem_idx, max_slot=max_slot)

    def __call__(
        self,
        x: mx.array,
        m_prev: mx.array,
        p_idx: int,
        rem_idx: int,
        fa_mask=None,
        ssm_mask=None,
        cache=None,
        max_slot: Optional[int] = None,
    ):
        # Re-bind inside __call__ so checkpoint recomputation in backward always
        # restores the exact (p_idx, rem_idx) integers of the pass being recomputed.
        self.bind_pass_context(p_idx, rem_idx, max_slot=max_slot)
        mask = ssm_mask if self.layer.is_linear else fa_mask
        mixed = self.mixer(x, m_prev, p_idx, rem_idx, max_slot=max_slot)
        return self.layer(mixed, mask=mask, cache=cache)


class LoopedQwen38(nn.Module):
    def __init__(self, base: nn.Module, cfg: LoopConfig):
        super().__init__()
        base.freeze()
        self.cfg = cfg
        self._base_ref = base
        lm = base.language_model if hasattr(base, "language_model") else base
        text = lm.model
        self.args = lm.args
        self.embed_tokens = text.embed_tokens
        self.norm = text.norm
        self.lm_head = getattr(lm, "lm_head", None)
        self.mtp: Optional[nn.Module] = getattr(lm, "mtp", getattr(base, "mtp", None))
        self.mtp_hidden_state_mode: str = "pre_norm"

        n_total = len(text.layers)
        interval = getattr(self.args, "full_attention_interval", 4)
        if cfg.core_start % interval or cfg.core_end % interval:
            raise ValueError(
                f"core_start/core_end must be multiples of full_attention_interval={interval}"
            )
        if not (0 < cfg.core_start < cfg.core_end < n_total):
            raise ValueError(
                f"require 0 < core_start < core_end < {n_total} (got {cfg.core_start}..{cfg.core_end})"
            )

        hidden = self.args.hidden_size
        max_extra = (cfg.max_passes - 1) if cfg.per_pass_conditioning else 0

        self.prelude = list(text.layers[: cfg.core_start])
        raw_core = list(text.layers[cfg.core_start : cfg.core_end])
        self.coda = list(text.layers[cfg.core_end :])

        self.ablate_adapters = False
        self._core_loras: List[LoRALinear] = []
        self._coda_loras: List[LoRALinear] = []
        self._wrapped_records: List[Tuple[nn.Module, str, LoRALinear]] = []

        self.workspace_entry = (
            WorkspaceEntry(hidden, cfg.entry_rank, max_extra, delta_rms_match=cfg.delta_rms_match)
            if cfg.mode == "gated_workspace"
            else None
        )

        steps: List[CoreStep] = []
        for layer in raw_core:
            layer_loras = self._wrap_layer_lora(
                layer, cfg.lora_rank, cfg.lora_alpha, cfg.lora_targets, max_extra
            )
            self._core_loras.extend(layer_loras)
            steps.append(
                CoreStep(
                    layer,
                    CrossPassMixer(hidden, cfg.mixer_rank, max_extra, delta_rms_match=cfg.delta_rms_match),
                    layer_loras,
                )
            )
        self.core_steps = steps

        self._coda_lora_count = min(cfg.coda_lora_layers, len(self.coda))
        for layer in self.coda[: self._coda_lora_count]:
            coda_loras = self._wrap_layer_lora(
                layer,
                cfg.coda_lora_rank,
                cfg.lora_alpha,
                cfg.lora_targets,
                max_extra_passes=0,
            )
            self._coda_loras.extend(coda_loras)

        self.residual_gates = (
            [mx.zeros((hidden,), dtype=mx.float32) for _ in range(cfg.max_passes - 1)]
            if cfg.mode == "residual_refine"
            else []
        )

        # Optional zero-init tap bridges for post-hoc DFlash2 alignment
        self.dflash_bridges: Dict[str, ResidualTapBridge] = {}
        if cfg.enable_dflash_bridges:
            for lid in sorted(set(DFLASH2_DEFAULT_LAYERS) | set(range(cfg.core_start, n_total))):
                if cfg.core_start <= lid < n_total:
                    self.dflash_bridges[f"layer_{lid}"] = ResidualTapBridge(hidden)

    # ------------------------------------------------------------------ setup
    def _wrap_proj(
        self,
        owner: nn.Module,
        attr: str,
        rank: int,
        alpha: float,
        max_extra_passes: int,
    ) -> Optional[LoRALinear]:
        proj = getattr(owner, attr, None)
        if proj is None or rank <= 0:
            return None
        if isinstance(proj, LoRALinear):
            proj = proj.base
        in_dims, out_dims = _linear_dims(proj)
        wrapped = LoRALinear(
            proj,
            in_dims=in_dims,
            out_dims=out_dims,
            rank=rank,
            alpha=alpha,
            max_extra_passes=max_extra_passes,
            fp32_eval=self.cfg.fp32_lora_eval,
        )
        setattr(owner, attr, wrapped)
        self._wrapped_records.append((owner, attr, wrapped))
        return wrapped

    def _wrap_layer_lora(
        self,
        layer: nn.Module,
        rank: int,
        alpha: float,
        targets: str,
        max_extra_passes: int,
    ) -> List[LoRALinear]:
        created: List[LoRALinear] = []
        if rank <= 0:
            return created

        if layer.is_linear:
            la = layer.linear_attn
            names = (
                ("in_proj_qkv", "in_proj_qkvz", "in_proj_b", "in_proj_a", "in_proj_ba", "out_proj")
                if targets == "routing_and_out"
                else ("out_proj",)
            )
            for name in names:
                mod = self._wrap_proj(la, name, rank, alpha, max_extra_passes)
                if mod is not None:
                    created.append(mod)
        else:
            sa = layer.self_attn
            names = (
                ("q_proj", "k_proj", "v_proj", "o_proj")
                if targets == "routing_and_out"
                else ("o_proj",)
            )
            for name in names:
                mod = self._wrap_proj(sa, name, rank, alpha, max_extra_passes)
                if mod is not None:
                    created.append(mod)

        mlp_names = (
            ("up_proj", "down_proj") if targets == "routing_and_out" else ("down_proj",)
        )
        for name in mlp_names:
            mod = self._wrap_proj(layer.mlp, name, rank, alpha, max_extra_passes)
            if mod is not None:
                created.append(mod)
        return created

    @classmethod
    def from_pretrained(cls, model_path: str, cfg: LoopConfig):
        from mlx_lm import load

        base, tokenizer = load(model_path)
        base.freeze()
        return cls(base, cfg), tokenizer

    # ------------------------------------------------------------------ caches
    @staticmethod
    def _new_cache_for(layers) -> List[Any]:
        return [
            ArraysCache(size=2) if layer.is_linear else KVCache() for layer in layers
        ]

    def make_loop_cache(
        self, num_passes: Optional[int] = None, *, control_t1: Optional[bool] = None
    ) -> List[Any]:
        use_ctrl = self.cfg.control_t1 if control_t1 is None else bool(control_t1)
        T = 1 if use_ctrl else (self.cfg.num_passes if num_passes is None else num_passes)
        cache = self._new_cache_for(self.prelude)
        for _ in range(T):
            cache.extend(self._new_cache_for(self.core_layers))
        cache.extend(self._new_cache_for(self.coda))
        return cache

    def make_cache(self) -> List[Any]:
        return self.make_loop_cache()

    def make_mtp_cache(self) -> Optional[List[Any]]:
        if self.mtp is None:
            return None
        return [KVCache() for _ in self.mtp.layers]

    @property
    def core_layers(self):
        return [step.layer for step in self.core_steps]

    @property
    def layers(self):
        return self.prelude + self.core_layers + self.coda

    def cache_slots(self, num_passes: Optional[int] = None) -> int:
        T = self.cfg.num_passes if num_passes is None else num_passes
        return len(self.prelude) + T * len(self.core_layers) + len(self.coda)

    def _split_cache(self, cache, T: int):
        n_pre = len(self.prelude)
        n_core = len(self.core_layers)
        n_coda = len(self.coda)
        expected = n_pre + T * n_core + n_coda
        if len(cache) != expected:
            raise ValueError(
                f"cache has {len(cache)} slots, expected {expected} "
                f"(prelude {n_pre} + {T} x core {n_core} + coda {n_coda})"
            )
        pre = cache[:n_pre]
        core = [
            cache[n_pre + p * n_core : n_pre + (p + 1) * n_core] for p in range(T)
        ]
        coda = cache[n_pre + T * n_core :]
        return pre, core, coda

    # ----------------------------------------------------------------- forward
    @staticmethod
    def _masks(h: mx.array, layers, caches):
        fa_cache = ssm_cache = None
        for layer, cache in zip(layers, caches):
            if layer.is_linear:
                if ssm_cache is None:
                    ssm_cache = cache
            elif fa_cache is None:
                fa_cache = cache
        return create_attention_mask(h, fa_cache), create_ssm_mask(h, ssm_cache)

    def _run_group(
        self,
        h: mx.array,
        layers,
        caches,
        ckpt: bool = False,
        base_layer_idx: int = 0,
        capture_set: Optional[set] = None,
        captured: Optional[Dict[int, mx.array]] = None,
    ):
        fa_mask, ssm_mask = self._masks(h, layers, caches)
        for i, (layer, cache) in enumerate(zip(layers, caches)):
            mask = ssm_mask if layer.is_linear else fa_mask
            if ckpt:
                h = checkpoint_module(layer)(h, mask, cache)
            else:
                h = layer(h, mask=mask, cache=cache)
            lid = base_layer_idx + i
            if capture_set is not None and lid in capture_set and captured is not None:
                bridge = self.dflash_bridges.get(f"layer_{lid}")
                captured[lid] = bridge(h) if bridge is not None else h
        return h

    def _set_core_lora_active(self, active: bool):
        for lora in self._core_loras:
            lora.set_active(active)
            if not active:
                lora.set_pass_context(None, None)

    def _set_coda_lora_active(self, active: bool):
        for lora in self._coda_loras:
            lora.set_active(active)

    def unwrap_lora(self):
        """Restore the original frozen projections so the base model is pristine."""
        for owner, attr, wrapped in reversed(self._wrapped_records):
            setattr(owner, attr, wrapped.base)
        self._wrapped_records.clear()
        self._core_loras.clear()
        self._coda_loras.clear()

    def _project_logits(self, normed: mx.array) -> mx.array:
        if getattr(self.args, "tie_word_embeddings", False) or self.lm_head is None:
            return self.embed_tokens.as_linear(normed)
        return self.lm_head(normed)

    def chunked_lm_ce_loss(
        self,
        normed_h: mx.array,
        targets: mx.array,
        chunk_size: int = 128,
    ) -> mx.array:
        """Compute cross-entropy over ``self._project_logits(normed_h)`` in
        checkpointed token slices so ``[L, 248320]`` FP32 logits are never
        materialized across the full sequence at once.
        """
        L = int(normed_h.shape[1])
        if L <= 0:
            return mx.array(0.0, dtype=mx.float32)

        def _slice_ce(h_c: mx.array, t_c: mx.array) -> mx.array:
            lg_c = self._project_logits(h_c)
            return nn.losses.cross_entropy(
                lg_c.reshape(-1, lg_c.shape[-1]),
                mx.stop_gradient(t_c).reshape(-1),
            ).sum()

        ckpt_ce = mx.checkpoint(_slice_ce)
        total = mx.array(0.0, dtype=mx.float32)
        pos = 0
        cs = max(16, int(chunk_size))
        while pos < L:
            end = min(pos + cs, L)
            total = total + ckpt_ce(normed_h[:, pos:end, :], targets[:, pos:end])
            pos = end
        return total / float(L * int(normed_h.shape[0]))

    def compute_prelude(
        self,
        tokens: Optional[mx.array] = None,
        input_embeddings: Optional[mx.array] = None,
        capture_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[mx.array, Dict[int, mx.array]]:
        """Run the 100%-frozen 24-layer prelude outside autograd (used by standalone T=1 LoRA)."""
        was_training = self.training
        if was_training:
            self.eval()
        try:
            cap_set = set(capture_layers) if capture_layers else None
            captured: Dict[int, mx.array] = {}
            h = input_embeddings if input_embeddings is not None else self.embed_tokens(tokens)
            h = self._run_group(
                h,
                self.prelude,
                [None] * len(self.prelude),
                ckpt=False,
                base_layer_idx=0,
                capture_set=cap_set,
                captured=captured,
            )
            anchor = mx.stop_gradient(h)
            captured = {k: mx.stop_gradient(v) for k, v in captured.items()}
            return anchor, captured
        finally:
            if was_training:
                self.train()

    def forward_control_t1(
        self,
        anchor: mx.array,
        *,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        return_hidden: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
        prelude_captured: Optional[Dict[int, mx.array]] = None,
    ):
        """Execute 1 single 64-layer pass (Prelude -> Core[LoRA ON, p_idx=0, rem_idx=0] -> Coda[LoRA ON])
        with WorkspaceEntry and CrossPassMixers completely bypassed (inter-pass channel shut).
        """
        cfg = self.cfg
        ckpt = bool(self.training and cfg.grad_checkpoint)
        max_slot = cfg.max_trained_slot
        cap_set = set(capture_layers) if capture_layers else None
        captured: Dict[int, mx.array] = dict(prelude_captured or {})

        self._set_core_lora_active(True)
        for step in self.core_steps:
            step.bind_pass_context(0, 0, max_slot=max_slot)

        def _make_t1_core_runner(step_obj: CoreStep, mask_arg):
            def _fn(x_in: mx.array):
                step_obj.bind_pass_context(0, 0, max_slot=max_slot)
                return step_obj.layer(x_in, mask=mask_arg, cache=None)
            return _fn

        fa_mask, ssm_mask = self._masks(anchor, self.core_layers, [None] * len(self.core_layers))
        out = anchor
        for i, step in enumerate(self.core_steps):
            mask = ssm_mask if step.layer.is_linear else fa_mask
            if ckpt:
                out = mx.checkpoint(_make_t1_core_runner(step, mask))(out)
            else:
                step.bind_pass_context(0, 0, max_slot=max_slot)
                out = step.layer(out, mask=mask, cache=None)
            lid = cfg.core_start + i
            if cap_set is not None and lid in cap_set:
                bridge = self.dflash_bridges.get(f"layer_{lid}")
                captured[lid] = bridge(out) if bridge is not None else out

        self._set_coda_lora_active(True)
        logits, hidden_out = self._head(
            out,
            coda_caches=None,
            ckpt=ckpt,
            logit_slice=logit_slice,
            skip_lm_head=skip_lm_head,
            return_hidden=return_hidden,
            capture_set=cap_set,
            captured=captured,
        )
        return self._pack_outputs(
            logits,
            hidden_out=hidden_out if return_hidden else None,
            captured=captured if capture_layers is not None else None,
        )

    def compute_stem(
        self,
        tokens: Optional[mx.array] = None,
        input_embeddings: Optional[mx.array] = None,
        capture_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[mx.array, mx.array, Dict[int, mx.array]]:
        """Run the 100%-frozen stem (embed + prelude + pass-0 core) with LoRA off.

        Temporarily switches to ``eval()`` so all 30 frozen ``GatedDeltaNet``
        layers execute the fused Metal ``gated_delta_kernel`` instead of an
        unrolled Python loop.
        """
        was_training = self.training
        if was_training:
            self.eval()
        try:
            cap_set = set(capture_layers) if capture_layers else None
            captured: Dict[int, mx.array] = {}
            h = input_embeddings if input_embeddings is not None else self.embed_tokens(tokens)
            h = self._run_group(
                h,
                self.prelude,
                [None] * len(self.prelude),
                ckpt=False,
                base_layer_idx=0,
                capture_set=cap_set,
                captured=captured,
            )
            anchor = mx.stop_gradient(h)
            self._set_core_lora_active(False)
            s0 = self._run_group(
                anchor,
                self.core_layers,
                [None] * len(self.core_layers),
                ckpt=False,
                base_layer_idx=self.cfg.core_start,
                capture_set=cap_set,
                captured=captured,
            )
            s0 = mx.stop_gradient(s0)
            captured = {k: mx.stop_gradient(v) for k, v in captured.items()}
            return anchor, s0, captured
        finally:
            if was_training:
                self.train()

    def head_from_core(
        self,
        core_out: mx.array,
        *,
        ablate_coda_lora: bool = False,
        ckpt: bool = False,
        logit_slice: Optional[slice] = None,
        return_hidden: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
    ):
        """Run coda + final norm + lm_head on a given core state."""
        was_training = self.training
        # When used for frozen T=1 reference outside autograd, use fused Metal kernel
        use_fast_eval = bool(was_training and ablate_coda_lora and not ckpt)
        if use_fast_eval:
            self.eval()
        try:
            cap_set = set(capture_layers) if capture_layers else None
            captured: Dict[int, mx.array] = {}
            self._set_coda_lora_active(not ablate_coda_lora)
            logits, hidden_out = self._head(
                core_out,
                coda_caches=None,
                ckpt=ckpt,
                logit_slice=logit_slice,
                return_hidden=return_hidden,
                capture_set=cap_set,
                captured=captured,
            )
        finally:
            if use_fast_eval:
                self.train()
        if capture_layers is not None and return_hidden:
            return logits, hidden_out, captured
        if capture_layers is not None:
            return logits, captured
        if return_hidden:
            return logits, hidden_out
        return logits

    def forward_from_stem(
        self,
        anchor: mx.array,
        s0: mx.array,
        *,
        num_passes: Optional[int] = None,
        deep_supervision: Optional[bool] = None,
        decode_passes: Optional[Sequence[int]] = None,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        return_core: bool = False,
        return_hidden: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
        stem_captured: Optional[Dict[int, mx.array]] = None,
        ablate_adapters: Optional[bool] = None,
        anchor_only: bool = False,
        force_carry: bool = False,
    ):
        """Execute passes ``p = 1..T-1`` + coda starting from precomputed ``(anchor, s0)``."""
        cfg = self.cfg
        ablate = self.ablate_adapters if ablate_adapters is None else ablate_adapters
        T = cfg.num_passes if num_passes is None else num_passes
        if T > cfg.max_passes:
            raise ValueError(f"T={T} > max_passes={cfg.max_passes}")
        ds = cfg.deep_supervision if deep_supervision is None else deep_supervision
        ds = bool(ds and T > 1)
        ckpt = bool(self.training and cfg.grad_checkpoint)

        cap_set = set(capture_layers) if capture_layers else None
        captured: Dict[int, mx.array] = dict(stem_captured or {})

        core_outs: List[mx.array] = [s0]
        m_prev = s0
        if T > 1:
            self._set_core_lora_active(not ablate)
            for p in range(1, T):
                p_idx = p - 1
                rem_idx = T - 1 - p
                is_last_pass = p == T - 1
                pass_cap = cap_set if is_last_pass else None

                out = self._run_core_pass(
                    anchor=anchor,
                    m_prev=m_prev,
                    p=p,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    pass_caches=[None] * len(self.core_layers),
                    ckpt=ckpt,
                    ablate=ablate,
                    anchor_only=anchor_only,
                    force_carry=force_carry,
                    capture_set=pass_cap,
                    captured=captured,
                )
                core_outs.append(out)
                m_prev = out

        self._set_coda_lora_active(T > 1 and not ablate)
        if ds:
            keep = None if decode_passes is None else set(decode_passes)
            logits = []
            last_hidden = None
            for p, o in enumerate(core_outs):
                if keep is not None and p not in keep:
                    logits.append(None)
                    continue
                is_final = p == T - 1
                lg, hid = self._head(
                    o,
                    coda_caches=None,
                    ckpt=ckpt,
                    logit_slice=logit_slice,
                    skip_lm_head=skip_lm_head,
                    return_hidden=return_hidden and is_final,
                    capture_set=cap_set if is_final else None,
                    captured=captured if is_final else None,
                )
                logits.append(lg)
                if is_final:
                    last_hidden = hid
            hidden_out = last_hidden
        else:
            logits, hidden_out = self._head(
                self._apply_loop_cd(core_outs),
                coda_caches=None,
                ckpt=ckpt,
                logit_slice=logit_slice,
                skip_lm_head=skip_lm_head,
                return_hidden=return_hidden,
                capture_set=cap_set,
                captured=captured,
            )

        return self._pack_outputs(
            logits,
            core_outs=core_outs if return_core else None,
            hidden_out=hidden_out if return_hidden else None,
            captured=captured if capture_layers is not None else None,
        )

    def _run_core_pass(
        self,
        *,
        anchor: mx.array,
        m_prev: mx.array,
        p: int,
        p_idx: int,
        rem_idx: int,
        pass_caches: List[Any],
        ckpt: bool,
        ablate: bool,
        anchor_only: bool = False,
        force_carry: bool = False,
        capture_set: Optional[set] = None,
        captured: Optional[Dict[int, mx.array]] = None,
    ) -> mx.array:
        cfg = self.cfg
        max_slot = cfg.max_trained_slot
        if anchor_only:
            x = anchor
        elif cfg.mode == "gated_workspace":
            if ablate:
                x = anchor
            elif ckpt and self.workspace_entry is not None:
                x = checkpoint_module(self.workspace_entry)(
                    anchor, m_prev, p_idx, rem_idx, max_slot, force_carry
                )
            else:
                x = self.workspace_entry(
                    anchor, m_prev, p_idx, rem_idx, max_slot=max_slot, force_carry=force_carry
                )
        elif cfg.mode == "anchor_reset":
            x = anchor
        else:  # residual_refine
            x = m_prev

        fa_mask, ssm_mask = self._masks(x, self.core_layers, pass_caches)
        out = x
        for i, (step, step_cache) in enumerate(zip(self.core_steps, pass_caches)):
            if ablate:
                mask = ssm_mask if step.layer.is_linear else fa_mask
                out = step.layer(out, mask=mask, cache=step_cache)
            elif anchor_only:
                mask = ssm_mask if step.layer.is_linear else fa_mask
                step.bind_pass_context(p_idx, rem_idx, max_slot=max_slot)
                out = step.layer(out, mask=mask, cache=step_cache)
            elif ckpt:
                out = checkpoint_module(step)(
                    out, m_prev, p_idx, rem_idx, fa_mask, ssm_mask, step_cache, max_slot
                )
            else:
                out = step(out, m_prev, p_idx, rem_idx, fa_mask, ssm_mask, step_cache, max_slot=max_slot)

            lid = cfg.core_start + i
            if capture_set is not None and lid in capture_set and captured is not None:
                bridge = self.dflash_bridges.get(f"layer_{lid}")
                captured[lid] = bridge(out) if bridge is not None else out

        if cfg.mode == "residual_refine" and not ablate:
            rg_idx = p - 1
            if max_slot is not None:
                rg_idx = min(rg_idx, max(0, int(max_slot)))
            rg_idx = max(0, min(rg_idx, len(self.residual_gates) - 1))
            g = self.residual_gates[rg_idx]
            xf = m_prev.astype(mx.float32)
            out = (xf + g * (out.astype(mx.float32) - xf)).astype(out.dtype)
        return out

    def forward(
        self,
        tokens: Optional[mx.array] = None,
        cache: Optional[List[Any]] = None,
        num_passes: Optional[int] = None,
        input_embeddings: Optional[mx.array] = None,
        deep_supervision: Optional[bool] = None,
        return_core: bool = False,
        return_hidden: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
        logit_slice: Optional[slice] = None,
        cache_prelude: bool = False,
        decode_passes: Optional[Sequence[int]] = None,
        cut_frozen: bool = True,
        ablate_adapters: Optional[bool] = None,
        control_t1: Optional[bool] = None,
    ):
        cfg = self.cfg
        ablate = self.ablate_adapters if ablate_adapters is None else ablate_adapters
        use_ctrl = cfg.control_t1 if control_t1 is None else bool(control_t1)
        if use_ctrl:
            if cache_prelude and cache is None:
                anchor, pre_cap = self.compute_prelude(
                    tokens=tokens,
                    input_embeddings=input_embeddings,
                    capture_layers=[l for l in capture_layers if l < cfg.core_start]
                    if capture_layers is not None
                    else None,
                )
                return self.forward_control_t1(
                    anchor,
                    logit_slice=logit_slice,
                    return_hidden=return_hidden,
                    capture_layers=capture_layers,
                    prelude_captured=pre_cap,
                )
            pre_c, core_c, coda_c = (
                self._split_cache(cache, 1) if cache is not None else (None, None, None)
            )
            cap_set = set(capture_layers) if capture_layers else None
            captured: Dict[int, mx.array] = {}
            h = input_embeddings if input_embeddings is not None else self.embed_tokens(tokens)
            h = self._run_group(
                h,
                self.prelude,
                pre_c or [None] * len(self.prelude),
                ckpt=False,
                base_layer_idx=0,
                capture_set=cap_set,
                captured=captured,
            )
            if self.training and cut_frozen:
                h = mx.stop_gradient(h)
            self._set_core_lora_active(not ablate)
            max_slot = cfg.max_trained_slot
            for step in self.core_steps:
                step.bind_pass_context(0, 0, max_slot=max_slot)
            pass_caches = core_c[0] if core_c is not None else [None] * len(self.core_layers)
            out_core = self._run_group(
                h,
                self.core_layers,
                pass_caches,
                ckpt=bool(self.training and cfg.grad_checkpoint and cache is None),
                base_layer_idx=cfg.core_start,
                capture_set=cap_set,
                captured=captured,
            )
            self._set_coda_lora_active(not ablate)
            logits, hidden_out = self._head(
                out_core,
                coda_c,
                bool(self.training and cfg.grad_checkpoint and cache is None),
                logit_slice=logit_slice,
                return_hidden=return_hidden,
                capture_set=cap_set,
                captured=captured,
            )
            return self._pack_outputs(
                logits,
                core_outs=[out_core] if return_core else None,
                hidden_out=hidden_out if return_hidden else None,
                captured=captured if capture_layers is not None else None,
            )

        T = cfg.num_passes if num_passes is None else num_passes
        if T > cfg.max_passes:
            raise ValueError(f"T={T} > max_passes={cfg.max_passes}")

        # When cache_prelude=True and uncached, execute the 40-layer frozen stem
        # outside the gradient tape and resume from (anchor, s0).
        if cache_prelude and cache is None:
            anchor, s0, stem_cap = self.compute_stem(
                tokens=tokens,
                input_embeddings=input_embeddings,
                capture_layers=capture_layers if T == 1 else (
                    [l for l in capture_layers if l < cfg.core_start]
                    if capture_layers is not None
                    else None
                ),
            )
            return self.forward_from_stem(
                anchor,
                s0,
                num_passes=T,
                deep_supervision=deep_supervision,
                decode_passes=decode_passes,
                logit_slice=logit_slice,
                return_core=return_core,
                return_hidden=return_hidden,
                capture_layers=capture_layers,
                stem_captured=stem_cap,
                ablate_adapters=ablate,
            )

        ds = cfg.deep_supervision if deep_supervision is None else deep_supervision
        ds = bool(ds and T > 1 and cache is None)
        if cache is not None:
            pre_c, core_c, coda_c = self._split_cache(cache, T)
        else:
            pre_c = core_c = coda_c = None

        cap_set = set(capture_layers) if capture_layers else None
        captured: Dict[int, mx.array] = {}

        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(tokens)

        ckpt = bool(self.training and cfg.grad_checkpoint and cache is None)
        h = self._run_group(
            h,
            self.prelude,
            pre_c or [None] * len(self.prelude),
            ckpt=False,
            base_layer_idx=0,
            capture_set=cap_set,
            captured=captured,
        )
        if self.training and cut_frozen:
            h = mx.stop_gradient(h)
        anchor = h

        core_outs: List[mx.array] = []
        m_prev = None
        for p in range(T):
            pass_caches = (
                core_c[p] if core_c is not None else [None] * len(self.core_layers)
            )
            is_last_pass = p == T - 1
            pass_cap = cap_set if is_last_pass else None

            if p == 0:
                self._set_core_lora_active(False)
                out = self._run_group(
                    anchor,
                    self.core_layers,
                    pass_caches,
                    ckpt=False,
                    base_layer_idx=cfg.core_start,
                    capture_set=pass_cap,
                    captured=captured,
                )
                if self.training and cut_frozen:
                    out = mx.stop_gradient(out)
            else:
                self._set_core_lora_active(not ablate)
                out = self._run_core_pass(
                    anchor=anchor,
                    m_prev=m_prev,
                    p=p,
                    p_idx=p - 1,
                    rem_idx=T - 1 - p,
                    pass_caches=pass_caches,
                    ckpt=ckpt,
                    ablate=ablate,
                    capture_set=pass_cap,
                    captured=captured,
                )
            core_outs.append(out)
            m_prev = out

        self._set_coda_lora_active(T > 1 and not ablate)
        if ds:
            keep = None if decode_passes is None else set(decode_passes)
            logits = []
            last_hidden = None
            for p, o in enumerate(core_outs):
                if keep is not None and p not in keep:
                    logits.append(None)
                    continue
                is_final = p == T - 1
                lg, hid = self._head(
                    o,
                    coda_c,
                    ckpt,
                    logit_slice=logit_slice,
                    return_hidden=return_hidden and is_final,
                    capture_set=cap_set if is_final else None,
                    captured=captured if is_final else None,
                )
                logits.append(lg)
                if is_final:
                    last_hidden = hid
            hidden_out = last_hidden
        else:
            logits, hidden_out = self._head(
                self._apply_loop_cd(core_outs),
                coda_c,
                ckpt,
                logit_slice=logit_slice,
                return_hidden=return_hidden,
                capture_set=cap_set,
                captured=captured,
            )

        return self._pack_outputs(
            logits,
            core_outs=core_outs if return_core else None,
            hidden_out=hidden_out if return_hidden else None,
            captured=captured if capture_layers is not None else None,
        )

    def _apply_loop_cd(
        self, core_outs: List[mx.array], *, thinking: Optional[bool] = None
    ) -> mx.array:
        """Optional inference-time LoopCD-Hidden (arXiv:2610.02185) before Coda L40..63."""
        final = core_outs[-1]
        is_thinking = self.cfg.loop_cd_thinking if thinking is None else bool(thinking)
        if self.training or not is_thinking or len(core_outs) < 2 or self.cfg.loop_cd_omega == 0.0:
            return final
        ref = core_outs[0] if self.cfg.loop_cd_ref == "first" else core_outs[-2]
        mf = final.astype(mx.float32)
        rf = ref.astype(mx.float32)
        h_cd = mf + float(self.cfg.loop_cd_omega) * (mf - rf)
        if self.cfg.loop_cd_rms_match:
            h_cd = _rms_match(h_cd, mf)
        return h_cd.astype(final.dtype)

    @staticmethod
    def _pack_outputs(logits, *, core_outs=None, hidden_out=None, captured=None):
        extras = []
        if core_outs is not None:
            extras.append(core_outs)
        if hidden_out is not None:
            extras.append(hidden_out)
        if captured is not None:
            extras.append(captured)
        if not extras:
            return logits
        return (logits, *extras)

    def _head(
        self,
        h: mx.array,
        coda_caches,
        ckpt: bool,
        *,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        return_hidden: bool = False,
        capture_set: Optional[set] = None,
        captured: Optional[Dict[int, mx.array]] = None,
    ) -> Tuple[mx.array, Optional[mx.array]]:
        caches = coda_caches if coda_caches is not None else [None] * len(self.coda)
        h = self._run_group(
            h,
            self.coda,
            caches,
            ckpt=ckpt,
            base_layer_idx=self.cfg.core_end,
            capture_set=capture_set,
            captured=captured,
        )
        h_sliced = h if logit_slice is None else h[:, logit_slice, :]
        normed = self.norm(h_sliced)
        out = normed if skip_lm_head else self._project_logits(normed)
        if not return_hidden:
            return out, None
        full_normed = normed if logit_slice is None else self.norm(h)
        hid = h if self.mtp_hidden_state_mode == "pre_norm" else full_normed
        return out, hid

    def mtp_forward(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        mtp_cache: Optional[List[Any]] = None,
        *,
        return_normed: bool = False,
    ) -> mx.array:
        """Predict token ``t+2`` from target hidden state ``h_t`` + token ``t+1``."""
        if self.mtp is None:
            raise RuntimeError("No MTP module attached; call attach_mtp() first.")
        input_embeds = mx.stop_gradient(self.embed_tokens(mx.stop_gradient(next_token_ids)))
        e = self.mtp.pre_fc_norm_embedding(input_embeds)
        h = self.mtp.pre_fc_norm_hidden(hidden_states.astype(input_embeds.dtype))
        # Qwen3.5 / DeepSeek-V3 order: [embedding, hidden]
        x = self.mtp.fc(mx.concatenate([e, h], axis=-1))
        use_ckpt = bool(self.training and self.cfg.grad_checkpoint and mtp_cache is None)
        for i, layer in enumerate(self.mtp.layers):
            c = mtp_cache[i] if mtp_cache is not None else None
            mask = create_attention_mask(x, c)
            if use_ckpt:
                x = checkpoint_module(layer)(x, mask, c)
            else:
                x = layer(x, mask=mask, cache=c)
        x = self.mtp.norm(x)
        return x if return_normed else self._project_logits(x)

    def __call__(
        self,
        tokens=None,
        cache=None,
        input_embeddings=None,
        deep_supervision=False,
        num_passes=None,
        return_core=False,
        return_hidden=False,
        capture_layers=None,
        logit_slice=None,
        cache_prelude=False,
        decode_passes=None,
        cut_frozen=True,
        ablate_adapters=None,
        control_t1=None,
    ):
        return self.forward(
            tokens,
            cache=cache,
            num_passes=num_passes,
            input_embeddings=input_embeddings,
            deep_supervision=deep_supervision,
            return_core=return_core,
            return_hidden=return_hidden,
            capture_layers=capture_layers,
            logit_slice=logit_slice,
            cache_prelude=cache_prelude,
            decode_passes=decode_passes,
            cut_frozen=cut_frozen,
            ablate_adapters=ablate_adapters,
            control_t1=control_t1,
        )

    def gate_diagnostics(self) -> Dict[str, float]:
        """Compute live inter-pass gate openness & LoRA RMS diagnostics."""
        st = self.trainable_state()
        out: Dict[str, float] = {}
        if "workspace_entry.g_state_base" in st:
            gs = st["workspace_entry.g_state_base"].astype(mx.float32)
            gm = st["workspace_entry.g_mix_base"].astype(mx.float32)
            if "workspace_entry.g_state_pass" in st:
                gs = gs + st["workspace_entry.g_state_pass"][0].astype(mx.float32) + st["workspace_entry.g_state_rem"][0].astype(mx.float32)
                gm = gm + st["workspace_entry.g_mix_pass"][0].astype(mx.float32) + st["workspace_entry.g_mix_rem"][0].astype(mx.float32)
            tgs = mx.abs(mx.tanh(gs))
            tgm = mx.abs(mx.tanh(gm)) if self.cfg.delta_rms_match else mx.abs(gm)
            mx.eval(tgs, tgm)
            out["mean_abs_tanh_gs"] = round(float(mx.mean(tgs).item()), 5)
            out["max_abs_tanh_gs"] = round(float(mx.max(tgs).item()), 5)
            out["mean_abs_gm"] = round(float(mx.mean(tgm).item()), 5)
        gammas = []
        for i in range(len(self.core_steps)):
            gk = f"core_steps.{i}.mixer.gamma"
            if gk in st:
                g = st[gk].astype(mx.float32)
                pk = f"core_steps.{i}.mixer.gamma_pass"
                if pk in st:
                    g = g + st[pk][0].astype(mx.float32) + st[f"core_steps.{i}.mixer.gamma_rem"][0].astype(mx.float32)
                gammas.append(mx.mean(mx.abs(mx.tanh(g) if self.cfg.delta_rms_match else g)))
        if gammas:
            g_mean = sum(gammas) / len(gammas)
            mx.eval(g_mean)
            out["mean_abs_gamma"] = round(float(g_mean.item()), 5)
        lora_bs = [mx.sqrt(mx.mean(v.astype(mx.float32) ** 2)) for k, v in st.items() if k.endswith(".lora_b")]
        if lora_bs:
            lb = sum(lora_bs) / len(lora_bs)
            mx.eval(lb)
            out["mean_lora_b_rms"] = round(float(lb.item()), 6)
        return out

    # -------------------------------------------------------------- adapters
    def trainable_state(self) -> dict:
        return dict(tree_flatten(self.trainable_parameters()))

    def num_trainable_parameters(self) -> int:
        return sum(v.size for v in self.trainable_state().values())

    @staticmethod
    def is_no_weight_decay_key(key: str) -> bool:
        """1D norms, gates, and pass-scale offsets must never receive AdamW decay."""
        no_wd_Parts = (
            ".norm",
            "gamma",
            "delta_kappa",
            "dkappa_",
            "g_state",
            "g_mix",
            "pass_delta",
            "rem_delta",
            "residual_gates",
        )
        return any(part in key for part in no_wd_Parts)

    def save_adapters(self, path: str, extra: Optional[dict] = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(path), self.trainable_state())
        meta = {"version": 2, "loop_config": asdict(self.cfg)}
        if extra:
            meta.update(extra)
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load_adapters(self, path: str, strict: bool = True):
        raw_weights = dict(mx.load(str(path)))
        current = self.trainable_state()

        # Automatic v1 -> v2 key translation: mixer.kappa (init 1) -> mixer.delta_kappa (init 0)
        weights: Dict[str, mx.array] = {}
        for k, v in raw_weights.items():
            if k.endswith(".mixer.kappa") and (k[:-5] + "delta_kappa") in current:
                weights[k[:-5] + "delta_kappa"] = v.astype(mx.float32) - 1.0
            else:
                weights[k] = v

        if strict:
            missing = set(current) - set(weights)
            unexpected = set(weights) - set(current)
            if missing or unexpected:
                raise ValueError(
                    f"adapter mismatch: missing={sorted(missing)[:5]} "
                    f"unexpected={sorted(unexpected)[:5]}"
                )

        filtered: List[Tuple[str, mx.array]] = []
        for k, v in weights.items():
            if k not in current:
                continue
            tgt = current[k]
            if v.shape == tgt.shape:
                filtered.append((k, v))
            elif strict:
                raise ValueError(
                    f"adapter shape mismatch for {k!r}: ckpt={tuple(v.shape)} model={tuple(tgt.shape)}"
                )
            elif v.ndim == 2 and tgt.ndim == 2:
                # Warm-start rank expansion (e.g. v1 mixer_rank=64 -> v2 mixer_rank=128)
                if v.shape[0] <= tgt.shape[0] and v.shape[1] <= tgt.shape[1]:
                    padded = mx.zeros(tgt.shape, dtype=tgt.dtype)
                    r0, r1 = v.shape
                    # Preserve random basis outside v's subspace on A matrices so new dims get gradient
                    if k.endswith(("mix_a", "lora_a")):
                        padded = mx.concatenate([v.astype(tgt.dtype), tgt[r0:, :]], axis=0)
                    elif k.endswith(("mix_b", "lora_b")):
                        padded = mx.concatenate([v.astype(tgt.dtype), mx.zeros((tgt.shape[0], tgt.shape[1] - r1), dtype=tgt.dtype)], axis=1)
                    filtered.append((k, padded))
        self.load_weights(filtered, strict=False)
        mx.eval(self.trainable_parameters())
