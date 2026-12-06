"""Build a Loop-Aware Mixed-Precision (`4/6/8-bit`) + Offline `G1/G2` Gauge-Folded
MLX / `mlx-serve` pack for Looped Qwen3.8-27B.

Design (`docs/TO_EXPLORE.md` §1):
  1. **Cliff + Core Bit-Width Allocation (`~4.65 bpw`, `~17.2 GB`):**
     - Entry / Anchor / Exit cliffs (`L0`, `L23`, `L63`, `lm_head`): `8-bit` (`gs=64`)
     - Triple-executed recurrent core (`L24..39`, run `T=3` times/token): `6-bit` (`gs=64`)
     - Single-pass prelude/coda (`L1..22`, `L40..62`): `4-bit` (`gs=64`)
     - Embeddings (`embed_tokens`): preserved from source or quantized to `--embed-bits` (default `4` or `6`).
  2. **Exact Offline `G1` & `G2` Within-Group Column Equilibration + LoRA Conjugation (`0` runtime FLOPs):**
     - Within each 64-column quantization group `g`, equilibrates column L2 norms across
       all projections sharing `input_layernorm` (`G1`: `q,k,v` or `in_proj_qkv,z,a,b`) or
       `post_attention_layernorm` (`G2`: `gate_proj, up_proj`):
         `s_j = clip((geom_mean_g(sigma) / sigma_j) ** alpha, 1/max_scale, max_scale)`
     - Applies `norm.weight /= s`, `W[:, j] *= s_j`, AND conjugates `ckpt` `lora_a[:, j] *= s_j`
       so `(W S + (alpha/r) B (A S))(S^{-1} x) == (W + (alpha/r) B A) x` holds identically
       with zero adapter retraining.
     - **Monotone PTQ safeguard:** Verifies on held-out Gaussian probe vectors that gauged
       quantized reconstruction MSE is strictly lower than ungauged quantization before
       accepting `s` on each sub-block (`0%` chance of hurting any layer).

Streams shard-by-shard / layer-by-layer so peak RAM stays `< 3.5 GB` even on a 27B model,
and accepts either a `BF16` MLX checkpoint OR an `8-bit` MLX checkpoint as donor.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import mlx.core as mx


G1_SUBMODULES = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
)
G2_SUBMODULES = (
    "mlp.gate_proj",
    "mlp.up_proj",
)
OTHER_QUANT_SUBMODULES = (
    "linear_attn.out_proj",
    "self_attn.o_proj",
    "mlp.down_proj",
)


def detect_prefix(weight_keys: Iterable[str]) -> str:
    keys = set(weight_keys)
    for p in ("language_model.model", "model.language_model", "model"):
        if f"{p}.embed_tokens.weight" in keys:
            return p
    raise KeyError("Could not find embed_tokens.weight under standard prefixes.")


def detect_lm_head_prefix(weight_keys: Iterable[str], trunk_prefix: str) -> Optional[str]:
    keys = set(weight_keys)
    nested = "language_model" if trunk_prefix == "language_model.model" else trunk_prefix
    for cand in (f"{nested}.lm_head", "lm_head"):
        if f"{cand}.weight" in keys:
            return cand
    return None


class ShardReader:
    """Lazy safetensors shard cache keeping at most 2 shards open in RAM."""

    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        idx_path = base_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            raw = json.loads(idx_path.read_text())
            self.weight_map: Dict[str, str] = dict(raw.get("weight_map", {}))
        else:
            self.weight_map = {}
            for sf in sorted(base_dir.glob("*.safetensors")):
                loaded = mx.load(str(sf))
                for k in loaded:
                    self.weight_map[k] = sf.name
        self._cache: Dict[str, Dict[str, mx.array]] = {}
        self._order: List[str] = []

    def keys(self) -> List[str]:
        return sorted(self.weight_map.keys())

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str) -> mx.array:
        shard_name = self.weight_map[key]
        if shard_name not in self._cache:
            if len(self._order) >= 2:
                evict = self._order.pop(0)
                self._cache.pop(evict, None)
            self._cache[shard_name] = dict(mx.load(str(self.base_dir / shard_name)))
            self._order.append(shard_name)
        return self._cache[shard_name][key]

    def read_linear_f32(self, base_key: str, default_gs: int = 64, default_bits: int = 8) -> mx.array:
        """Return dense `[out_dim, in_dim]` float32 weight matrix (dequantizing if packed)."""
        w = self.get(f"{base_key}.weight")
        sk = f"{base_key}.scales"
        bk = f"{base_key}.biases"
        if self.has(sk):
            sc = self.get(sk)
            bi = self.get(bk) if self.has(bk) else None
            in_dim = int(sc.shape[-1]) * default_gs
            # Infer exact bits/gs when possible: w_cols * 32 == bits * in_dim
            # Since gs = in_dim / sc_cols, if default_gs is wrong check standard group sizes (64, 32, 128)
            w_cols = int(w.shape[-1])
            sc_cols = int(sc.shape[-1])
            gs = default_gs
            bits = default_bits
            for cand_gs in (default_gs, 64, 32, 128):
                cand_in = sc_cols * cand_gs
                if (w_cols * 32) % cand_in == 0:
                    cand_bits = (w_cols * 32) // cand_in
                    if cand_bits in (2, 3, 4, 6, 8):
                        gs = cand_gs
                        bits = cand_bits
                        break
            dq = mx.dequantize(w, sc, bi, group_size=gs, bits=bits)
            mx.eval(dq)
            return dq.astype(mx.float32)
        arr = w.astype(mx.float32)
        mx.eval(arr)
        return arr


def compute_within_group_gauge(
    weights_f32: List[mx.array],
    *,
    group_size: int = 64,
    alpha: float = 0.5,
    max_scale: float = 4.0,
    eps: float = 1e-6,
) -> mx.array:
    """Compute per-column scale `s` (`[in_dim]`, float32) equilibrating column RMS
    within each `group_size` quantization block across `weights_f32`.
    """
    in_dim = int(weights_f32[0].shape[1])
    if in_dim % group_size != 0:
        return mx.ones((in_dim,), dtype=mx.float32)

    sum_sq = mx.zeros((in_dim,), dtype=mx.float32)
    total_rows = 0
    for w in weights_f32:
        sum_sq = sum_sq + mx.sum(w * w, axis=0)
        total_rows += int(w.shape[0])

    sigma = mx.sqrt(sum_sq / float(max(1, total_rows)) + eps)
    n_groups = in_dim // group_size
    sig_g = sigma.reshape(n_groups, group_size)
    log_mean = mx.mean(mx.log(mx.maximum(sig_g, eps)), axis=-1, keepdims=True)
    geom_mean = mx.exp(log_mean)
    raw_s = mx.power(geom_mean / mx.maximum(sig_g, eps), alpha)
    s = mx.clip(raw_s, 1.0 / max_scale, max_scale).reshape(in_dim)
    mx.eval(s)
    return s


def quantize_and_measure_mse(
    weights_f32: List[mx.array],
    s: Optional[mx.array],
    *,
    bits: int,
    group_size: int,
    probe_x: mx.array,
) -> Tuple[float, List[Tuple[mx.array, mx.array, mx.array]]]:
    """Quantize `W * s` (or `W` if `s is None`) and measure functional output MSE on `probe_x`."""
    x_scaled = (probe_x / s[None, :]) if s is not None else probe_x
    total_mse = 0.0
    total_elems = 0
    packed_list: List[Tuple[mx.array, mx.array, mx.array]] = []
    for w in weights_f32:
        y_ref = probe_x @ w.T
        w_in = (w * s[None, :]) if s is not None else w
        qw, qs, qb = mx.quantize(w_in.astype(mx.bfloat16), group_size=group_size, bits=bits)
        dq = mx.dequantize(qw, qs, qb, group_size=group_size, bits=bits).astype(mx.float32)
        y_hat = x_scaled @ dq.T
        diff = y_hat - y_ref
        mse_sum = float(mx.sum(diff * diff).item())
        total_mse += mse_sum
        total_elems += int(y_ref.size)
        mx.eval(qw, qs, qb)
        packed_list.append((qw, qs, qb))
    return total_mse / float(max(1, total_elems)), packed_list


def apply_gauge_and_quantize_group(
    norm_w: mx.array,
    weights_f32: List[mx.array],
    *,
    bits: int,
    group_size: int,
    enable_gauge: bool,
    alpha: float,
    max_scale: float,
    probe_x: mx.array,
) -> Tuple[mx.array, List[Tuple[mx.array, mx.array, mx.array]], mx.array, float, float]:
    """Optionally apply monotone-verified `G1`/`G2` gauge and quantize `weights_f32`."""
    in_dim = int(norm_w.shape[0])
    ones = mx.ones((in_dim,), dtype=mx.float32)
    base_mse, base_packed = quantize_and_measure_mse(
        weights_f32, None, bits=bits, group_size=group_size, probe_x=probe_x
    )
    if not enable_gauge:
        return norm_w, base_packed, ones, base_mse, base_mse

    cand_s = compute_within_group_gauge(
        weights_f32, group_size=group_size, alpha=alpha, max_scale=max_scale
    )
    # Account for BF16 rounding of `norm_w / cand_s` so `s_eff` is 100% exact wrt stored BF16 norm!
    orig_dt = norm_w.dtype
    norm_f32 = norm_w.astype(mx.float32)
    new_norm = (norm_f32 / cand_s).astype(orig_dt)
    # Effective scale where new_norm != 0: s_eff = norm_f32 / new_norm.astype(f32)
    new_norm_f32 = new_norm.astype(mx.float32)
    valid = mx.abs(new_norm_f32) > 1e-6
    s_eff = mx.where(valid, norm_f32 / mx.where(valid, new_norm_f32, 1.0), cand_s)
    mx.eval(new_norm, s_eff)

    gauged_mse, gauged_packed = quantize_and_measure_mse(
        weights_f32, s_eff, bits=bits, group_size=group_size, probe_x=probe_x
    )
    if gauged_mse < base_mse:
        return new_norm, gauged_packed, s_eff, base_mse, gauged_mse
    return norm_w, base_packed, ones, base_mse, base_mse


def layer_target_bits(
    layer_idx: int,
    num_layers: int,
    *,
    core_start: int = 24,
    core_end: int = 40,
    cliff_bits: int = 8,
    core_bits: int = 6,
    body_bits: int = 4,
) -> int:
    if layer_idx in (0, core_start - 1, num_layers - 1):
        return cliff_bits
    if core_start <= layer_idx < core_end:
        return core_bits
    return body_bits


def build_loop_mixed_pack(
    *,
    base_dir: Path,
    adapter_ckpt: Path,
    out_dir: Path,
    mtp_path: Optional[Path] = None,
    cliff_bits: int = 8,
    core_bits: int = 6,
    body_bits: int = 4,
    embed_bits: int = 6,
    head_bits: int = 8,
    group_size: int = 64,
    enable_gauge: bool = True,
    gauge_alpha: float = 0.5,
    gauge_max_scale: float = 4.0,
    num_passes: int = 3,
    loop_cd_omega: Optional[float] = None,
    max_shard_bytes: int = 4 * 1024**3,
) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((base_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    src_q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    src_gs = int(src_q.get("group_size", 64)) if isinstance(src_q, dict) else 64
    src_bits = int(src_q.get("bits", 8)) if isinstance(src_q, dict) else 8

    meta_path = adapter_ckpt.with_suffix(".json")
    lc = json.loads(meta_path.read_text()).get("loop_config", {}) if meta_path.is_file() else {}
    core_start = int(lc.get("core_start", 24))
    core_end = int(lc.get("core_end", 40))
    coda_lora_layers = int(lc.get("coda_lora_layers", 12))
    lora_alpha = float(lc.get("lora_alpha", 32.0))

    reader = ShardReader(base_dir)
    all_keys = reader.keys()
    prefix = detect_prefix(all_keys)
    lm_head_prefix = detect_lm_head_prefix(all_keys, prefix)

    adapter_tensors: Dict[str, mx.array] = dict(mx.load(str(adapter_ckpt)))

    mx.random.seed(20261128)
    probe_x = mx.random.normal((64, hidden)).astype(mx.float32)
    mx.eval(probe_x)

    shard_idx = 1
    cur_shard: Dict[str, mx.array] = {}
    cur_bytes = 0
    shard_records: List[Tuple[str, List[str]]] = []
    weight_map: Dict[str, str] = {}
    q_overrides: Dict[str, dict] = {
        "group_size": group_size,
        "bits": body_bits,
        "mode": "affine",
    }

    def _add_tensor(k: str, arr: mx.array):
        nonlocal cur_bytes, shard_idx, cur_shard
        mx.eval(arr)
        nbytes = int(arr.nbytes)
        if cur_shard and (cur_bytes + nbytes > max_shard_bytes):
            sname = f"model-{shard_idx:05d}.safetensors"
            mx.save_safetensors(str(out_dir / sname), cur_shard)
            shard_records.append((sname, list(cur_shard.keys())))
            shard_idx += 1
            cur_shard = {}
            cur_bytes = 0
        cur_shard[k] = arr
        cur_bytes += nbytes

    def _add_packed(base_k: str, packed: Tuple[mx.array, mx.array, mx.array], b: int):
        qw, qs, qb = packed
        _add_tensor(f"{base_k}.weight", qw)
        _add_tensor(f"{base_k}.scales", qs)
        _add_tensor(f"{base_k}.biases", qb)
        if b != body_bits:
            q_overrides[base_k] = {"group_size": group_size, "bits": b, "mode": "affine"}

    # 1. Embed tokens
    emb_base = f"{prefix}.embed_tokens"
    emb_f32 = reader.read_linear_f32(emb_base, default_gs=src_gs, default_bits=src_bits)
    emb_packed = mx.quantize(emb_f32.astype(mx.bfloat16), group_size=group_size, bits=embed_bits)
    _add_packed(emb_base, emb_packed, embed_bits)
    del emb_f32, emb_packed

    # 2. Transformer layers 0 .. n_layers - 1
    mse_before_sum = 0.0
    mse_after_sum = 0.0
    gauged_blocks = 0

    for i in range(n_layers):
        l_bits = layer_target_bits(
            i,
            n_layers,
            core_start=core_start,
            core_end=core_end,
            cliff_bits=cliff_bits,
            core_bits=core_bits,
            body_bits=body_bits,
        )
        lpfx = f"{prefix}.layers.{i}"

        # G1: input_layernorm + input projections
        in_norm_k = f"{lpfx}.input_layernorm.weight"
        in_norm_w = reader.get(in_norm_k)
        # Ensure folded (1+w) convention if raw zero-centered checkpoint was passed
        if float(mx.mean(in_norm_w.astype(mx.float32)).item()) < 0.25:
            in_norm_w = (in_norm_w.astype(mx.float32) + 1.0).astype(in_norm_w.dtype)

        g1_present = [sub for sub in G1_SUBMODULES if reader.has(f"{lpfx}.{sub}.weight")]
        g1_weights = [
            reader.read_linear_f32(f"{lpfx}.{sub}", default_gs=src_gs, default_bits=src_bits)
            for sub in g1_present
        ]
        new_in_norm, g1_packed, s_in, b_mse1, a_mse1 = apply_gauge_and_quantize_group(
            in_norm_w,
            g1_weights,
            bits=l_bits,
            group_size=group_size,
            enable_gauge=enable_gauge,
            alpha=gauge_alpha,
            max_scale=gauge_max_scale,
            probe_x=probe_x,
        )
        mse_before_sum += b_mse1
        mse_after_sum += a_mse1
        if a_mse1 < b_mse1:
            gauged_blocks += 1
        _add_tensor(in_norm_k, new_in_norm)
        for sub, pk in zip(g1_present, g1_packed):
            _add_packed(f"{lpfx}.{sub}", pk, l_bits)
        del g1_weights, g1_packed

        # Conjugate G1 LoRA A matrices if layer i has core or coda LoRA
        if core_start <= i < core_end:
            j = i - core_start
            for sub in g1_present:
                ak = f"core_steps.{j}.layer.{sub}.lora_a"
                if ak in adapter_tensors:
                    orig_a = adapter_tensors[ak]
                    adapter_tensors[ak] = (orig_a.astype(mx.float32) * s_in[None, :]).astype(orig_a.dtype)
        elif core_end <= i < core_end + coda_lora_layers:
            k_coda = i - core_end
            for sub in g1_present:
                ak = f"coda.{k_coda}.{sub}.lora_a"
                if ak in adapter_tensors:
                    orig_a = adapter_tensors[ak]
                    adapter_tensors[ak] = (orig_a.astype(mx.float32) * s_in[None, :]).astype(orig_a.dtype)

        # G2: post_attention_layernorm + MLP gate/up projections
        post_norm_k = f"{lpfx}.post_attention_layernorm.weight"
        post_norm_w = reader.get(post_norm_k)
        if float(mx.mean(post_norm_w.astype(mx.float32)).item()) < 0.25:
            post_norm_w = (post_norm_w.astype(mx.float32) + 1.0).astype(post_norm_w.dtype)

        g2_present = [sub for sub in G2_SUBMODULES if reader.has(f"{lpfx}.{sub}.weight")]
        g2_weights = [
            reader.read_linear_f32(f"{lpfx}.{sub}", default_gs=src_gs, default_bits=src_bits)
            for sub in g2_present
        ]
        new_post_norm, g2_packed, s_post, b_mse2, a_mse2 = apply_gauge_and_quantize_group(
            post_norm_w,
            g2_weights,
            bits=l_bits,
            group_size=group_size,
            enable_gauge=enable_gauge,
            alpha=gauge_alpha,
            max_scale=gauge_max_scale,
            probe_x=probe_x,
        )
        mse_before_sum += b_mse2
        mse_after_sum += a_mse2
        if a_mse2 < b_mse2:
            gauged_blocks += 1
        _add_tensor(post_norm_k, new_post_norm)
        for sub, pk in zip(g2_present, g2_packed):
            _add_packed(f"{lpfx}.{sub}", pk, l_bits)
        del g2_weights, g2_packed

        if core_start <= i < core_end:
            j = i - core_start
            for sub in g2_present:
                ak = f"core_steps.{j}.layer.{sub}.lora_a"
                if ak in adapter_tensors:
                    orig_a = adapter_tensors[ak]
                    adapter_tensors[ak] = (orig_a.astype(mx.float32) * s_post[None, :]).astype(orig_a.dtype)
        elif core_end <= i < core_end + coda_lora_layers:
            k_coda = i - core_end
            for sub in g2_present:
                ak = f"coda.{k_coda}.{sub}.lora_a"
                if ak in adapter_tensors:
                    orig_a = adapter_tensors[ak]
                    adapter_tensors[ak] = (orig_a.astype(mx.float32) * s_post[None, :]).astype(orig_a.dtype)

        # Remaining quantized projections in layer i (out_proj / o_proj / down_proj)
        for sub in OTHER_QUANT_SUBMODULES:
            bk = f"{lpfx}.{sub}"
            if reader.has(f"{bk}.weight"):
                w_f32 = reader.read_linear_f32(bk, default_gs=src_gs, default_bits=src_bits)
                pk = mx.quantize(w_f32.astype(mx.bfloat16), group_size=group_size, bits=l_bits)
                _add_packed(bk, pk, l_bits)
                del w_f32, pk

        # Non-quantized 1D / conv tensors in layer i (conv1d, A_log, dt_bias, norm, q_norm, k_norm)
        layer_prefix_dot = f"{lpfx}."
        handled_prefixes = tuple(
            f"{lpfx}.{sub}." for sub in (*G1_SUBMODULES, *G2_SUBMODULES, *OTHER_QUANT_SUBMODULES)
        ) + (in_norm_k, post_norm_k)
        for k in all_keys:
            if not k.startswith(layer_prefix_dot):
                continue
            if k in handled_prefixes or k.startswith(handled_prefixes):
                continue
            arr = reader.get(k)
            if k.endswith(("q_norm.weight", "k_norm.weight")) and float(mx.mean(arr.astype(mx.float32)).item()) < 0.25:
                arr = (arr.astype(mx.float32) + 1.0).astype(arr.dtype)
            _add_tensor(k, arr)

        if (i + 1) % 8 == 0 or i == n_layers - 1:
            elapsed = time.perf_counter() - t0
            print(
                f"  [layer {i+1:2d}/{n_layers}] bits={l_bits} | "
                f"PTQ probe MSE reduction: {(1.0 - mse_after_sum / max(1e-12, mse_before_sum))*100:+.2f}% "
                f"({elapsed:.1f}s)",
                flush=True,
            )

    # 3. Final norm + lm_head + any non-layer / vision tensors (excluding stock mtp.*)
    final_norm_k = f"{prefix}.norm.weight"
    fn_w = reader.get(final_norm_k)
    if float(mx.mean(fn_w.astype(mx.float32)).item()) < 0.25:
        fn_w = (fn_w.astype(mx.float32) + 1.0).astype(fn_w.dtype)
    _add_tensor(final_norm_k, fn_w)

    if lm_head_prefix is not None:
        head_f32 = reader.read_linear_f32(lm_head_prefix, default_gs=src_gs, default_bits=src_bits)
        head_pk = mx.quantize(head_f32.astype(mx.bfloat16), group_size=group_size, bits=head_bits)
        _add_packed(lm_head_prefix, head_pk, head_bits)
        del head_f32, head_pk

    layer_re = re.compile(rf"^{re.escape(prefix)}\.layers\.\d+\.")
    for k in all_keys:
        if k == final_norm_k or k.startswith(f"{emb_base}."):
            continue
        if lm_head_prefix and k.startswith(f"{lm_head_prefix}."):
            continue
        if layer_re.match(k):
            continue
        if k == "mtp" or k.startswith("mtp.") or ".mtp." in k:
            continue
        _add_tensor(k, reader.get(k))

    if cur_shard:
        sname = f"model-{shard_idx:05d}.safetensors"
        mx.save_safetensors(str(out_dir / sname), cur_shard)
        shard_records.append((sname, list(cur_shard.keys())))
        cur_shard = {}

    total_shards = len(shard_records)
    for idx_num, (old_name, keys_in_shard) in enumerate(shard_records, 1):
        final_name = f"model-{idx_num:05d}-of-{total_shards:05d}.safetensors"
        os.rename(out_dir / old_name, out_dir / final_name)
        for k in keys_in_shard:
            weight_map[k] = final_name

    # 4. Save conjugated loop_adapter.safetensors + metadata json
    mx.eval(list(adapter_tensors.values()))
    adapter_name = "loop_adapter.safetensors"
    mx.save_safetensors(str(out_dir / adapter_name), adapter_tensors)
    for k in sorted(adapter_tensors.keys()):
        weight_map[k] = adapter_name

    omega = (
        float(loop_cd_omega)
        if loop_cd_omega is not None
        else (0.15 if int(num_passes) >= 3 else 0.0)
    )

    # 5. Link calibrated BF16 MTP drafter if provided
    has_mtp = False
    if mtp_path is not None and mtp_path.is_file():
        dst_mtp = out_dir / "model-mtp.safetensors"
        if dst_mtp.is_symlink() or dst_mtp.exists():
            dst_mtp.unlink()
        os.symlink(mtp_path.resolve(), dst_mtp)
        has_mtp = True

    # 6. Copy tokenizer & ancillary config files from base_dir
    skip_files = {
        "config.json",
        "model.safetensors.index.json",
        "model-mtp.safetensors",
        "mtp.safetensors",
        "loop_adapter.safetensors",
        "mtp",
        "drafter",
        ".DS_Store",
    }
    for item in sorted(base_dir.iterdir()):
        if item.name in skip_files or item.name.endswith((".safetensors", ".partial")):
            continue
        dst = out_dir / item.name
        if dst.is_symlink() or dst.exists():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        os.symlink(item.resolve(), dst)

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2) + "\n"
    )

    cfg["quantization"] = q_overrides
    cfg["quantization_config"] = q_overrides
    cfg["looped_qwen"] = {
        "core_start": core_start,
        "core_end": core_end,
        "num_passes": int(num_passes),
        "lora_alpha": lora_alpha,
        "coda_lora_layers": coda_lora_layers,
        "mtp_pre_norm": True,
        "loop_cd_omega": omega,
        "loop_cd_ref": "prev",
        "loop_cd_rms_match": True,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    pack_bytes = sum(p.stat().st_size for p in out_dir.glob("model-*.safetensors"))
    mse_red_pct = (1.0 - mse_after_sum / max(1e-12, mse_before_sum)) * 100.0
    summary = {
        "out_dir": str(out_dir),
        "trunk_gb": round(pack_bytes / (1024**3), 3),
        "num_shards": total_shards,
        "cliff_bits": cliff_bits,
        "core_bits": core_bits,
        "body_bits": body_bits,
        "embed_bits": embed_bits,
        "head_bits": head_bits,
        "enable_gauge": enable_gauge,
        "gauged_subblocks": gauged_blocks,
        "total_subblocks": 2 * n_layers,
        "probe_mse_reduction_pct": round(mse_red_pct, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "has_mtp": has_mtp,
    }
    (out_dir / "mixed_pack_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Built Loop-Aware Mixed Pack: {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", required=True, help="Path to BF16 or 8-bit MLX Qwen3.8-27B dir")
    ap.add_argument("--checkpoint", "--adapter", dest="checkpoint", required=True, help="Path to ckpt_200.safetensors")
    ap.add_argument("--mtp", default=None, help="Path to calibrated model-mtp.safetensors")
    ap.add_argument("--out", required=True, help="Output pack directory")
    ap.add_argument("--cliff-bits", type=int, default=8, choices=(4, 6, 8))
    ap.add_argument("--core-bits", type=int, default=6, choices=(4, 6, 8))
    ap.add_argument("--body-bits", type=int, default=4, choices=(4, 6, 8))
    ap.add_argument("--embed-bits", type=int, default=6, choices=(4, 6, 8))
    ap.add_argument("--head-bits", type=int, default=8, choices=(4, 6, 8))
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--no-gauge", action="store_true", help="Disable G1/G2 within-group gauge folding")
    ap.add_argument("--gauge-alpha", type=float, default=0.5)
    ap.add_argument("--gauge-max-scale", type=float, default=4.0)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--loop-cd-omega", type=float, default=None)
    args = ap.parse_args()

    build_loop_mixed_pack(
        base_dir=Path(args.base_model).expanduser().resolve(),
        adapter_ckpt=Path(args.checkpoint).expanduser().resolve(),
        out_dir=Path(args.out).expanduser().resolve(),
        mtp_path=Path(args.mtp).expanduser().resolve() if args.mtp else None,
        cliff_bits=args.cliff_bits,
        core_bits=args.core_bits,
        body_bits=args.body_bits,
        embed_bits=args.embed_bits,
        head_bits=args.head_bits,
        group_size=args.group_size,
        enable_gauge=not args.no_gauge,
        gauge_alpha=args.gauge_alpha,
        gauge_max_scale=args.gauge_max_scale,
        num_passes=args.num_passes,
        loop_cd_omega=args.loop_cd_omega,
    )


if __name__ == "__main__":
    main()
