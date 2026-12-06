"""Looped Qwen4-35B-A3B (`qwen4_moe`) & Qwen3.8-Flash-Next (`qwen4_exp`) training entrypoint.

Supports both 40-layer ``Qwen/Qwen4-35B-A3B`` (auto-selected ``12..28`` macro-block
core, ``coda_lora_layers=8``, ``(3, 11, 19, 27, 35)`` ``DFlash2`` taps) and
48-layer ``Qwen3.8-Flash-Next`` (``16..32`` core, ``(5, 15, 25, 35, 45)`` taps),
wrapping frozen 4-bit/8-bit/FP8/BF16 checkpoints + SSD-mmapped N-gram PLE sidecar
with ``LoopedQwen4Moe`` / ``LoopedQwen38Flash``.

Includes the full ``v4.1`` Wide-Open-Channel training stack:
  * Per-stream RMS-matched cross-pass deltas (``--delta-rms-match``, enabled by default)
  * Phase-A frozen-LoRA gate warmup (``--freeze-lora-steps``)
  * Decoupled inter-pass gate learning rate (``--gate-lr``)
  * State-carry margin vs ``d=1`` single-pass LoRA (``--lam-margin`` / ``--state-margin``)
  * Progressive depth margin ``L_T <= L_{T-1} - prog_margin`` (``--lam-prog`` / ``--prog-margin``)
  * ``<think>`` clause elision on ``T >= 3`` passes (``--elide-think-prob`` / ``--elide-think-frac``)
  * Standalone ``d=1`` LoRA control training mode (``--train-control-t1``)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from looped_qwen38 import install_chunked_gated_delta_training
from looped_qwen38_flash import (
    FlashLoopConfig,
    LoopedQwen38Flash,
    default_qwen4_loop_geometry,
)
from qwen4_exp_mlx import load_qwen4_exp_model
from speculative import attach_mtp, resolve_mtp_file
from train_loop import (
    CODING_RETENTION_ITEMS,
    build_coding_split,
    build_train,
    chunked_sparse_kl_loss,
    encode_retention,
    encode_supervised,
    extract_topk_teacher,
    load_cot_ret,
    load_external_coding_dataset,
    lr_at,
    pass_weights,
    sample_depth,
)


def build_flash_step_loss(
    model: LoopedQwen38Flash,
    *,
    lam_kl: float,
    lam_mtp: float,
    lam_dflash: float,
    dflash_taps: Tuple[int, ...] = (),
    stop_token_id: Optional[int] = None,
    lam_stop: float = 0.0,
    lam_margin: float = 0.0,
    state_margin: float = 0.03,
    lam_prog: float = 0.0,
    prog_margin: float = 0.012,
    train_control_t1: bool = False,
):
    use_mtp = model.mtp is not None and lam_mtp > 0.0
    use_dflash = len(dflash_taps) > 0 and lam_dflash > 0.0

    def loss_fn(
        ids: mx.array,
        anchor: mx.array,
        s0: Optional[mx.array],
        stem_taps: Dict[int, mx.array],
        prompt_len: int,
        weights: List[float],
        is_ret: bool,
        apply_kl: bool,
        ref_idx: Optional[mx.array],
        ref_top_lp: Optional[mx.array],
        ref_taps: Optional[Dict[int, mx.array]],
        ref_stop_lp: Optional[mx.array] = None,
        ce_ao_ref: Optional[mx.array] = None,
        ce_prev_ref: Optional[mx.array] = None,
        force_carry_mb: bool = False,
    ):
        T = len(weights)
        L = int(ids.shape[1])
        ce_slice = slice(0, L) if is_ret else slice(prompt_len - 1, -1)
        ce_targets = ids[:, prompt_len:]
        need_mtp = bool(use_mtp and not is_ret and (L - prompt_len) >= 2)
        need_taps = bool(use_dflash and ref_taps is not None)
        active_passes = [p for p, w in enumerate(weights) if w > 0.0]

        if train_control_t1:
            fwd_out = model.forward_control_t1(
                anchor,
                logit_slice=ce_slice,
                skip_lm_head=True,
                return_hidden=need_mtp,
                capture_layers=dflash_taps if need_taps else None,
                prelude_captured=stem_taps if need_taps else None,
            )
        else:
            assert s0 is not None
            fwd_out = model.forward_from_stem(
                anchor,
                s0,
                num_passes=T,
                deep_supervision=True,
                decode_passes=active_passes,
                logit_slice=ce_slice,
                skip_lm_head=True,
                return_hidden=need_mtp,
                capture_layers=dflash_taps if need_taps else None,
                stem_captured=stem_taps if need_taps else None,
                force_carry=force_carry_mb,
            )

        if need_mtp and need_taps:
            head_list, hid_full, cur_taps = fwd_out
        elif need_mtp:
            head_list, hid_full = fwd_out
            cur_taps = None
        elif need_taps:
            head_list, cur_taps = fwd_out
            hid_full = None
        else:
            head_list = fwd_out
            hid_full = None
            cur_taps = None
        if not isinstance(head_list, list):
            head_list = [head_list]

        total = mx.array(0.0, dtype=mx.float32)
        ce_terms: List[mx.array] = []
        ce_last: Optional[mx.array] = None
        if not is_ret:
            for p, h_p in enumerate(head_list):
                if h_p is None:
                    continue
                w_p = 1.0 if train_control_t1 else weights[p]
                if w_p == 0.0:
                    continue
                ce_p = model.chunked_lm_ce_loss(h_p, ce_targets, chunk_size=128)
                ce_terms.append(ce_p)
                ce_last = ce_p
                total = total + w_p * ce_p

        margin_loss = mx.array(0.0, dtype=mx.float32)
        if (not is_ret) and (not train_control_t1) and lam_margin > 0.0 and ce_ao_ref is not None and ce_last is not None:
            margin_loss = mx.maximum(mx.array(0.0, dtype=mx.float32), ce_last - ce_ao_ref + float(state_margin))
            total = total + lam_margin * margin_loss

        prog_loss = mx.array(0.0, dtype=mx.float32)
        if (not is_ret) and (not train_control_t1) and lam_prog > 0.0 and ce_prev_ref is not None and ce_last is not None:
            prog_loss = mx.maximum(mx.array(0.0, dtype=mx.float32), ce_last - ce_prev_ref + float(prog_margin))
            total = total + lam_prog * prog_loss

        kl = mx.array(0.0, dtype=mx.float32)
        if is_ret and ref_idx is not None and ref_top_lp is not None:
            for p, h_p in enumerate(head_list):
                if h_p is None:
                    continue
                w_p = 1.0 if train_control_t1 else weights[p]
                if w_p == 0.0:
                    continue
                kl_w = int(ref_idx.shape[1])
                kl_p = chunked_sparse_kl_loss(
                    model,
                    h_p[:, -kl_w:, :],
                    ref_idx,
                    ref_top_lp,
                    chunk_size=64,
                    stop_token_id=stop_token_id,
                    ref_stop_lp=ref_stop_lp,
                    lam_stop=lam_stop,
                )
                kl = kl + w_p * kl_p
            total = total + lam_kl * kl
        elif apply_kl and ref_idx is not None and ref_top_lp is not None:
            h_last = head_list[-1]
            kl_w = int(ref_idx.shape[1])
            kl = chunked_sparse_kl_loss(
                model,
                h_last[:, -kl_w:, :],
                ref_idx,
                ref_top_lp,
                chunk_size=64,
                stop_token_id=stop_token_id,
                ref_stop_lp=ref_stop_lp,
                lam_stop=lam_stop,
            )
            total = total + (0.5 * lam_kl) * kl

        # Full-prefix 0-aligned QSA MTP supervision (pos_offset=1, slice AFTER MTP!)
        mtp_loss = mx.array(0.0, dtype=mx.float32)
        if need_mtp and hid_full is not None:
            mtp_normed = model.mtp_forward(
                hid_full[:, :-1, :],
                ids[:, 1:],
                pos_offset=1,
                logit_slice=slice(prompt_len - 1, -1),
                return_normed=True,
            )
            mtp_tgt = ids[:, prompt_len + 1 :]
            mtp_loss = model.chunked_lm_ce_loss(mtp_normed, mtp_tgt, chunk_size=64)
            total = total + lam_mtp * mtp_loss

        dflash_loss = mx.array(0.0, dtype=mx.float32)
        if need_taps and cur_taps is not None and ref_taps is not None:
            terms = []
            for lid in dflash_taps:
                if lid >= model.cfg.core_start and lid in cur_taps and lid in ref_taps:
                    diff = cur_taps[lid].astype(mx.float32) - mx.stop_gradient(
                        ref_taps[lid].astype(mx.float32)
                    )
                    terms.append(mx.mean(diff * diff))
            if terms:
                dflash_loss = sum(terms) / float(len(terms))
                total = total + lam_dflash * dflash_loss

        return total, (ce_terms, kl, mtp_loss, dflash_loss, margin_loss, prog_loss)

    return loss_fn


def _valid_flash_dflash_taps(model: LoopedQwen38Flash) -> Tuple[int, ...]:
    n_layers = len(model.layers)
    return tuple(l for l in model.cfg.dflash_tap_layers if 0 <= l < n_layers)


def restore_flat_adamw_state(opt: optim.Optimizer, sub: List[Tuple[str, mx.array]]) -> None:
    """Restore `tree_flatten(opt.state)` entries into a flat dotted-key `AdamW`
    without calling `tree_unflatten` (which splits `.` into nested dicts and sets
    `opt._initialized = False`, silently resetting all `m`/`v` moments to zero).
    """
    for rk, rv in sub:
        if rk in ("step", "learning_rate"):
            opt.state[rk] = rv
        elif "." in rk:
            pkey, slot = rk.rsplit(".", 1)
            entry = opt.state.get(pkey)
            if isinstance(entry, dict):
                entry[slot] = rv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Local Qwen4-35B-A3B or Qwen3.8-Flash-Next checkpoint directory")
    ap.add_argument("--mtp-weights", default=None)
    ap.add_argument("--mtp-lora-rank", type=int, default=0)
    ap.add_argument("--resume", default=None, help="Adapter .safetensors checkpoint to warm-start from")
    ap.add_argument("--core-start", type=int, default=0, help="0 = auto-select (12 for 40L Qwen4-35B, 16 for 48L Flash)")
    ap.add_argument("--core-end", type=int, default=0, help="0 = auto-select (28 for 40L Qwen4-35B, 32 for 48L Flash)")
    ap.add_argument("--coda-lora-layers", type=int, default=8)
    ap.add_argument("--mode", default="gated_workspace", choices=["gated_workspace", "anchor_reset", "residual_refine"])
    ap.add_argument("--lora-targets", default="routing_and_out", choices=["routing_and_out", "out_only"])
    ap.add_argument("--delta-rms-match", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--anchor-dropout", type=float, default=0.05)
    ap.add_argument("--freeze-lora-steps", type=int, default=150, help="Phase-A steps freezing LoRAs so recurrence gates open first")
    ap.add_argument("--train-control-t1", action="store_true", help="Train matched d=1 single-pass LoRA baseline")
    ap.add_argument("--steps", type=int, default=1050)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--delta-chunk-size", type=int, default=64)
    ap.add_argument("--max-train-passes", type=int, default=3)
    ap.add_argument("--force-passes", type=int, default=0)
    ap.add_argument("--t2-prob", type=float, default=0.35)
    ap.add_argument("--multi-coda-ds", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--mixer-rank", type=int, default=128)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--router-lora-rank", type=int, default=16)
    ap.add_argument("--no-router-lora", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4, help="Base LR for workspace/mixer low-rank projections")
    ap.add_argument("--gate-lr", type=float, default=3e-4, help="Decoupled LR for 1D recurrence gates (g_state, g_mix, gamma)")
    ap.add_argument("--lora-lr", type=float, default=2e-5)
    ap.add_argument("--lam-kl", type=float, default=0.10)
    ap.add_argument("--lam-mtp", type=float, default=0.15)
    ap.add_argument("--lam-dflash", type=float, default=0.0)
    ap.add_argument("--lam-stop", type=float, default=0.0, help="Keep 0.0 in v4.1 so deeper passes compress CoT naturally")
    ap.add_argument("--lam-margin", type=float, default=0.30)
    ap.add_argument("--state-margin", type=float, default=0.03)
    ap.add_argument("--lam-prog", type=float, default=0.35)
    ap.add_argument("--prog-margin", type=float, default=0.012)
    ap.add_argument("--elide-think-prob", type=float, default=0.35)
    ap.add_argument("--elide-think-frac", type=float, default=0.20)
    ap.add_argument("--kl-window", type=int, default=128)
    ap.add_argument("--kl-topk", type=int, default=64)
    ap.add_argument("--kl-on-direct", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--kl-on-all", action="store_true")
    ap.add_argument("--ret-frac", type=float, default=0.20)
    ap.add_argument("--thinking-mix", type=float, default=0.70)
    ap.add_argument("--respect-item-thinking", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--match-effort-to-len", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--drop-truncated", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--n-coding", type=int, default=400)
    ap.add_argument("--n-per-latent-task", type=int, default=200)
    ap.add_argument("--code-data", default=None)
    ap.add_argument("--ext-coding-frac", type=float, default=0.70)
    ap.add_argument("--cot-ret", default=None)
    ap.add_argument("--cot-ret-n", type=int, default=400)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=150)
    ap.add_argument("--val-n", type=int, default=20)
    ap.add_argument("--post-ckpt-cmd", default=None, help="Optional shell command with {ckpt} placeholder")
    ap.add_argument("--memory-limit-gb", type=float, default=0.0)
    ap.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", default="runs/qwen4_35b_v41")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    if args.delta_chunk_size > 0:
        install_chunked_gated_delta_training(args.delta_chunk_size)

    base, tok = load_qwen4_exp_model(args.model)
    lm_base = base.language_model if hasattr(base, "language_model") else base
    n_layers = len(lm_base.model.layers)
    auto_cs, auto_ce, auto_coda_l, auto_taps = default_qwen4_loop_geometry(n_layers)
    cs = args.core_start if args.core_start > 0 else auto_cs
    ce = args.core_end if args.core_end > 0 else auto_ce
    coda_l = args.coda_lora_layers if args.coda_lora_layers >= 0 else auto_coda_l

    cfg = FlashLoopConfig(
        core_start=cs,
        core_end=ce,
        num_passes=1 if args.train_control_t1 else args.max_train_passes,
        mode=args.mode,
        mixer_rank=args.mixer_rank,
        entry_rank=args.mixer_rank,
        lora_rank=args.lora_rank,
        lora_targets=args.lora_targets,
        lora_moe_router=not args.no_router_lora,
        router_lora_rank=args.router_lora_rank,
        coda_lora_rank=args.lora_rank,
        coda_lora_layers=coda_l,
        enable_dflash_bridges=args.lam_dflash > 0.0,
        dflash_tap_layers=auto_taps,
        deep_supervision=True,
        grad_checkpoint=True,
        max_passes=max(8, args.max_train_passes),
        delta_rms_match=bool(args.delta_rms_match),
        anchor_dropout=float(args.anchor_dropout),
        control_t1=bool(args.train_control_t1),
    )
    model = LoopedQwen38Flash(base, cfg)
    mtp_file = resolve_mtp_file(args.model, args.mtp_weights)
    if args.lam_mtp > 0.0 and (mtp_file is not None or model.mtp is not None):
        attach_mtp(
            model,
            mtp_weights_path=mtp_file,
            lora_rank=args.mtp_lora_rank,
            freeze_pretrained=True,
        )
        print(f"attached frozen Qwen4 MTP head (mtp_lora_rank={args.mtp_lora_rank})", flush=True)
    if args.resume:
        model.load_adapters(args.resume, strict=False)
        print(f"resumed / warm-started Qwen4 adapters from {args.resume}", flush=True)

    model.train()
    print(
        f"LoopedQwen4 initialized ({n_layers}L -> prelude 0..{cs - 1}, core {cs}..{ce - 1}, coda {ce}..{n_layers - 1}, "
        f"coda_lora={coda_l}, delta_rms_match={cfg.delta_rms_match}, control_t1={cfg.control_t1}): "
        f"{model.num_trainable_parameters():,} trainable params",
        flush=True,
    )

    coding_items = build_coding_split("train", args.n_coding, seed=args.seed)
    ext_coding = load_external_coding_dataset(args.code_data) if args.code_data else []
    latent_all = build_train(args.n_per_latent_task, seed=args.seed, difficulty="mixed")
    latent_tasks = [x for x in latent_all if x["task"] != "ret"]
    ret_bank = [x for x in latent_all if x["task"] == "ret"] + list(CODING_RETENTION_ITEMS)
    cot_items = load_cot_ret(args.cot_ret, args.cot_ret_n) if (args.cot_ret and Path(args.cot_ret).exists()) else []

    params = model.trainable_state()

    def _is_lora_group(k: str) -> bool:
        return ("lora_" in k) or ("pass_delta" in k) or ("rem_delta" in k)

    # Decoupled v4.1 Open-Channel Gate Pacing:
    # Only noise-free `g_state_base` gets fast `--gate-lr`; `gamma` scales by 1/sqrt(N_mixers);
    # pass/rem/dkappa get 0.4 * `--lr` to prevent (1+tanh(dkappa))^16 blowup.
    gate_state_keys = [k for k in params if not _is_lora_group(k) and k.endswith("g_state_base")]
    gate_gamma_keys = [k for k in params if not _is_lora_group(k) and k.endswith(".gamma")]
    gate_slow_keys = [
        k
        for k in params
        if not _is_lora_group(k)
        and k not in gate_state_keys
        and k not in gate_gamma_keys
        and any(p in k for p in ("_pass", "_rem", "delta_kappa", "dkappa_", "residual_gates"))
    ]
    proj_wd_keys = [
        k
        for k in params
        if not _is_lora_group(k)
        and k not in gate_state_keys
        and k not in gate_gamma_keys
        and k not in gate_slow_keys
        and not LoopedQwen38Flash.is_no_weight_decay_key(k)
    ]
    proj_nowd_keys = [
        k
        for k in params
        if not _is_lora_group(k)
        and k not in gate_state_keys
        and k not in gate_gamma_keys
        and k not in gate_slow_keys
        and k not in proj_wd_keys
    ]
    lora_wd_keys = [
        k for k in params if _is_lora_group(k) and not LoopedQwen38Flash.is_no_weight_decay_key(k)
    ]
    lora_nowd_keys = [
        k for k in params if _is_lora_group(k) and LoopedQwen38Flash.is_no_weight_decay_key(k)
    ]

    gamma_lr = args.lr / math.sqrt(float(max(1, len(gate_gamma_keys))))
    slow_lr = args.lr * 0.40
    opt_groups = [
        ("gate_state", gate_state_keys, optim.AdamW(learning_rate=args.gate_lr, weight_decay=0.0), args.gate_lr),
        ("gate_gamma", gate_gamma_keys, optim.AdamW(learning_rate=gamma_lr, weight_decay=0.0), gamma_lr),
        ("gate_slow", gate_slow_keys, optim.AdamW(learning_rate=slow_lr, weight_decay=0.0), slow_lr),
        ("proj_nowd", proj_nowd_keys, optim.AdamW(learning_rate=args.lr, weight_decay=0.0), args.lr),
        ("proj_wd", proj_wd_keys, optim.AdamW(learning_rate=args.lr, weight_decay=0.01), args.lr),
        ("lora_wd", lora_wd_keys, optim.AdamW(learning_rate=args.lora_lr, weight_decay=0.01), args.lora_lr),
        ("lora_nowd", lora_nowd_keys, optim.AdamW(learning_rate=args.lora_lr, weight_decay=0.0), args.lora_lr),
    ]
    for _, keys, opt, _ in opt_groups:
        if keys:
            opt.init({k: params[k] for k in keys})

    from qwen4_chat_utils import encode_text_with_specials

    dflash_taps = _valid_flash_dflash_taps(model) if args.lam_dflash > 0.0 else ()
    stop_toks = encode_text_with_specials(tok, "</think>", allow_special=True)
    stop_token_id = int(stop_toks[-1]) if (args.lam_stop > 0.0 and stop_toks) else None
    loss_fn = build_flash_step_loss(
        model,
        lam_kl=args.lam_kl,
        lam_mtp=args.lam_mtp,
        lam_dflash=args.lam_dflash,
        dflash_taps=dflash_taps,
        stop_token_id=stop_token_id,
        lam_stop=args.lam_stop,
        lam_margin=args.lam_margin,
        state_margin=args.state_margin,
        lam_prog=args.lam_prog,
        prog_margin=args.prog_margin,
        train_control_t1=args.train_control_t1,
    )
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    mx.set_cache_limit(2 * 1024**3)
    if args.memory_limit_gb > 0:
        try:
            mx.set_memory_limit(int(args.memory_limit_gb * (1024**3)))
        except Exception:
            pass
    mx.clear_cache()
    mx.reset_peak_memory()

    efforts = ("low", "high", "xhigh")
    log_path = out / "train.jsonl"
    val_log_path = out / "val.jsonl"
    best_val_nll = float("inf")
    val_batches: List[Tuple[mx.array, int]] = []
    if args.val_every > 0 and args.val_n > 0:
        val_rng = random.Random(args.seed + 9091)
        val_pool = build_coding_split("val", max(32, args.val_n * 2), seed=args.seed)
        if len(ext_coding) > 32:
            # Hold out last 32 distilled rows from training when building validation
            val_ext = ext_coding[-min(32, max(8, len(ext_coding) // 20)) :]
            ext_coding = ext_coding[: len(ext_coding) - len(val_ext)]
            val_pool = val_ext + val_pool
        val_rng.shuffle(val_pool)
        for vc in val_pool:
            enc_v = encode_supervised(
                tok,
                vc,
                min(args.seq_len, 2048),
                enable_thinking=bool(vc.get("reasoning")),
                reasoning_effort="high",
                drop_truncated=True,
            )
            if enc_v is not None:
                val_batches.append(enc_v)
                if len(val_batches) >= args.val_n:
                    break

    def _run_val(cur_step: int) -> Optional[dict]:
        if not val_batches:
            return None
        was_tr = model.training
        if was_tr:
            super(LoopedQwen38Flash, model).train(False)
        try:
            s_d1, s_t2, s_t3, tot_tok = 0.0, 0.0, 0.0, 0
            for v_ids, v_plen in val_batches:
                nt = int(v_ids.shape[1]) - v_plen
                if nt <= 0:
                    continue
                v_anc, v_s0, _ = model.compute_stem(v_ids)
                v_sl = slice(v_plen - 1, -1)
                v_tgt = v_ids[:, v_plen:]
                h_d1 = model.forward_control_t1(v_anc, logit_slice=v_sl, skip_lm_head=True)
                c_d1 = float(model.chunked_lm_ce_loss(h_d1, v_tgt, chunk_size=64).item())
                del h_d1
                if args.train_control_t1:
                    c_t2 = c_t3 = c_d1
                else:
                    h_t2 = model.forward_from_stem(v_anc, v_s0, num_passes=2, deep_supervision=False, logit_slice=v_sl, skip_lm_head=True)
                    c_t2 = float(model.chunked_lm_ce_loss(h_t2, v_tgt, chunk_size=64).item())
                    del h_t2
                    h_t3 = model.forward_from_stem(v_anc, v_s0, num_passes=3, deep_supervision=False, logit_slice=v_sl, skip_lm_head=True)
                    c_t3 = float(model.chunked_lm_ce_loss(h_t3, v_tgt, chunk_size=64).item())
                    del h_t3
                del v_anc, v_s0
                s_d1 += c_d1 * nt
                s_t2 += c_t2 * nt
                s_t3 += c_t3 * nt
                tot_tok += nt
            mx.clear_cache()
            if tot_tok == 0:
                return None
            n_d1 = s_d1 / tot_tok
            n_t2 = s_t2 / tot_tok
            n_t3 = s_t3 / tot_tok
            vrec = {
                "step": cur_step,
                "tokens": tot_tok,
                "nll_d1": round(n_d1, 5),
                "nll_t2": round(n_t2, 5),
                "nll_t3": round(n_t3, 5),
                "state_gain_t3": round(n_d1 - n_t3, 5),
                "prog_gain_t3": round(n_t2 - n_t3, 5),
                **model.gate_diagnostics(),
            }
            with val_log_path.open("a") as vf:
                vf.write(json.dumps(vrec) + "\n")
            print(f"[val step {cur_step:4d}] {json.dumps(vrec)}", flush=True)
            return vrec
        finally:
            if was_tr:
                super(LoopedQwen38Flash, model).train(True)
    resume_st_path = out / "_resume_state.safetensors"
    resume_meta_path = out / "_resume_meta.pkl"
    start_step = 0

    if args.auto_resume and resume_st_path.exists() and resume_meta_path.exists():
        meta_blob = pickle.loads(resume_meta_path.read_bytes())
        start_step = int(meta_blob["next_step"])
        rng.setstate(meta_blob["rng_state"])
        saved_arrays = dict(mx.load(str(resume_st_path)))
        model.load_weights([(k[6:], v) for k, v in saved_arrays.items() if k.startswith("model.")], strict=False)
        for gname, keys, opt, _ in opt_groups:
            if not keys:
                continue
            pfx = f"opt.{gname}."
            sub = [(k[len(pfx) :], v) for k, v in saved_arrays.items() if k.startswith(pfx)]
            if sub:
                restore_flat_adamw_state(opt, sub)
        mx.eval(model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys])

    if start_step == 0 and val_batches:
        _run_val(0)

    with log_path.open("a") as logf:
        for step in range(start_step, args.steps):
            t0 = time.time()
            lora_frozen = bool((not args.train_control_t1) and step < int(args.freeze_lora_steps))
            accum_grads: Dict[str, mx.array] = {
                k: mx.zeros_like(v) for k, v in model.trainable_state().items()
            }
            step_losses: List[float] = []
            step_kls: List[float] = []
            step_mtps: List[float] = []
            step_taps: List[float] = []
            step_margins: List[float] = []
            step_progs: List[float] = []
            sampled_Ts: List[int] = []

            micro_target = 1 if args.dry_run else max(1, args.grad_accum)
            for _ in range(micro_target):
                T = (
                    1
                    if args.train_control_t1
                    else (
                        args.force_passes
                        if args.force_passes > 0
                        else sample_depth(rng, args.max_train_passes, args.t2_prob)
                    )
                )
                sampled_Ts.append(T)
                weights = [1.0] if args.train_control_t1 else pass_weights(T, final_only=not args.multi_coda_ds)
                use_think = rng.random() < args.thinking_mix
                effort = rng.choice(efforts)
                is_ret = rng.random() < args.ret_frac and bool(ret_bank or cot_items)
                elide_frac_mb = 0.0

                if is_ret:
                    if ext_coding and rng.random() < 0.35:
                        item = rng.choice(ext_coding)
                    elif cot_items and rng.random() < 0.35:
                        item = rng.choice(cot_items)
                    else:
                        item = rng.choice(ret_bank + coding_items[:100])
                    ids = encode_retention(tok, item, args.seq_len, enable_thinking=use_think, reasoning_effort=effort)
                    prompt_len = 0
                    chosen_think = use_think
                else:
                    ext_p = max(0.0, min(1.0, float(args.ext_coding_frac))) if ext_coding else 0.0
                    code_cut = ext_p + 0.54 * (1.0 - ext_p)
                    encoded = None
                    chosen_think = use_think
                    elide_frac_mb = (
                        float(args.elide_think_frac)
                        if (
                            T >= 3
                            and args.elide_think_prob > 0.0
                            and rng.random() < args.elide_think_prob
                        )
                        else 0.0
                    )
                    for _try in range(16):
                        r_pool = rng.random()
                        cand = (
                            rng.choice(ext_coding)
                            if (ext_coding and r_pool < ext_p)
                            else (rng.choice(coding_items) if r_pool < code_cut else rng.choice(latent_tasks))
                        )
                        cand_think = bool(cand.get("reasoning")) if args.respect_item_thinking else use_think
                        cand_effort = effort
                        if cand_think and args.match_effort_to_len:
                            from qwen4_chat_utils import encode_text_with_specials

                            r_toks = len(encode_text_with_specials(tok, cand.get("reasoning") or "", allow_special=False))
                            cand_effort = "low" if r_toks < 2048 else ("high" if r_toks < 8192 else "xhigh")
                        encoded = encode_supervised(
                            tok,
                            cand,
                            args.seq_len,
                            enable_thinking=cand_think,
                            reasoning_effort=cand_effort,
                            drop_truncated=args.drop_truncated,
                            elide_think_frac=elide_frac_mb if cand_think else 0.0,
                            rng=rng,
                        )
                        if encoded is not None:
                            chosen_think = cand_think
                            break
                    if encoded is None:
                        chosen_think = False
                        elide_frac_mb = 0.0
                        encoded = encode_supervised(tok, rng.choice(latent_tasks), args.seq_len, enable_thinking=False)
                    assert encoded is not None
                    ids, prompt_len = encoded

                # 1. Run frozen stem (or prelude for d=1 control) outside autograd
                if args.train_control_t1 and not is_ret and args.lam_kl <= 0.0:
                    anchor, stem_cap = model.compute_prelude(ids)
                    s0 = None
                    mx.eval(anchor)
                else:
                    anchor, s0, stem_cap = model.compute_stem(
                        ids, capture_layers=dflash_taps if (is_ret and dflash_taps) else None
                    )
                    mx.eval(anchor, s0, *stem_cap.values())

                # 2. Compute T=1 teacher top-K logprobs outside autograd when needed
                ref_idx = ref_top_lp = ref_taps = ref_stop_lp = None
                step_is_direct_sup = (not is_ret) and (not chosen_think)
                mb_elided = (not is_ret) and chosen_think and (elide_frac_mb > 0.0)
                want_sup_kl = (
                    (not is_ret)
                    and (not mb_elided)
                    and args.lam_kl > 0.0
                    and (args.kl_on_all or (step_is_direct_sup and args.kl_on_direct))
                )
                if is_ret and s0 is not None:
                    L = int(ids.shape[1])
                    l_slice = slice(max(0, L - args.kl_window), L)
                    if dflash_taps:
                        ref_logits, coda_taps = model.head_from_core(
                            s0,
                            ablate_coda_lora=True,
                            ckpt=False,
                            logit_slice=l_slice,
                            capture_layers=dflash_taps,
                        )
                        ref_taps = {k: mx.stop_gradient(v) for k, v in {**stem_cap, **coda_taps}.items()}
                    else:
                        ref_logits = model.head_from_core(
                            s0, ablate_coda_lora=True, ckpt=False, logit_slice=l_slice
                        )
                    ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=args.kl_topk)
                    if stop_token_id is not None:
                        rl_f32 = ref_logits.astype(mx.float32)
                        ref_stop_lp = mx.stop_gradient(rl_f32[..., stop_token_id] - mx.logsumexp(rl_f32, axis=-1))
                    del ref_logits
                    mx.eval(ref_idx, ref_top_lp, *([ref_stop_lp] if ref_stop_lp is not None else []), *(ref_taps.values() if ref_taps else []))
                elif want_sup_kl and s0 is not None:
                    L = int(ids.shape[1])
                    ce_len = max(0, (L - 1) - (prompt_len - 1))
                    if ce_len > 0:
                        w = min(ce_len, args.kl_window)
                        l_slice = slice((L - 1) - w, L - 1)
                        ref_logits = model.head_from_core(
                            s0, ablate_coda_lora=True, ckpt=False, logit_slice=l_slice
                        )
                        ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=args.kl_topk)
                        if stop_token_id is not None and chosen_think:
                            rl_f32 = ref_logits.astype(mx.float32)
                            ref_stop_lp = mx.stop_gradient(rl_f32[..., stop_token_id] - mx.logsumexp(rl_f32, axis=-1))
                        del ref_logits
                        mx.eval(ref_idx, ref_top_lp, *([ref_stop_lp] if ref_stop_lp is not None else []))

                # 3. Compute d=1 state-margin & progressive (T-1) references outside autograd
                ce_ao_ref = None
                ce_prev_ref = None
                force_carry_mb = False
                if (not is_ret) and (not args.train_control_t1) and (not lora_frozen):
                    if args.anchor_dropout > 0.0 and rng.random() < args.anchor_dropout:
                        force_carry_mb = True
                    elif args.lam_margin > 0.0 or (T >= 3 and args.lam_prog > 0.0):
                        was_tr = model.training
                        if was_tr:
                            super(LoopedQwen38Flash, model).train(False)
                        try:
                            if args.lam_margin > 0.0 and not mb_elided:
                                h_ao_m = model.forward_control_t1(
                                    anchor, logit_slice=slice(prompt_len - 1, -1), skip_lm_head=True
                                )
                                ce_ao_ref = mx.stop_gradient(
                                    model.chunked_lm_ce_loss(h_ao_m, ids[:, prompt_len:], chunk_size=64)
                                )
                                mx.eval(ce_ao_ref)
                                del h_ao_m
                            if T >= 3 and args.lam_prog > 0.0 and s0 is not None:
                                h_prev_m = model.forward_from_stem(
                                    anchor,
                                    s0,
                                    num_passes=T - 1,
                                    deep_supervision=False,
                                    logit_slice=slice(prompt_len - 1, -1),
                                    skip_lm_head=True,
                                )
                                ce_prev_ref = mx.stop_gradient(
                                    model.chunked_lm_ce_loss(h_prev_m, ids[:, prompt_len:], chunk_size=64)
                                )
                                mx.eval(ce_prev_ref)
                                del h_prev_m
                        finally:
                            if was_tr:
                                super(LoopedQwen38Flash, model).train(True)
                mx.clear_cache()

                for attempt in range(4):
                    try:
                        (loss, aux), grads = loss_and_grad(
                            ids,
                            anchor,
                            s0,
                            stem_cap,
                            prompt_len,
                            weights,
                            is_ret,
                            want_sup_kl and (ref_idx is not None),
                            ref_idx,
                            ref_top_lp,
                            ref_taps,
                            ref_stop_lp,
                            ce_ao_ref,
                            ce_prev_ref,
                            force_carry_mb,
                        )
                        flat_g = dict(tree_flatten(grads))
                        ce_terms, kl_v, mtp_v, tap_v, mar_v, prog_v = aux
                        mx.eval(loss, kl_v, mtp_v, tap_v, mar_v, prog_v, *flat_g.values())
                        break
                    except RuntimeError as exc:
                        if "METAL" in str(exc) and attempt < 3:
                            mx.clear_cache()
                            time.sleep(1.0)
                            continue
                        raise

                inv_acc = 1.0 / float(micro_target)
                for k in accum_grads:
                    if lora_frozen and _is_lora_group(k):
                        continue
                    if k in flat_g:
                        accum_grads[k] = accum_grads[k] + flat_g[k] * inv_acc
                mx.eval(*accum_grads.values())
                mx.synchronize()
                step_losses.append(float(loss.item()))
                step_kls.append(float(kl_v.item()))
                step_mtps.append(float(mtp_v.item()))
                step_taps.append(float(tap_v.item()))
                step_margins.append(float(mar_v.item()))
                step_progs.append(float(prog_v.item()))
                del anchor, s0, stem_cap, grads, flat_g, ref_idx, ref_top_lp, ref_taps, ref_stop_lp, ce_ao_ref, ce_prev_ref
                mx.clear_cache()

            # Per-group norm clipping so LoRA norms never starve 1D gate gradients
            non_lora_keys = [k for k in accum_grads if not _is_lora_group(k)]
            lora_keys_all = [k for k in accum_grads if _is_lora_group(k)]
            sq_gate = sum((mx.sum(accum_grads[k].astype(mx.float32) ** 2) for k in non_lora_keys), mx.array(0.0, dtype=mx.float32))
            sq_lora = sum((mx.sum(accum_grads[k].astype(mx.float32) ** 2) for k in lora_keys_all), mx.array(0.0, dtype=mx.float32))
            gnorm_gate = mx.sqrt(sq_gate)
            gnorm_lora = mx.sqrt(sq_lora)
            gnorm_tot = mx.sqrt(sq_gate + sq_lora)
            mx.eval(gnorm_gate, gnorm_lora, gnorm_tot)
            gnorm_val = float(gnorm_tot.item())
            loss_mean = sum(step_losses) / len(step_losses)
            if not math.isfinite(gnorm_val) or not math.isfinite(loss_mean):
                raise RuntimeError(f"Non-finite Qwen4 training state at step {step}: loss={loss_mean}, gnorm={gnorm_val}")
            clip_gate = mx.minimum(1.0, 1.0 / (gnorm_gate + 1e-6))
            clip_lora = mx.minimum(1.0, 1.0 / (gnorm_lora + 1e-6))
            clipped = {
                k: accum_grads[k] * (clip_lora if _is_lora_group(k) else clip_gate)
                for k in accum_grads
            }

            scale = lr_at(step, args.steps)
            cur_params = model.trainable_state()
            upd: Dict[str, mx.array] = {}
            for gname, keys, opt, base_lr in opt_groups:
                if not keys:
                    continue
                if lora_frozen and gname.startswith("lora_"):
                    continue
                opt.learning_rate = base_lr * scale
                upd.update(
                    opt.apply_gradients(
                        {k: clipped[k] for k in keys},
                        {k: cur_params[k] for k in keys},
                    )
                )
            model.load_weights(list(upd.items()), strict=False)
            mx.eval(model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys])
            mx.clear_cache()

            gdiag = model.gate_diagnostics()
            rec = {
                "step": step,
                "lora_frozen": lora_frozen,
                "Ts": sampled_Ts,
                "loss": loss_mean,
                "kl": sum(step_kls) / len(step_kls),
                "mtp_ce": sum(step_mtps) / len(step_mtps),
                "margin": sum(step_margins) / len(step_margins),
                "prog": sum(step_progs) / len(step_progs),
                "dflash_align": sum(step_taps) / len(step_taps),
                "grad_norm": gnorm_val,
                "lr_scale": scale,
                "sec": time.time() - t0,
                "peak_gb": mx.get_peak_memory() / 1e9,
                **gdiag,
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(
                f"step {step:4d} Ts={sampled_Ts} loss={rec['loss']:.4f} "
                f"kl={rec['kl']:.4f} mar={rec['margin']:.4f} prog={rec['prog']:.4f} "
                f"|gs|={rec.get('mean_abs_tanh_gs', 0.0):.4f} gnorm={rec['grad_norm']:.3f} "
                f"{rec['sec']:.1f}s peak={rec['peak_gb']:.2f}GB",
                flush=True,
            )
            if args.val_every > 0 and ((step + 1) % args.val_every == 0 or step + 1 == args.steps):
                vrec = _run_val(step + 1)
                if vrec is not None:
                    score_v = vrec["nll_d1"] if args.train_control_t1 else vrec["nll_t3"]
                    open_ok = args.train_control_t1 or (vrec["state_gain_t3"] > 0.005)
                    if open_ok and score_v < best_val_nll:
                        best_val_nll = score_v
                        bp = out / "ckpt_best.safetensors"
                        model.save_adapters(str(bp), extra={"step": step + 1, "T_max": args.max_train_passes, "val": vrec})
                        print(f"  [best] saved {bp} (nll={score_v:.5f}, state_gain_t3={vrec['state_gain_t3']:+.5f})", flush=True)
                        if args.post_ckpt_cmd:
                            import subprocess as _sp

                            _sp.call(args.post_ckpt_cmd.replace("{ckpt}", str(bp)), shell=True)
            if (step + 1) % args.ckpt_every == 0 or step + 1 == args.steps:
                p = out / f"ckpt_{step + 1}.safetensors"
                model.save_adapters(str(p), extra={"step": step + 1, "T_max": args.max_train_passes})
                print(f"  saved {p}", flush=True)
                if args.post_ckpt_cmd:
                    import subprocess as _sp

                    _sp.call(args.post_ckpt_cmd.replace("{ckpt}", str(p)), shell=True)
            if args.auto_resume and not args.dry_run and ((step + 1) % 10 == 0):
                bundle: Dict[str, mx.array] = {f"model.{k}": v for k, v in model.trainable_state().items()}
                for gname, keys, opt, _ in opt_groups:
                    if not keys:
                        continue
                    for ok, ov in tree_flatten(opt.state):
                        if isinstance(ov, mx.array):
                            bundle[f"opt.{gname}.{ok}"] = ov
                tmp_st = out / "_resume_state.tmp.safetensors"
                tmp_meta = out / "_resume_meta.tmp.pkl"
                mx.save_safetensors(str(tmp_st), bundle)
                tmp_meta.write_bytes(pickle.dumps({"next_step": step + 1, "rng_state": rng.getstate()}))
                os.replace(tmp_st, resume_st_path)
                os.replace(tmp_meta, resume_meta_path)
            if args.dry_run and step >= 1:
                break

    if resume_st_path.exists():
        resume_st_path.unlink()
    if resume_meta_path.exists():
        resume_meta_path.unlink()
    print("done")


if __name__ == "__main__":
    main()
