"""Coding-first Looped Qwen3.8-27B trainer with <think> synergy, detached stem,
all-depth top-K KL retention, joint LoopMTP supervision, and DFlash2 tap alignment.

Key improvements over Gate 3/4 ``train_loop.py``:
  * Detaches the 40-layer frozen stem (prelude + pass-0 core) via
    ``model.compute_stem`` *outside* ``nn.value_and_grad`` and reuses ``s_0``
    to compute ``T=1`` KL reference top-K distributions without a second 40-layer
    forward pass—slashing peak training RAM from 108 GB to ~45–55 GB.
  * Slices target positions *before* ``lm_head`` (``logit_slice``) and guards
    against prompt truncation so user-prompt tokens are never trained with CE.
  * Applies KL retention across **all** sampled depths ``T in {2, 3, 4}`` (fixes
    the ``if is_ret: T = 2`` bug that caused ``T>=3`` CoT regressions).
  * Preserves Qwen3.8's RL-trained coding & ``<think>`` capabilities by training
    across both ``enable_thinking=True`` (concise ``low``/``medium``/``xhigh``)
    and ``enable_thinking=False`` on verified coding bug-fixes, external/distilled
    coding traces, and hard algorithmic tasks.
  * Supports true gradient accumulation (``--grad-accum``), zero weight decay on
    all 1D norms/gates/pass-scales, optional joint LoopMTP loss (``--lam-mtp``),
    and DFlash2 tap alignment (``--lam-dflash``).

Usage:
  python train_loop.py --steps 2000 --grad-accum 8 --seq-len 1024 --out runs/v2_coder
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from data.coding_tasks import (
    CODING_RETENTION_ITEMS,
    build_coding_split,
    load_external_coding_dataset,
)
from data.latent_tasks import build_train
from looped_qwen38 import (
    DFLASH2_DEFAULT_LAYERS,
    LoopedQwen38,
    LoopConfig,
    install_chunked_gated_delta_training,
)
from speculative import attach_mtp, resolve_mtp_file


def pass_weights(T: int, final_only: bool = False) -> List[float]:
    """Pass 0 is frozen; either supervise final pass only (1x coda) or quadratic multi-pass."""
    if T <= 1:
        return [1.0]
    if final_only:
        return [0.0] * (T - 1) + [1.0]
    raw = [float(p * p) for p in range(1, T)]
    s = sum(raw)
    return [0.0] + [r / s for r in raw]


COT_PROMPT = (
    "Solve the math word problem. Think step by step, then write the final "
    "answer as: #### <number>\n\nProblem: {q}\nAnswer:"
)


def load_cot_ret(path: str, n: int) -> List[dict]:
    """Full CoT traces from GSM8K train (disjoint from every eval split)."""
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()[:n]
    out = []
    for r in rows:
        ans = re.sub(r"<<[^>]*>>", "", r["answer"]).strip()
        out.append(
            {"task": "cot_ret", "prompt": COT_PROMPT.format(q=r["question"].strip()), "answer": ans}
        )
    return out


def _apply_template_safe(
    tok,
    messages: List[dict],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool,
    reasoning_effort: str = "medium",
) -> List[int]:
    from qwen4_chat_utils import render_chat_ids

    return render_chat_ids(
        tok,
        messages,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )


def _elide_reasoning_span(r_text: str, elide_frac: float, rng: Optional[random.Random] = None) -> Tuple[str, bool]:
    """Compress intermediate `<think>` clauses so `T >= 3` must bridge skipped steps in latent passes."""
    if elide_frac <= 0.0 or len(r_text) < 400:
        return r_text, False
    import re as _re

    clauses = [c.strip() for c in _re.split(r"(?<=[.!?])\s+|\n{2,}", r_text.strip()) if c.strip()]
    if len(clauses) < 7:
        return r_text, False
    n_drop = max(1, min(len(clauses) - 4, int(round(len(clauses) * float(elide_frac)))))
    max_start = len(clauses) - 2 - n_drop
    if max_start < 1:
        return r_text, False
    start = rng.randint(1, max_start) if rng is not None else max(1, max_start // 2)
    kept = clauses[:start] + clauses[start + n_drop :]
    return "\n".join(kept), True


def encode_supervised(
    tok,
    item: dict,
    seq_len: int,
    *,
    enable_thinking: bool = False,
    reasoning_effort: str = "low",
    drop_truncated: bool = False,
    elide_think_frac: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Optional[Tuple[mx.array, int]]:
    """Encode a supervised ``(prompt[, reasoning], answer)`` or ``messages`` item.

    Returns ``(token_ids_[1, L], prompt_len)`` or ``None`` if the prompt alone
    cannot leave at least 4 supervised assistant tokens within ``seq_len`` (or
    if ``drop_truncated=True`` and ``len(full_ids) > seq_len``).
    """
    if "messages" in item and isinstance(item["messages"], list) and len(item["messages"]) >= 2:
        msgs = item["messages"]
        prefix_msgs = msgs[:-1]
        full_ids = _apply_template_safe(
            tok,
            msgs,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        prompt_ids = _apply_template_safe(
            tok,
            prefix_msgs,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
    else:
        user_msgs = [{"role": "user", "content": item["prompt"]}]
        use_think = bool(enable_thinking and item.get("reasoning"))
        prompt_ids = _apply_template_safe(
            tok,
            user_msgs,
            add_generation_prompt=True,
            enable_thinking=use_think,
            reasoning_effort=reasoning_effort,
        )
        ans_text = str(item.get("answer") or "")
        if use_think:
            r_raw, _ = _elide_reasoning_span(str(item["reasoning"]), elide_think_frac, rng)
            full_msgs = user_msgs + [
                {
                    "role": "assistant",
                    "content": ans_text,
                    "reasoning_content": r_raw,
                }
            ]
            full_ids = _apply_template_safe(
                tok,
                full_msgs,
                add_generation_prompt=False,
                enable_thinking=True,
                reasoning_effort=reasoning_effort,
            )
            # Guarantee exact prefix match & preserved reasoning even if template strips reasoning_content
            if (
                len(full_ids) <= len(prompt_ids) + 2
                or full_ids[: len(prompt_ids)] != prompt_ids
            ):
                from qwen4_chat_utils import decode_tokens_keep_think, encode_text_with_specials

                tail_str = decode_tokens_keep_think(tok, prompt_ids[-6:])
                r_clean = r_raw.strip()
                think_open = [] if "<think>" in tail_str else encode_text_with_specials(tok, "<think>\n", allow_special=True)
                r_ids = encode_text_with_specials(tok, r_clean + "\n", allow_special=False)
                think_close = encode_text_with_specials(tok, "</think>\n\n", allow_special=True)
                a_ids = encode_text_with_specials(tok, ans_text, allow_special=False)
                cont_ids = think_open + r_ids + think_close + a_ids
                eos_id = getattr(tok, "eos_token_id", None)
                if eos_id is not None and (not cont_ids or cont_ids[-1] != eos_id):
                    cont_ids.append(int(eos_id))
                full_ids = prompt_ids + cont_ids
        else:
            from qwen4_chat_utils import encode_text_with_specials

            ans_ids = encode_text_with_specials(tok, ans_text.lstrip(), allow_special=False)
            eos_id = getattr(tok, "eos_token_id", None)
            if eos_id is not None and (not ans_ids or ans_ids[-1] != eos_id):
                ans_ids.append(int(eos_id))
            full_ids = prompt_ids + ans_ids

    if len(prompt_ids) > seq_len - 4:
        return None
    if drop_truncated and len(full_ids) > seq_len:
        return None
    ids = full_ids[:seq_len]
    prompt_len = len(prompt_ids)
    if len(ids) <= prompt_len:
        return None
    return mx.array([ids], dtype=mx.int32), prompt_len


def encode_retention(
    tok,
    item: dict,
    seq_len: int,
    *,
    enable_thinking: bool = False,
    reasoning_effort: str = "medium",
) -> mx.array:
    sup = (
        encode_supervised(
            tok,
            item,
            seq_len,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        if item.get("answer") or item.get("messages")
        else None
    )
    if sup is not None:
        return sup[0]
    msgs = [{"role": "user", "content": item["prompt"]}]
    pids = _apply_template_safe(
        tok,
        msgs,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )
    return mx.array([pids[-seq_len:]], dtype=mx.int32)


def extract_topk_teacher(ref_logits: mx.array, k: int = 128) -> Tuple[mx.array, mx.array]:
    """Compress teacher logits ``[B, W, V]`` into ``(topk_idx, topk_logprobs)``
    outside ``value_and_grad`` so full-vocab teacher tensors are freed immediately.
    """
    f32 = ref_logits.astype(mx.float32)
    V = f32.shape[-1]
    kk = min(k, V)
    lse = mx.logsumexp(f32, axis=-1, keepdims=True)
    logp = f32 - lse
    if kk == V:
        idx = mx.broadcast_to(mx.arange(V, dtype=mx.int32)[None, None, :], f32.shape)
        return mx.stop_gradient(idx), mx.stop_gradient(logp)
    idx = mx.argpartition(logp, kth=-kk, axis=-1)[..., -kk:]
    top_lp = mx.take_along_axis(logp, idx, axis=-1)
    return mx.stop_gradient(idx), mx.stop_gradient(top_lp)


def sparse_kl_div(student_logits: mx.array, ref_idx: mx.array, ref_top_lp: mx.array) -> mx.array:
    """Memory-frugal KL(teacher_topK || student) with residual tail mass accounting."""
    s_f32 = student_logits.astype(mx.float32)
    s_lse = mx.logsumexp(s_f32, axis=-1, keepdims=True)
    s_top_lp = mx.take_along_axis(s_f32, ref_idx, axis=-1) - s_lse

    p_top = mx.exp(ref_top_lp)
    kl_top = mx.sum(p_top * (ref_top_lp - s_top_lp), axis=-1)

    # Account for any remaining tail probability mass (typically < 1e-4)
    p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
    s_prob_sum = mx.minimum(mx.sum(mx.exp(s_top_lp), axis=-1), 1.0 - 1e-7)
    q_tail = mx.maximum(1.0 - s_prob_sum, 1e-7)
    kl_tail = p_tail * (mx.log(p_tail) - mx.log(q_tail))
    return mx.mean(kl_top + mx.maximum(kl_tail, 0.0))


def chunked_sparse_kl_loss(
    model: LoopedQwen38,
    normed_h: mx.array,
    ref_idx: mx.array,
    ref_top_lp: mx.array,
    chunk_size: int = 64,
    stop_token_id: Optional[int] = None,
    ref_stop_lp: Optional[mx.array] = None,
    lam_stop: float = 0.0,
) -> mx.array:
    """Compute ``sparse_kl_div(model._project_logits(normed_h), ref_idx, ref_top_lp)``
    in checkpointed 64-token slices so 248k-vocab logits/grads never monopolize Metal.
    Optionally adds Fix 1 from V3_OUTCOME_AND_RECOVERY_PLAN.md: a one-sided
    ``</think>`` stopping-token KL guard penalizing excess ``log p(</think>)`` above
    Stock T=1 to prevent premature termination on long xhigh reasoning chains.
    """
    W = int(normed_h.shape[1])
    if W <= 0:
        return mx.array(0.0, dtype=mx.float32)

    use_stop = (
        stop_token_id is not None
        and ref_stop_lp is not None
        and lam_stop > 0.0
    )

    def _slice_kl(h_c: mx.array, idx_c: mx.array, lp_c: mx.array) -> mx.array:
        lg_c = model._project_logits(h_c)
        s_f32 = lg_c.astype(mx.float32)
        s_lse = mx.logsumexp(s_f32, axis=-1, keepdims=True)
        s_top_lp = mx.take_along_axis(s_f32, mx.stop_gradient(idx_c), axis=-1) - s_lse
        lp_stop = mx.stop_gradient(lp_c)
        p_top = mx.exp(lp_stop)
        kl_top = mx.sum(p_top * (lp_stop - s_top_lp), axis=-1)
        p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
        s_prob_sum = mx.minimum(mx.sum(mx.exp(s_top_lp), axis=-1), 1.0 - 1e-7)
        q_tail = mx.maximum(1.0 - s_prob_sum, 1e-7)
        kl_tail = p_tail * (mx.log(p_tail) - mx.log(q_tail))
        return mx.sum(kl_top + mx.maximum(kl_tail, 0.0))

    def _slice_kl_with_stop(
        h_c: mx.array, idx_c: mx.array, lp_c: mx.array, rstop_c: mx.array
    ) -> mx.array:
        lg_c = model._project_logits(h_c)
        s_f32 = lg_c.astype(mx.float32)
        s_lse = mx.logsumexp(s_f32, axis=-1, keepdims=True)
        s_top_lp = mx.take_along_axis(s_f32, mx.stop_gradient(idx_c), axis=-1) - s_lse
        lp_stop = mx.stop_gradient(lp_c)
        p_top = mx.exp(lp_stop)
        kl_top = mx.sum(p_top * (lp_stop - s_top_lp), axis=-1)
        p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
        s_prob_sum = mx.minimum(mx.sum(mx.exp(s_top_lp), axis=-1), 1.0 - 1e-7)
        q_tail = mx.maximum(1.0 - s_prob_sum, 1e-7)
        kl_tail = p_tail * (mx.log(p_tail) - mx.log(q_tail))
        s_stop_lp = s_f32[..., int(stop_token_id)] - s_lse[..., 0]
        excess = mx.maximum(0.0, s_stop_lp - mx.stop_gradient(rstop_c))
        return mx.sum(kl_top + mx.maximum(kl_tail, 0.0) + lam_stop * (excess * excess))

    ckpt_kl = mx.checkpoint(_slice_kl_with_stop if use_stop else _slice_kl)
    total = mx.array(0.0, dtype=mx.float32)
    pos = 0
    cs = max(16, int(chunk_size))
    while pos < W:
        end = min(pos + cs, W)
        if use_stop:
            total = total + ckpt_kl(
                normed_h[:, pos:end, :],
                ref_idx[:, pos:end, :],
                ref_top_lp[:, pos:end, :],
                ref_stop_lp[:, pos:end],
            )
        else:
            total = total + ckpt_kl(
                normed_h[:, pos:end, :], ref_idx[:, pos:end, :], ref_top_lp[:, pos:end, :]
            )
        pos = end
    return total / float(W * int(normed_h.shape[0]))


def _valid_dflash_taps(model: LoopedQwen38) -> Tuple[int, ...]:
    n_total = len(model.layers)
    return tuple(l for l in DFLASH2_DEFAULT_LAYERS if model.cfg.core_start <= l < n_total)


def build_step_loss(
    model: LoopedQwen38,
    lam_kl: float,
    lam_mtp: float,
    lam_dflash: float,
    dflash_taps: Tuple[int, ...],
    stop_token_id: Optional[int] = None,
    lam_stop: float = 0.0,
    lam_margin: float = 0.0,
    state_margin: float = 0.02,
    lam_prog: float = 0.0,
    prog_margin: float = 0.01,
    train_control_t1: bool = False,
):
    use_mtp = model.mtp is not None and lam_mtp > 0.0
    use_dflash = len(dflash_taps) > 0 and lam_dflash > 0.0

    def loss_fn(
        anchor: mx.array,
        s0: Optional[mx.array],
        ids: mx.array,
        prompt_len: int,
        weights: Sequence[float],
        is_ret: bool,
        kl_window: int,
        ref_idx: Optional[mx.array],
        ref_top_lp: Optional[mx.array],
        ref_taps: Optional[Dict[int, mx.array]],
        ref_stop_lp: Optional[mx.array] = None,
        force_carry: bool = False,
        ce_anchor_only: Optional[mx.array] = None,
        ce_prev_pass: Optional[mx.array] = None,
    ):
        T = len(weights)
        if is_ret:
            L = ids.shape[1]
            w_start = max(0, L - kl_window)
            l_slice = slice(w_start, L)
            if train_control_t1:
                out = model.forward_control_t1(
                    anchor,
                    logit_slice=l_slice,
                    skip_lm_head=True,
                    capture_layers=dflash_taps if use_dflash else None,
                )
            else:
                assert s0 is not None
                out = model.forward_from_stem(
                    anchor,
                    s0,
                    num_passes=T,
                    deep_supervision=False,
                    logit_slice=l_slice,
                    skip_lm_head=True,
                    capture_layers=dflash_taps if use_dflash else None,
                )
            if use_dflash:
                got_normed, got_taps = out
            else:
                got_normed, got_taps = out, None

            kl = chunked_sparse_kl_loss(model, got_normed, ref_idx, ref_top_lp, chunk_size=64)
            total = lam_kl * kl

            tap_loss = mx.array(0.0)
            if use_dflash and got_taps is not None and ref_taps is not None:
                terms = []
                for lid in dflash_taps:
                    gh = got_taps[lid][:, l_slice, :].astype(mx.float32)
                    rh = ref_taps[lid][:, l_slice, :].astype(mx.float32)
                    gn = mx.linalg.norm(gh, axis=-1) + 1e-6
                    rn = mx.linalg.norm(rh, axis=-1) + 1e-6
                    cos_dist = 1.0 - mx.sum(gh * rh, axis=-1) / (gn * rn)
                    rel_norm = mx.abs(gn - rn) / rn
                    terms.append(mx.mean(cos_dist + 0.25 * rel_norm))
                tap_loss = sum(terms) / len(terms)
                total = total + lam_dflash * tap_loss

            return total, ([], kl, mx.array(0.0), tap_loss)

        # Supervised coding / algorithmic step: slice target positions BEFORE lm_head
        # and use chunked checkpointed lm_head CE whenever dense logits aren't needed for KL
        ce_slice = slice(prompt_len - 1, -1)
        need_mtp = bool(use_mtp and (ids.shape[1] - prompt_len) >= 2)
        need_kl_logits = bool(ref_idx is not None and ref_top_lp is not None and lam_kl > 0.0)
        # Always keep skip_lm=True and use chunked_sparse_kl_loss so 248k-vocab
        # logits/grads never blow up VRAM at seq_len=2048..4096.
        skip_lm = True
        if train_control_t1:
            out = model.forward_control_t1(
                anchor,
                logit_slice=ce_slice,
                skip_lm_head=skip_lm,
                return_hidden=need_mtp,
            )
            if need_mtp:
                head_out, hid_full = out
            else:
                head_out, hid_full = out, None
            head_list = [head_out]
            weights = [1.0]
        else:
            assert s0 is not None
            decode_passes = [p for p, w in enumerate(weights) if w > 0]
            single_final_pass = decode_passes == [T - 1]
            out = model.forward_from_stem(
                anchor,
                s0,
                num_passes=T,
                deep_supervision=not single_final_pass,
                decode_passes=None if single_final_pass else decode_passes,
                logit_slice=ce_slice,
                skip_lm_head=skip_lm,
                return_hidden=need_mtp,
                force_carry=force_carry,
            )
            if need_mtp:
                head_out, hid_full = out
            else:
                head_out, hid_full = out, None

            if single_final_pass:
                head_list = [None] * (T - 1) + [head_out]
            else:
                head_list = head_out

        tgt = ids[:, prompt_len:]
        total = mx.array(0.0)
        ce_terms: List[mx.array] = []
        for p, h_or_lg in enumerate(head_list):
            if h_or_lg is None or weights[p] == 0:
                continue
            ce = model.chunked_lm_ce_loss(h_or_lg, tgt, chunk_size=64)
            total = total + weights[p] * ce
            ce_terms.append(ce)

        if (not train_control_t1) and lam_margin > 0.0 and ce_anchor_only is not None and ce_terms:
            margin_pen = mx.maximum(
                0.0, ce_terms[-1] - mx.stop_gradient(ce_anchor_only) + float(state_margin)
            )
            total = total + float(lam_margin) * margin_pen

        if (not train_control_t1) and lam_prog > 0.0 and ce_prev_pass is not None and ce_terms:
            prog_pen = mx.maximum(
                0.0, ce_terms[-1] - mx.stop_gradient(ce_prev_pass) + float(prog_margin)
            )
            total = total + float(lam_prog) * prog_pen

        # Light self-distillation / anchor KL on final pass if teacher top-K provided
        kl = mx.array(0.0)
        if need_kl_logits:
            h_last = head_list[-1]
            # Match ref_idx length (tail window of ce_slice)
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

        # Joint LoopMTP 2-token-ahead objective (checkpointed + chunked lm_head CE)
        mtp_loss = mx.array(0.0)
        if need_mtp and hid_full is not None:
            mtp_h = hid_full[:, prompt_len - 1 : -2, :]
            mtp_in_tok = ids[:, prompt_len:-1]
            mtp_tgt = ids[:, prompt_len + 1 :]
            mtp_normed = model.mtp_forward(mtp_h, mtp_in_tok, return_normed=True)
            mtp_loss = model.chunked_lm_ce_loss(mtp_normed, mtp_tgt, chunk_size=64)
            total = total + lam_mtp * mtp_loss

        return total, (ce_terms, kl, mtp_loss, mx.array(0.0))

    return loss_fn


def lr_at(step: int, steps: int, warmup_frac: float = 0.15, min_ratio: float = 0.1) -> float:
    w = max(1, min(max(12, int(steps * warmup_frac)), max(1, steps // 2)))
    if step < w:
        return (step + 1) / w
    t = (step - w) / max(1, steps - w)
    cosine = 0.5 * (1.0 + math.cos(math.pi * t))
    return min_ratio + (1.0 - min_ratio) * cosine


def sample_depth(rng: random.Random, max_train_passes: int = 4, t2_prob: float = 0.45) -> int:
    if max_train_passes <= 2:
        return 2
    r = rng.random()
    p2 = max(0.20, min(0.90, float(t2_prob)))
    if max_train_passes == 3:
        return 2 if r < p2 else 3
    p3 = p2 + 0.70 * (1.0 - p2)
    return 2 if r < p2 else (3 if r < p3 else 4)


def eval_state_gain_suite(
    model: LoopedQwen38,
    val_batches: Sequence[Tuple[mx.array, int]],
    *,
    train_control_t1: bool = False,
) -> Dict[str, float]:
    """Evaluate held-out token-weighted NLL across Base T=1, 1-Pass LoRA (anchor_only), T=2, and T=3."""
    if not val_batches:
        return {}
    was_training = model.training
    model.eval()
    tot_tok = 0
    sum_base = 0.0
    sum_ao = 0.0
    sum_t2 = 0.0
    sum_t3 = 0.0
    try:
        for ids, plen in val_batches:
            ntok = int(ids.shape[1] - plen)
            if ntok <= 0:
                continue
            ce_slice = slice(plen - 1, -1)
            tgt = ids[:, plen:]
            anchor, s0, _ = model.compute_stem(ids)
            # 1. Stock Base T=1
            model._set_coda_lora_active(False)
            h_base, _ = model._head(s0, coda_caches=None, ckpt=False, logit_slice=ce_slice, skip_lm_head=True)
            ce_b = model.chunked_lm_ce_loss(h_base, tgt, chunk_size=64)
            # 2. 1-Pass Same-LoRA (control_t1 == anchor_only at T=2)
            h_ao = model.forward_control_t1(anchor, logit_slice=ce_slice, skip_lm_head=True)
            ce_ao = model.chunked_lm_ce_loss(h_ao, tgt, chunk_size=64)
            mx.eval(ce_b, ce_ao)
            sum_base += float(ce_b.item()) * ntok
            sum_ao += float(ce_ao.item()) * ntok
            if not train_control_t1:
                h_t2 = model.forward_from_stem(
                    anchor, s0, num_passes=2, deep_supervision=False, logit_slice=ce_slice, skip_lm_head=True
                )
                ce_2 = model.chunked_lm_ce_loss(h_t2, tgt, chunk_size=64)
                h_t3 = model.forward_from_stem(
                    anchor, s0, num_passes=3, deep_supervision=False, logit_slice=ce_slice, skip_lm_head=True
                )
                ce_3 = model.chunked_lm_ce_loss(h_t3, tgt, chunk_size=64)
                mx.eval(ce_2, ce_3)
                sum_t2 += float(ce_2.item()) * ntok
                sum_t3 += float(ce_3.item()) * ntok
                del h_t2, h_t3, ce_2, ce_3
            tot_tok += ntok
            del anchor, s0, h_base, h_ao, ce_b, ce_ao
        mx.clear_cache()
    finally:
        if was_training:
            model.train()
    if tot_tok == 0:
        return {}
    nll_base = sum_base / tot_tok
    nll_ao = sum_ao / tot_tok
    res: Dict[str, float] = {
        "val_tokens": tot_tok,
        "nll_base_t1": round(nll_base, 5),
        "nll_control_t1": round(nll_ao, 5),
    }
    if not train_control_t1:
        nll_t2 = sum_t2 / tot_tok
        nll_t3 = sum_t3 / tot_tok
        tot_gain_t2 = nll_base - nll_t2
        state_gain_t2 = nll_ao - nll_t2
        state_gain_t3 = nll_ao - nll_t3
        prog_gain_t3 = nll_t2 - nll_t3
        res.update({
            "nll_t2": round(nll_t2, 5),
            "nll_t3": round(nll_t3, 5),
            "state_gain_t2": round(state_gain_t2, 5),
            "state_gain_t3": round(state_gain_t3, 5),
            "prog_gain_t3": round(prog_gain_t3, 5),
            "state_share_t2": round(state_gain_t2 / tot_gain_t2, 4) if abs(tot_gain_t2) > 1e-6 else 0.0,
        })
    res.update(model.gate_diagnostics())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--mtp-weights", default=None, help="Optional model-mtp.safetensors path")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=768)
    ap.add_argument("--delta-chunk-size", type=int, default=64, help="Checkpointed token chunk size for GatedDeltaNet scan")
    ap.add_argument("--multi-coda-ds", action="store_true", help="Run full 24-layer coda on intermediate passes too (higher RAM)")
    ap.add_argument("--kl-window", type=int, default=256)
    ap.add_argument("--kl-topk", type=int, default=128)
    ap.add_argument("--max-train-passes", type=int, default=4)
    ap.add_argument("--mode", default="gated_workspace", choices=["gated_workspace", "anchor_reset", "residual_refine"])
    ap.add_argument("--lora-targets", default="routing_and_out", choices=["routing_and_out", "out_only"])
    ap.add_argument("--mixer-rank", type=int, default=128)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--coda-lora-rank", type=int, default=16)
    ap.add_argument("--coda-lora-layers", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gate-lr", type=float, default=None, help="Dedicated LR for 1D inter-pass gates (g_state, g_mix, gamma, dkappa); defaults to --lr")
    ap.add_argument("--lora-lr", type=float, default=3e-5)
    ap.add_argument("--delta-rms-match", action="store_true", help="v4 RMS-matched cross-pass delta scaling + 1/sqrt(r) B-init + tanh(gm/gamma/dkappa)")
    ap.add_argument("--freeze-lora-steps", type=int, default=0, help="Phase A scaffold warmup: keep all Core/Coda LoRAs frozen for the first N steps")
    ap.add_argument("--anchor-dropout", type=float, default=0.0, help="Probability of forcing full s_hat carry (dropping anchor identity path) during Phase B")
    ap.add_argument("--lam-margin", type=float, default=0.0, help="Auxiliary state-margin hinge weight enforcing NLL(Looped) < NLL(1-Pass Same-LoRA)")
    ap.add_argument("--state-margin", type=float, default=0.02, help="Target NLL margin (nats/tok) of Looped over 1-Pass Same-LoRA")
    ap.add_argument("--lam-prog", type=float, default=0.0, help="Progressive pass-ladder hinge weight enforcing NLL(T) < NLL(T-1) for T >= 3")
    ap.add_argument("--prog-margin", type=float, default=0.012, help="Target NLL margin (nats/tok) of pass T over pass T-1 for T >= 3")
    ap.add_argument("--elide-think-prob", type=float, default=0.0, help="Probability of eliding intermediate <think> clauses on T >= 3 batches")
    ap.add_argument("--elide-think-frac", type=float, default=0.20, help="Fraction of intermediate <think> clauses elided when triggered")
    ap.add_argument("--train-control-t1", action="store_true", help="Train a matched Standalone T=1 LoRA control (64 layers, channel shut)")
    ap.add_argument("--val-every", type=int, default=0, help="Run held-out state-gain validation every N steps (0 = disabled)")
    ap.add_argument("--val-n", type=int, default=24, help="Number of held-out validation items for state-gain tracking")
    ap.add_argument("--lam-kl", type=float, default=0.1)
    ap.add_argument("--lam-mtp", type=float, default=0.15)
    ap.add_argument("--lam-dflash", type=float, default=0.02)
    ap.add_argument("--ret-frac", type=float, default=0.25)
    ap.add_argument("--ext-coding-frac", type=float, default=0.35, help="Share of non-retention steps drawn from --code-data when provided (0.0-1.0)")
    ap.add_argument("--drop-truncated", action="store_true", help="Skip items whose full tokenized length exceeds --seq-len instead of truncating mid-answer")
    ap.add_argument("--respect-item-thinking", action="store_true", help="Use <think> iff the item provides reasoning instead of randomly dropping reasoning")
    ap.add_argument("--kl-on-direct", action="store_true", help="Apply T=1 KL anchor on Direct (no-<think>) supervised coding steps to prevent style overwrite")
    ap.add_argument("--kl-on-all", action="store_true", help="Apply T=1 KL anchor on ALL supervised steps (<think> and Direct) to preserve stopping calibration")
    ap.add_argument("--lam-stop", type=float, default=0.0, help="One-sided </think> stopping-token KL guard weight (Fix 1 from V3_OUTCOME_AND_RECOVERY_PLAN)")
    ap.add_argument("--match-effort-to-len", action="store_true", help="Align reasoning_effort (low/medium/xhigh) with actual <think> token count")
    ap.add_argument("--t2-prob", type=float, default=0.45, help="Probability of sampling T=2 during multi-depth training")
    ap.add_argument("--force-passes", type=int, default=0, help="If >0, force every micro-batch to run exactly this many passes (useful for deterministic VRAM smoke tests)")
    ap.add_argument("--post-ckpt-cmd", default=None, help="Optional shell command run after each checkpoint save; {ckpt} is replaced with the checkpoint path")
    ap.add_argument("--thinking-mix", type=float, default=0.60, help="Fraction of steps with native <think> enabled")
    ap.add_argument("--n-coding", type=int, default=1200)
    ap.add_argument("--n-per-latent-task", type=int, default=400)
    ap.add_argument("--code-data", default=None, help="Optional external/distilled coding JSONL or Parquet")
    ap.add_argument("--cot-ret", default="data/gsm8k_train.parquet")
    ap.add_argument("--cot-ret-n", type=int, default=300)
    ap.add_argument("--memory-limit-gb", type=float, default=96.0)
    ap.add_argument("--out", default="runs/v2_coder")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--auto-resume", action="store_true", help="Save/restore exact trainer state across transient Metal resets")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    if args.delta_chunk_size > 0:
        install_chunked_gated_delta_training(args.delta_chunk_size)

    from mlx_lm import load

    base, tok = load(args.model)
    resume_drms = False
    if args.resume:
        rp_json = Path(args.resume).with_suffix(".json")
        if rp_json.exists():
            rmeta = json.loads(rp_json.read_text())
            resume_drms = bool(rmeta.get("loop_config", rmeta).get("delta_rms_match", False))

    cfg = LoopConfig(
        num_passes=1 if args.train_control_t1 else args.max_train_passes,
        mode=args.mode,
        mixer_rank=args.mixer_rank,
        entry_rank=args.mixer_rank,
        lora_rank=args.lora_rank,
        lora_targets=args.lora_targets,
        coda_lora_rank=args.coda_lora_rank,
        coda_lora_layers=args.coda_lora_layers,
        deep_supervision=not args.train_control_t1,
        grad_checkpoint=True,
        max_passes=max(8, args.max_train_passes),
        delta_rms_match=bool(args.delta_rms_match or resume_drms),
        anchor_dropout=float(args.anchor_dropout),
        control_t1=bool(args.train_control_t1),
    )
    model = LoopedQwen38(base, cfg)
    if args.resume:
        model.load_adapters(args.resume, strict=False)
        print(f"resumed / warm-started adapters from {args.resume}", flush=True)

    mtp_file = resolve_mtp_file(args.model, args.mtp_weights)
    if mtp_file is not None and args.lam_mtp > 0.0:
        attach_mtp(model, mtp_weights_path=mtp_file, freeze_pretrained=True)
        print(f"attached frozen native MTP head from {mtp_file} for LoopMTP supervision", flush=True)

    model.train()
    print(f"trainable params: {model.num_trainable_parameters():,}", flush=True)

    # Assemble coding-first training & retention pools
    coding_items = build_coding_split("train", args.n_coding, seed=args.seed)
    ext_coding = (
        load_external_coding_dataset(args.code_data) if args.code_data else []
    )
    latent_all = build_train(args.n_per_latent_task, seed=args.seed, difficulty="mixed")
    latent_tasks = [x for x in latent_all if x["task"] != "ret"]
    ret_bank = [x for x in latent_all if x["task"] == "ret"] + list(CODING_RETENTION_ITEMS)

    cot_items = []
    if args.cot_ret and Path(args.cot_ret).exists():
        cot_items = load_cot_ret(args.cot_ret, args.cot_ret_n)

    print(
        f"pools: {len(coding_items)} verified-coding + {len(ext_coding)} external-coding "
        f"+ {len(latent_tasks)} hard/easy-latent + {len(ret_bank)} code/tool-ret "
        f"+ {len(cot_items)} cot-ret",
        flush=True,
    )

    # Physically grounded optimizer groups for v4 Open-Channel:
    # 1. `g_state_base` ONLY gets `--gate-lr` (noise-free L39->L24 state carry interpolation).
    # 2. `g_mix_base` gets `--lr` (co-paced 1:1 with `entry_a/b` as `entry_b @ entry_a` leaves random init).
    # 3. `mixer.gamma` across N=16 core layers gets `--lr / sqrt(N)` (prevents 16x additive Gaussian mix shock).
    # 4. `*_pass` / `*_rem` offsets, multiplicative `delta_kappa*`, and `.norm*` get `0.4 * --lr`
    #    (eliminates 3x Adam sign-step pile-up and `(1 + tanh(dkappa))^16` residual norm amplification).
    params = model.trainable_state()
    def _is_lora_group(k: str) -> bool:
        return ("lora_" in k) or ("pass_delta" in k) or ("rem_delta" in k)

    gate_state_keys = [k for k in params if not _is_lora_group(k) and k.endswith("g_state_base")]
    gate_gmix_keys = [k for k in params if not _is_lora_group(k) and k.endswith("g_mix_base")]
    gate_gamma_keys = [k for k in params if not _is_lora_group(k) and k.endswith(".gamma")]
    gate_wd_keys = [
        k for k in params if not _is_lora_group(k) and not LoopedQwen38.is_no_weight_decay_key(k)
    ]
    lora_wd_keys = [
        k for k in params if _is_lora_group(k) and not LoopedQwen38.is_no_weight_decay_key(k)
    ]
    lora_nowd_keys = [
        k for k in params if _is_lora_group(k) and LoopedQwen38.is_no_weight_decay_key(k)
    ]
    assigned = (
        set(gate_state_keys)
        | set(gate_gmix_keys)
        | set(gate_gamma_keys)
        | set(gate_wd_keys)
        | set(lora_wd_keys)
        | set(lora_nowd_keys)
    )
    gate_slow_keys = [k for k in params if k not in assigned]

    eff_gate_lr = float(args.gate_lr) if args.gate_lr is not None else float(args.lr)
    n_mixers = max(1, len(gate_gamma_keys))
    gamma_lr = float(args.lr) / math.sqrt(float(n_mixers))
    slow_gate_lr = float(args.lr) * 0.4
    if args.train_control_t1:
        # Standalone T=1 LoRA never touches workspace_entry or cross_pass_mixers
        gate_state_keys = []
        gate_gmix_keys = []
        gate_gamma_keys = []
        gate_slow_keys = []
        gate_wd_keys = []

    opt_groups = [
        ("gate_state_nowd", gate_state_keys, optim.AdamW(learning_rate=eff_gate_lr, weight_decay=0.0), eff_gate_lr),
        ("gate_gmix_nowd", gate_gmix_keys, optim.AdamW(learning_rate=args.lr, weight_decay=0.0), args.lr),
        ("gate_gamma_nowd", gate_gamma_keys, optim.AdamW(learning_rate=gamma_lr, weight_decay=0.0), gamma_lr),
        ("gate_slow_nowd", gate_slow_keys, optim.AdamW(learning_rate=slow_gate_lr, weight_decay=0.0), slow_gate_lr),
        ("gate_wd", gate_wd_keys, optim.AdamW(learning_rate=args.lr, weight_decay=0.01), args.lr),
        ("lora_wd", lora_wd_keys, optim.AdamW(learning_rate=args.lora_lr, weight_decay=0.01), args.lora_lr),
        ("lora_nowd", lora_nowd_keys, optim.AdamW(learning_rate=args.lora_lr, weight_decay=0.0), args.lora_lr),
    ]
    for _, keys, opt, _ in opt_groups:
        if keys:
            opt.init({k: params[k] for k in keys})

    # Hold out deterministic validation slice for live state-gain tracking if requested
    val_batches: List[Tuple[mx.array, int]] = []
    if args.val_every > 0:
        val_rng = random.Random(args.seed + 99991)
        val_source = list(ext_coding[-min(80, len(ext_coding)) :] if len(ext_coding) > 80 else coding_items[:60])
        if len(ext_coding) > 80:
            ext_coding = ext_coding[:-80]
        val_rng.shuffle(val_source)
        for vc in val_source:
            if len(val_batches) >= args.val_n:
                break
            v_think = bool(vc.get("reasoning"))
            enc_v = encode_supervised(
                tok, vc, min(args.seq_len, 2560), enable_thinking=v_think, reasoning_effort="medium", drop_truncated=True
            )
            if enc_v is not None:
                val_batches.append(enc_v)
        print(f"[val] Built {len(val_batches)} held-out validation sequences (disjoint from train)", flush=True)

    dflash_taps = _valid_dflash_taps(model)
    stop_toks = tok.encode("</think>", add_special_tokens=False)
    stop_token_id = int(stop_toks[-1]) if (args.lam_stop > 0.0 and stop_toks) else None
    if stop_token_id is not None:
        print(f"enabled one-sided </think> stopping-token KL guard (id={stop_token_id}, lam_stop={args.lam_stop})", flush=True)
    loss_fn = build_step_loss(
        model,
        args.lam_kl,
        args.lam_mtp,
        args.lam_dflash,
        dflash_taps,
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

    efforts = ("low", "medium", "xhigh")
    log_path = out / "train.jsonl"
    resume_st_path = out / "_resume_state.safetensors"
    resume_meta_path = out / "_resume_meta.pkl"
    start_step = 0

    if args.auto_resume and resume_st_path.exists() and resume_meta_path.exists():
        meta_blob = pickle.loads(resume_meta_path.read_bytes())
        start_step = int(meta_blob["next_step"])
        rng.setstate(meta_blob["rng_state"])
        saved_arrays = dict(mx.load(str(resume_st_path)))
        model_upd = [(k[6:], v) for k, v in saved_arrays.items() if k.startswith("model.")]
        model.load_weights(model_upd, strict=False)
        for gname, keys, opt, _ in opt_groups:
            if not keys:
                continue
            pfx = f"opt.{gname}."
            sub = [(k[len(pfx) :], v) for k, v in saved_arrays.items() if k.startswith(pfx)]
            if sub:
                opt.state = tree_unflatten(sub)
        mx.eval(model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys])
        if log_path.exists():
            kept = [
                ln for ln in log_path.read_text().splitlines()
                if ln.strip() and json.loads(ln).get("step", 0) < start_step
            ]
            log_path.write_text(("\n".join(kept) + "\n") if kept else "")
        print(f"[auto-resume] Restored exact trainer + AdamW state at step {start_step}/{args.steps}", flush=True)

    val_log_path = out / "val.jsonl"
    best_val_score = float("inf")
    if args.val_every > 0 and val_batches and start_step == 0:
        v0 = eval_state_gain_suite(model, val_batches, train_control_t1=args.train_control_t1)
        v0["step"] = 0
        with val_log_path.open("a") as vf:
            vf.write(json.dumps(v0) + "\n")
        print(f"[val step    0] {json.dumps(v0)}", flush=True)

    with log_path.open("a") as logf:
        for step in range(start_step, args.steps):
            t0 = time.time()
            lora_frozen = bool(args.freeze_lora_steps > 0 and step < args.freeze_lora_steps and not args.train_control_t1)
            accum_grads: Dict[str, mx.array] = {
                k: mx.zeros_like(v) for k, v in model.trainable_state().items()
            }
            step_losses: List[float] = []
            step_kls: List[float] = []
            step_mtps: List[float] = []
            step_taps: List[float] = []
            sampled_Ts: List[int] = []

            micro_Target = 1 if args.dry_run else max(1, args.grad_accum)
            n_trunc_skips = 0
            n_fallbacks = 0
            for _ in range(micro_Target):
                # Crucial fix: sample T across ALL depths {2..max} for BOTH task and retention!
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

                if is_ret:
                    if ext_coding and rng.random() < 0.35:
                        item = rng.choice(ext_coding)
                    elif cot_items and rng.random() < 0.35:
                        item = rng.choice(cot_items)
                    else:
                        item = rng.choice(ret_bank + coding_items[:100])
                    ids = encode_retention(
                        tok, item, args.seq_len, enable_thinking=use_think, reasoning_effort=effort
                    )
                    prompt_len = 0
                else:
                    ext_p = max(0.0, min(1.0, float(args.ext_coding_frac))) if ext_coding else 0.0
                    rem_p = 1.0 - ext_p
                    code_cut = ext_p + 0.54 * rem_p  # preserves 35/35/30 split when ext_p=0.35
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
                        if ext_coding and r_pool < ext_p:
                            cand = rng.choice(ext_coding)
                        elif r_pool < code_cut:
                            cand = rng.choice(coding_items)
                        else:
                            cand = rng.choice(latent_tasks)

                        cand_think = bool(cand.get("reasoning")) if args.respect_item_thinking else use_think
                        cand_effort = effort
                        if cand_think and args.match_effort_to_len:
                            r_toks = len(tok.encode(cand.get("reasoning") or "", add_special_tokens=False))
                            cand_effort = "low" if r_toks < 2048 else ("medium" if r_toks < 8192 else "xhigh")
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
                        n_trunc_skips += 1
                    if encoded is None:
                        n_fallbacks += 1
                        chosen_think = False
                        elide_frac_mb = 0.0
                        encoded = encode_supervised(
                            tok, rng.choice(latent_tasks), args.seq_len, enable_thinking=False
                        )
                    assert encoded is not None
                    ids, prompt_len = encoded

                # 1. Run frozen 40-layer stem OUTSIDE autograd on fused Metal kernel!
                anchor, s0, stem_cap = model.compute_stem(
                    ids, capture_layers=dflash_taps if is_ret and dflash_taps else None
                )
                mx.eval(anchor, s0, *stem_cap.values())

                # 2. Reuse s0 for T=1 teacher top-K logprobs OUTSIDE autograd!
                ref_idx = ref_top_lp = ref_taps = ref_stop_lp = None
                step_is_direct_sup = (not is_ret) and (not chosen_think)
                mb_elided = (not is_ret) and chosen_think and (elide_frac_mb > 0.0)
                want_sup_kl = (
                    (not is_ret)
                    and (not mb_elided)
                    and args.lam_kl > 0.0
                    and (args.kl_on_all or (step_is_direct_sup and args.kl_on_direct))
                )
                if is_ret:
                    L = ids.shape[1]
                    l_slice = slice(max(0, L - args.kl_window), L)
                    if dflash_taps:
                        ref_logits, coda_taps = model.head_from_core(
                            s0,
                            ablate_coda_lora=True,
                            ckpt=False,
                            logit_slice=l_slice,
                            capture_layers=dflash_taps,
                        )
                        ref_taps = {
                            k: mx.stop_gradient(v)
                            for k, v in {**stem_cap, **coda_taps}.items()
                        }
                        del coda_taps
                    else:
                        ref_logits = model.head_from_core(
                            s0, ablate_coda_lora=True, ckpt=False, logit_slice=l_slice
                        )
                    ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=args.kl_topk)
                    del ref_logits
                    if ref_taps:
                        mx.eval(ref_idx, ref_top_lp, *ref_taps.values())
                    else:
                        mx.eval(ref_idx, ref_top_lp)
                elif want_sup_kl:
                    L = ids.shape[1]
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
                            ref_stop_lp = mx.stop_gradient(
                                rl_f32[..., stop_token_id] - mx.logsumexp(rl_f32, axis=-1)
                            )
                        del ref_logits
                        if ref_stop_lp is not None:
                            mx.eval(ref_idx, ref_top_lp, ref_stop_lp)
                        else:
                            mx.eval(ref_idx, ref_top_lp)
                del stem_cap
                ce_ao_ref = None
                ce_prev_ref = None
                force_carry_mb = False
                if (not is_ret) and (not args.train_control_t1) and (not lora_frozen):
                    if args.anchor_dropout > 0.0 and rng.random() < args.anchor_dropout:
                        force_carry_mb = True
                    elif args.lam_margin > 0.0 or (T >= 3 and args.lam_prog > 0.0):
                        was_tr = model.training
                        model.eval()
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
                            if T >= 3 and args.lam_prog > 0.0:
                                assert s0 is not None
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
                                model.train()
                mx.clear_cache()

                # 3. Forward + backward ONLY through passes 1..T-1 + coda!
                # Guard against transient macOS GUI Metal watchdog (kIOGPUCommandBufferCallbackErrorImpactingInteractivity)
                for attempt in range(4):
                    try:
                        (loss, aux), grads = loss_and_grad(
                            anchor,
                            s0,
                            ids,
                            prompt_len,
                            weights,
                            is_ret,
                            args.kl_window,
                            ref_idx,
                            ref_top_lp,
                            ref_taps,
                            ref_stop_lp,
                            force_carry_mb,
                            ce_ao_ref,
                            ce_prev_ref,
                        )
                        flat_g = dict(tree_flatten(grads))
                        ce_terms, kl_v, mtp_v, tap_v = aux
                        mx.eval(loss, kl_v, mtp_v, tap_v, *flat_g.values())
                        break
                    except RuntimeError as exc:
                        if "METAL" in str(exc) and attempt < 3:
                            print(
                                f"  [warn] transient Metal watchdog ({exc}); cooling 1s and retrying ({attempt + 1}/3)",
                                flush=True,
                            )
                            mx.clear_cache()
                            time.sleep(1.0)
                            continue
                        raise

                inv_acc = 1.0 / float(micro_Target)
                for k in accum_grads:
                    if k in flat_g:
                        accum_grads[k] = accum_grads[k] + flat_g[k] * inv_acc
                mx.eval(*accum_grads.values())
                mx.synchronize()
                step_losses.append(float(loss.item()))
                step_kls.append(float(kl_v.item()))
                step_mtps.append(float(mtp_v.item()))
                step_taps.append(float(tap_v.item()))
                del anchor, s0, grads, flat_g, ref_idx, ref_top_lp, ref_taps, ce_ao_ref, ce_prev_ref
                mx.clear_cache()

            # Zero inactive parameter groups BEFORE global gradient norm clip so frozen
            # LoRA or frozen scaffold gradients never distort clip_scale on active params!
            inactive_keys: List[str] = []
            if lora_frozen:
                inactive_keys.extend(lora_wd_keys)
                inactive_keys.extend(lora_nowd_keys)
            elif args.train_control_t1:
                for k in accum_grads:
                    if not _is_lora_group(k):
                        inactive_keys.append(k)
            for k in inactive_keys:
                if k in accum_grads:
                    accum_grads[k] = mx.zeros_like(accum_grads[k])

            # Per-group gradient norm clipping (1.0 per active group) so large 2D projection
            # gradients (`entry_a/b`, `mix_a/b`, `lora_a/b`) never throttle `g_state_base`!
            sq_sum = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for g in accum_grads.values())
            gnorm = mx.sqrt(sq_sum)
            group_norms: Dict[str, mx.array] = {}
            for gname, keys, _, _ in opt_groups:
                if keys:
                    gsq = sum(mx.sum(accum_grads[k].astype(mx.float32) * accum_grads[k].astype(mx.float32)) for k in keys if k in accum_grads)
                    group_norms[gname] = mx.sqrt(gsq)
            mx.eval(gnorm, *group_norms.values())
            gnorm_val = float(gnorm.item())
            loss_mean = sum(step_losses) / len(step_losses)
            if not math.isfinite(gnorm_val) or not math.isfinite(loss_mean):
                raise RuntimeError(
                    f"Non-finite training state at step {step}: loss={loss_mean}, grad_norm={gnorm_val}"
                )
            clipped: Dict[str, mx.array] = {}
            for gname, keys, _, _ in opt_groups:
                if not keys:
                    continue
                g_clip = mx.minimum(1.0, 1.0 / (group_norms[gname] + 1e-6))
                for k in keys:
                    if k in accum_grads:
                        clipped[k] = accum_grads[k] * g_clip

            scale = lr_at(step, args.steps)
            lora_scale = (
                lr_at(
                    step - args.freeze_lora_steps,
                    max(1, args.steps - args.freeze_lora_steps),
                )
                if (args.freeze_lora_steps > 0 and step >= args.freeze_lora_steps)
                else scale
            )
            cur_params = model.trainable_state()
            upd: Dict[str, mx.array] = {}
            for gname, keys, opt, base_lr in opt_groups:
                if not keys:
                    continue
                if lora_frozen and gname.startswith("lora_"):
                    continue
                eff_s = lora_scale if gname.startswith("lora_") else scale
                opt.learning_rate = base_lr * eff_s
                upd.update(
                    opt.apply_gradients(
                        {k: clipped[k] for k in keys},
                        {k: cur_params[k] for k in keys},
                    )
                )
            model.load_weights(list(upd.items()), strict=False)
            mx.eval(
                model.trainable_parameters(),
                *[opt.state for _, keys, opt, _ in opt_groups if keys],
            )
            mx.clear_cache()

            gdiag = model.gate_diagnostics() if ((step + 1) % 10 == 0 or step == 0 or step + 1 == args.steps) else {}
            rec = {
                "step": step,
                "Ts": sampled_Ts,
                "lora_frozen": lora_frozen,
                "loss": loss_mean,
                "kl": sum(step_kls) / len(step_kls),
                "mtp_ce": sum(step_mtps) / len(step_mtps),
                "dflash_align": sum(step_taps) / len(step_taps),
                "grad_norm": gnorm_val,
                "lr_scale": scale,
                "sec": time.time() - t0,
                "peak_gb": mx.get_peak_memory() / 1e9,
                **gdiag,
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            gs_str = f" |gs|={gdiag['mean_abs_tanh_gs']:.4f}" if "mean_abs_tanh_gs" in gdiag else ""
            print(
                f"step {step:4d} Ts={sampled_Ts} loss={rec['loss']:.4f} "
                f"kl={rec['kl']:.4f} mtp={rec['mtp_ce']:.4f} gnorm={rec['grad_norm']:.3f}{gs_str} "
                f"{rec['sec']:.1f}s peak={rec['peak_gb']:.2f}GB",
                flush=True,
            )
            if args.val_every > 0 and val_batches and ((step + 1) % args.val_every == 0 or step + 1 == args.steps):
                vrec = eval_state_gain_suite(model, val_batches, train_control_t1=args.train_control_t1)
                vrec["step"] = step + 1
                with val_log_path.open("a") as vf:
                    vf.write(json.dumps(vrec) + "\n")
                print(f"[val step {step + 1:4d}] {json.dumps(vrec)}", flush=True)
                if args.train_control_t1:
                    score = vrec.get("nll_control_t1", 99.0)
                elif args.lam_prog > 0.0:
                    score = vrec.get("nll_t3", 99.0)
                    if step + 1 >= max(20, args.freeze_lora_steps):
                        if vrec.get("state_gain_t2", 0.0) <= 0.005 or vrec.get("prog_gain_t3", 0.0) <= 0.001:
                            score += 0.25  # Guard both open-channel state gain and T=3 > T=2 progressive gain!
                else:
                    score = vrec.get("nll_t2", 99.0)
                    if vrec.get("state_gain_t2", 0.0) <= 0.002 and step + 1 >= max(20, args.freeze_lora_steps):
                        score += 0.25  # Never pick a shortcut checkpoint with closed channel as best!
                if score < best_val_score:
                    best_val_score = score
                    bp = out / "ckpt_best.safetensors"
                    model.save_adapters(
                        str(bp),
                        extra={"step": step + 1, "T_max": 1 if args.train_control_t1 else args.max_train_passes, "val": vrec},
                    )
                    print(f"  [val] New best checkpoint -> {bp} (score={score:.5f})", flush=True)
            if (step + 1) % args.ckpt_every == 0 or step + 1 == args.steps:
                p = out / f"ckpt_{step + 1}.safetensors"
                model.save_adapters(
                    str(p),
                    extra={"step": step + 1, "T_max": args.max_train_passes},
                )
                print(f"  saved {p}", flush=True)
                if args.post_ckpt_cmd:
                    import subprocess
                    try:
                        cmd = args.post_ckpt_cmd.replace("{ckpt}", str(p))
                        rc = subprocess.call(cmd, shell=True)
                        print(f"  post-ckpt-cmd exited {rc}", flush=True)
                    except Exception as exc:
                        print(f"  [warn] post-ckpt-cmd error (continuing training): {exc}", flush=True)
            if args.auto_resume and not args.dry_run and ((step + 1) % 10 == 0):
                bundle: Dict[str, mx.array] = {
                    f"model.{k}": v for k, v in model.trainable_state().items()
                }
                for gname, keys, opt, _ in opt_groups:
                    if not keys:
                        continue
                    for ok, ov in tree_flatten(opt.state):
                        if isinstance(ov, mx.array):
                            bundle[f"opt.{gname}.{ok}"] = ov
                tmp_st = out / "_resume_state.tmp.safetensors"
                tmp_meta = out / "_resume_meta.tmp.pkl"
                mx.save_safetensors(str(tmp_st), bundle)
                tmp_meta.write_bytes(
                    pickle.dumps({"next_step": step + 1, "rng_state": rng.getstate()})
                )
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
