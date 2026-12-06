"""Fast post-loop calibration trainer for Qwen3.8 MTP heads and DFlash2 bridges.

Because ``LoopedQwen38`` runs frozen in ``eval()`` mode and only the lightweight
BF16 MTP head (~1 layer) or ``ResidualTapBridge`` modules receive gradients,
calibration takes minutes on unified memory (~32 GB total footprint on 8-bit 27B).

Supported modes:
  1. ``--mode mtp`` (default):
     * Adapts an existing ``model-mtp.safetensors`` via rank-r LoRA (and merges
       deltas back into a standard 15-tensor BF16 ``model-mtp.safetensors`` file
       on save!), OR
     * Trains a fresh MTP head (``--from-scratch``, warm-started from the target
       backbone's final full-attention block) using ``KL(p_target(t+2) || p_mtp)``
       + Cross-Entropy on coding and ``<think>`` traces.
  2. ``--mode dflash_bridge``:
     * Trains zero-init ``ResidualTapBridge`` adapters on layers ``[33, 47, 61]``
       so external ``z-lab/Qwen3.8-27B-DFlash2`` drafters retain peak block
       acceptance without retraining the diffusion drafter itself.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from data.coding_tasks import CODING_RETENTION_ITEMS, build_coding_split, load_external_coding_dataset
from looped_qwen38 import DFLASH2_DEFAULT_LAYERS, LoRALinear, LoopedQwen38, LoopConfig
from speculative import Qwen38MTPHead, attach_mtp, resolve_mtp_file
from train_loop import encode_retention, extract_topk_teacher, lr_at, sparse_kl_div


def _warmstart_mtp_from_last_fa_layer(mtp: Qwen38MTPHead, model: LoopedQwen38) -> None:
    """Warm-start a fresh MTP decoder layer from the backbone's last full-attn layer."""
    src_layer = None
    for layer in reversed(model.layers):
        if not layer.is_linear:
            src_layer = layer
            break
    if src_layer is None or not mtp.layers:
        return
    dst_layer = mtp.layers[0]

    def _deq(mod) -> mx.array:
        while isinstance(mod, LoRALinear):
            mod = mod.base
        if hasattr(mod, "scales") and hasattr(mod, "biases"):
            return mx.dequantize(
                mod.weight,
                mod.scales,
                mod.biases,
                group_size=mod.group_size,
                bits=mod.bits,
            ).astype(mx.bfloat16)
        return mod.weight.astype(mx.bfloat16)

    updates = [
        ("input_layernorm.weight", src_layer.input_layernorm.weight.astype(mx.bfloat16)),
        ("post_attention_layernorm.weight", src_layer.post_attention_layernorm.weight.astype(mx.bfloat16)),
        ("self_attn.q_norm.weight", src_layer.self_attn.q_norm.weight.astype(mx.bfloat16)),
        ("self_attn.k_norm.weight", src_layer.self_attn.k_norm.weight.astype(mx.bfloat16)),
        ("self_attn.q_proj.weight", _deq(src_layer.self_attn.q_proj)),
        ("self_attn.k_proj.weight", _deq(src_layer.self_attn.k_proj)),
        ("self_attn.v_proj.weight", _deq(src_layer.self_attn.v_proj)),
        ("self_attn.o_proj.weight", _deq(src_layer.self_attn.o_proj)),
    ]
    if hasattr(src_layer.mlp, "gate_proj") and hasattr(dst_layer.mlp, "gate_proj"):
        updates.extend(
            [
                ("mlp.gate_proj.weight", _deq(src_layer.mlp.gate_proj)),
                ("mlp.up_proj.weight", _deq(src_layer.mlp.up_proj)),
                ("mlp.down_proj.weight", _deq(src_layer.mlp.down_proj)),
            ]
        )
    dst_layer.load_weights(updates, strict=False)
    # Initialize fc = [0.5 * I, 0.5 * I] so embedding + hidden blend cleanly from step 0
    h = mtp.args.hidden_size
    eye_half = mx.eye(h, dtype=mx.bfloat16) * 0.5
    mtp.fc.weight = mx.concatenate([eye_half, eye_half], axis=1)
    mx.eval(mtp.parameters())


def export_merged_mtp_safetensors(mtp: Qwen38MTPHead, dst_path: str | Path) -> int:
    """Export ``Qwen38MTPHead`` (folding any ``LoRALinear`` wrappers into BF16
    weights) as a standard ``mtp.*`` safetensors file compatible with ``serve_loop.py``,
    ``vllm-mlx``, and ``oMLX``.
    """
    state: Dict[str, mx.array] = {}

    def _merged_weight(mod) -> mx.array:
        if isinstance(mod, LoRALinear):
            base_w = _merged_weight(mod.base).astype(mx.float32)
            if mod.rank > 0:
                delta = (mod.lora_b @ mod.lora_a) * mod.scale
                base_w = base_w + delta
            return base_w.astype(mx.bfloat16)
        if hasattr(mod, "scales") and hasattr(mod, "biases"):
            return mx.dequantize(
                mod.weight, mod.scales, mod.biases, group_size=mod.group_size, bits=mod.bits
            ).astype(mx.bfloat16)
        return mod.weight.astype(mx.bfloat16)

    state["mtp.pre_fc_norm_hidden.weight"] = mtp.pre_fc_norm_hidden.weight.astype(mx.bfloat16)
    state["mtp.pre_fc_norm_embedding.weight"] = mtp.pre_fc_norm_embedding.weight.astype(mx.bfloat16)
    state["mtp.fc.weight"] = _merged_weight(mtp.fc)
    state["mtp.norm.weight"] = mtp.norm.weight.astype(mx.bfloat16)

    for i, layer in enumerate(mtp.layers):
        pfx = f"mtp.layers.{i}"
        state[f"{pfx}.input_layernorm.weight"] = layer.input_layernorm.weight.astype(mx.bfloat16)
        state[f"{pfx}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight.astype(mx.bfloat16)
        state[f"{pfx}.self_attn.q_norm.weight"] = layer.self_attn.q_norm.weight.astype(mx.bfloat16)
        state[f"{pfx}.self_attn.k_norm.weight"] = layer.self_attn.k_norm.weight.astype(mx.bfloat16)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(layer.self_attn, name, None)
            if proj is not None:
                state[f"{pfx}.self_attn.{name}.weight"] = _merged_weight(proj)
        for name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(layer.mlp, name, None)
            if proj is not None:
                state[f"{pfx}.mlp.{name}.weight"] = _merged_weight(proj)

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    mx.eval(*state.values())
    mx.save_safetensors(str(dst), state)
    return len(state)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--checkpoint", required=True, help="Trained LoopedQwen38 adapter .safetensors")
    ap.add_argument("--mode", choices=["mtp", "dflash_bridge"], default="mtp")
    ap.add_argument("--depth", type=int, default=2, help="Target loop depth T to calibrate against")
    ap.add_argument("--mtp-weights", default=None, help="Existing model-mtp.safetensors to adapt")
    ap.add_argument("--from-scratch", action="store_true", help="Train a fresh 1-layer MTP head")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--kl-topk", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--code-data", default=None)
    ap.add_argument("--memory-limit-gb", type=float, default=0.0)
    ap.add_argument("--out", default="runs/v2_coder/drafter")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(8 * 1024**3)
    if args.memory_limit_gb > 0 and hasattr(mx, "set_memory_limit"):
        try:
            mx.set_memory_limit(int(args.memory_limit_gb * (1024**3)))
        except Exception:
            pass

    from mlx_lm import load

    base, tok = load(args.model)
    meta_path = Path(args.checkpoint).with_suffix(".json")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        cfg = LoopConfig.from_metadata(
            meta,
            num_passes=args.depth,
            enable_dflash_bridges=(args.mode == "dflash_bridge"),
        )
    else:
        cfg = LoopConfig(
            num_passes=args.depth,
            enable_dflash_bridges=(args.mode == "dflash_bridge"),
        )

    model = LoopedQwen38(base, cfg)
    model.load_adapters(args.checkpoint, strict=False)
    model.freeze()
    model.eval()

    coding_pool = (
        build_coding_split("train", 600, seed=args.seed)
        + list(CODING_RETENTION_ITEMS)
        + (load_external_coding_dataset(args.code_data) if args.code_data else [])
    )

    if args.mode == "mtp":
        mtp_src = None if args.from_scratch else resolve_mtp_file(args.model, args.mtp_weights)
        if mtp_src is not None:
            mtp = attach_mtp(
                model,
                mtp_weights_path=mtp_src,
                lora_rank=args.lora_rank,
                freeze_pretrained=True,
            )
            # Also unfreeze pre_fc norms + final mtp norm for fast distribution calibration
            mtp.pre_fc_norm_hidden.unfreeze()
            mtp.pre_fc_norm_embedding.unfreeze()
            mtp.norm.unfreeze()
            print(f"adapting stock MTP from {mtp_src} with rank-{args.lora_rank} LoRA", flush=True)
        else:
            mtp = attach_mtp(model, mtp_weights_path=None, lora_rank=0, freeze_pretrained=False)
            _warmstart_mtp_from_last_fa_layer(mtp, model)
            mtp.unfreeze()
            print("training warm-started 1-layer MTP head from scratch", flush=True)

        mtp.train()
        flat_init = dict(tree_flatten(mtp.trainable_parameters()))
        nowd_keys = [k for k in flat_init if "norm" in k]
        wd_keys = [k for k in flat_init if "norm" not in k]
        opt_nowd = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)
        opt_wd = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)
        if nowd_keys:
            opt_nowd.init({k: flat_init[k] for k in nowd_keys})
        if wd_keys:
            opt_wd.init({k: flat_init[k] for k in wd_keys})

        def mtp_loss_fn(mtp_mod: Qwen38MTPHead, h_in: mx.array, tok_in: mx.array, tgt_tok: mx.array, ref_idx: mx.array, ref_lp: mx.array):
            model.mtp = mtp_mod
            logits = model.mtp_forward(h_in, tok_in)
            ce = nn.losses.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), tgt_tok.reshape(-1)
            ).mean()
            kl = sparse_kl_div(logits, ref_idx, ref_lp)
            top1_acc = mx.mean(
                (mx.argmax(logits, axis=-1) == mx.take_along_axis(ref_idx, mx.argmax(ref_lp, axis=-1)[..., None], axis=-1)[..., 0]).astype(mx.float32)
            )
            return 0.5 * ce + 0.5 * kl, (ce, kl, top1_acc)

        loss_and_grad = nn.value_and_grad(mtp, mtp_loss_fn)

        for step in range(args.steps):
            t0 = time.time()
            accum = {k: mx.zeros_like(v) for k, v in tree_flatten(mtp.trainable_parameters())}
            losses, agrees = [], []
            for _ in range(max(1, args.grad_accum)):
                item = rng.choice(coding_pool)
                ids = encode_retention(
                    tok, item, args.seq_len, enable_thinking=(rng.random() < 0.6)
                )
                if ids.shape[1] < 4:
                    continue
                # Frozen looped target forward (eval mode, zero backbone backward!)
                t_logits, t_hid = model.forward(
                    ids, num_passes=args.depth, deep_supervision=False, return_hidden=True
                )
                # Position t hidden + token[t+1] predicts token[t+2] (whose target dist is t_logits[:, 1:-1])
                h_in = mx.stop_gradient(t_hid[:, :-2, :])
                tok_in = ids[:, 1:-1]
                tgt_tok = ids[:, 2:]
                ref_idx, ref_lp = extract_topk_teacher(t_logits[:, 1:-1, :], k=args.kl_topk)
                del t_logits, t_hid
                mx.eval(h_in, ref_idx, ref_lp)
                mx.clear_cache()

                (loss, (_, _, agree)), grads = loss_and_grad(
                    mtp, h_in, tok_in, tgt_tok, ref_idx, ref_lp
                )
                inv = 1.0 / float(max(1, args.grad_accum))
                for k, g in tree_flatten(grads):
                    if k in accum:
                        accum[k] = accum[k] + g * inv
                del grads, h_in, ref_idx, ref_lp
                mx.eval(loss, agree, *accum.values())
                mx.clear_cache()
                losses.append(float(loss.item()))
                agrees.append(float(agree.item()))

            scale = lr_at(step, args.steps)
            cur_p = dict(tree_flatten(mtp.trainable_parameters()))
            upd: Dict[str, mx.array] = {}
            if nowd_keys:
                opt_nowd.learning_rate = args.lr * scale
                upd.update(
                    opt_nowd.apply_gradients(
                        {k: accum[k] for k in nowd_keys},
                        {k: cur_p[k] for k in nowd_keys},
                    )
                )
            if wd_keys:
                opt_wd.learning_rate = args.lr * scale
                upd.update(
                    opt_wd.apply_gradients(
                        {k: accum[k] for k in wd_keys},
                        {k: cur_p[k] for k in wd_keys},
                    )
                )
            mtp.load_weights(list(upd.items()), strict=False)
            mx.eval(
                mtp.trainable_parameters(),
                *([opt_nowd.state] if nowd_keys else []),
                *([opt_wd.state] if wd_keys else []),
            )
            mx.clear_cache()

            print(
                f"mtp step {step:4d} loss={sum(losses)/max(1,len(losses)):.4f} "
                f"draft_top1_agree={sum(agrees)/max(1,len(agrees)):.3f} {time.time()-t0:.1f}s",
                flush=True,
            )
            if (step + 1) % 200 == 0:
                export_merged_mtp_safetensors(mtp, out_dir / "model-mtp.safetensors")

        dst_mtp = out_dir / "model-mtp.safetensors"
        n_saved = export_merged_mtp_safetensors(mtp, dst_mtp)
        print(f"exported merged BF16 MTP head ({n_saved} tensors) -> {dst_mtp}", flush=True)

    else:
        # Unfreeze only dflash_bridges on [33, 47, 61]
        target_set = set(DFLASH2_DEFAULT_LAYERS)
        active_taps = []
        for k, bridge in model.dflash_bridges.items():
            lid = int(k.removeprefix("layer_"))
            if lid in target_set or len(model.layers) < 64:
                bridge.unfreeze()
                bridge.train()
                active_taps.append(lid)
        taps = tuple(sorted(active_taps))
        opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)
        opt.init(model.trainable_parameters())

        def bridge_loss_fn(m: LoopedQwen38, ids_in: mx.array, ref_taps: Dict[int, mx.array]):
            _, got_taps = m.forward(
                ids_in, num_passes=args.depth, deep_supervision=False, capture_layers=taps
            )
            terms = []
            for lid in taps:
                g = got_taps[lid].astype(mx.float32)
                r = ref_taps[lid].astype(mx.float32)
                terms.append(mx.mean((g - r) * (g - r)) / (mx.mean(r * r) + 1e-6))
            return sum(terms) / max(1, len(terms))

        loss_and_grad = nn.value_and_grad(model, bridge_loss_fn)
        for step in range(args.steps):
            item = rng.choice(coding_pool)
            ids = encode_retention(tok, item, args.seq_len, enable_thinking=True)
            _, ref_taps = model.forward(
                ids, num_passes=1, deep_supervision=False, capture_layers=taps
            )
            ref_taps = {k: mx.stop_gradient(v) for k, v in ref_taps.items()}
            mx.eval(*ref_taps.values())
            loss, grads = loss_and_grad(model, ids, ref_taps)
            opt.update(model, grads)
            mx.eval(loss, model.trainable_parameters(), opt.state)
            if step % 10 == 0 or step + 1 == args.steps:
                print(f"dflash_bridge step {step:4d} rel_mse={loss.item():.5f}", flush=True)

        dst_ckpt = out_dir / "ckpt_with_dflash_bridges.safetensors"
        model.save_adapters(str(dst_ckpt), extra={"T_max": model.cfg.max_passes})
        print(f"saved bridged adapter checkpoint -> {dst_ckpt}", flush=True)


if __name__ == "__main__":
    main()
