"""Gate 1 / Gate 2 invariants for the looped Qwen3.8-27B wrapper.

Gate 1  : step-0 exact identity parity, stock vs T=1/2/3  (max |dlogit| < 1e-4)
Gate 2A : autoregressive cache parity at T=3 with active cross-pass paths
          (max |dlogit| < 1e-2, no systematic drift)
Gate 2B : gradient flow + prefix-cached prelude equivalence + peak memory

Run:  python tests/test_loop_invariants.py --model <mlx-checkpoint> [--stage all]
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from looped_qwen38 import LoopedQwen38, LoopConfig  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "runs" / "gate12"


def jsonable(x):
    if isinstance(x, mx.array):
        return x.item()
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def perturb(model: LoopedQwen38, scale: float = 1e-3, seed: int = 1):
    """Make the cross-pass paths genuinely active (zero-init factors stay 0)."""
    mx.random.seed(seed)
    updates = {}
    for k, v in model.trainable_state().items():
        if any(
            part in k
            for part in (
                "gamma",
                "mix_b",
                "entry_b",
                "lora_b",
                "delta_kappa",
                "dkappa_",
                "g_state",
                "g_mix",
                "pass_delta",
                "rem_delta",
                "residual_gates",
                "proj_b",
            )
        ):
            updates[k] = mx.random.normal(v.shape).astype(mx.float32) * scale
        elif k.endswith("kappa"):
            updates[k] = 1.0 + mx.random.normal(v.shape).astype(mx.float32) * scale
    model.load_weights(list(updates.items()), strict=False)
    mx.eval(model.trainable_parameters())
    return updates


def gate1(model_path, tok):
    print("\n=== Gate 1: identity parity ===")
    from mlx_lm import load

    base, _ = load(model_path)
    base.eval()
    ids = mx.array(tok.encode("The quick brown fox jumps over the lazy dog. " * 6))[None]
    print("tokens:", ids.shape[1])
    ref = base(ids)
    mx.eval(ref)

    results = {}
    for T in (1, 2, 3, 4):
        cfg = LoopConfig(num_passes=T)
        t0 = time.time()
        model = LoopedQwen38(base, cfg)
        model.eval()
        out = model(ids, deep_supervision=False)
        mx.eval(out)
        diff = (out - ref).abs().max().item()
        results[f"T={T}"] = {
            "max_abs_logit_diff": diff,
            "trainable_params": model.num_trainable_parameters(),
            "forward_s": round(time.time() - t0, 2),
        }
        print(f"T={T}  max|dlogit|={diff:.3e}  params={model.num_trainable_parameters():,}")
        model.unwrap_lora()
        del model
        gc.collect()
        mx.clear_cache()
    del base
    gc.collect()
    mx.clear_cache()
    return results


def _run_cache_parity(model, prompt, n_new=32, label="looped"):
    """Greedy decode with the model's cache; compare each step to a full forward."""
    cache = model.make_loop_cache() if hasattr(model, "make_loop_cache") else model.make_cache()
    logits = model(prompt, cache=cache)
    ref = model(prompt)
    mx.eval(logits, ref)
    diffs = [0.0]
    match = [int(mx.argmax(logits[:, -1], -1).item() == mx.argmax(ref[:, -1], -1).item())]
    toks = [prompt]
    cur = logits[:, -1:]
    for _ in range(n_new):
        nxt = mx.argmax(cur, axis=-1)
        toks.append(nxt)
        prefix = mx.concatenate(toks, axis=1)
        logits = model(nxt, cache=cache)
        ref = model(prefix)
        mx.eval(logits, ref)
        diffs.append((logits[:, -1] - ref[:, -1]).abs().max().item())
        match.append(
            int(mx.argmax(logits[:, -1], -1).item() == mx.argmax(ref[:, -1], -1).item())
        )
        cur = logits[:, -1:]
    print(
        f"{label}: max={max(diffs):.3e} mean={sum(diffs)/len(diffs):.3e} "
        f"last={diffs[-1]:.3e} argmax_match={sum(match)}/{len(match)}"
    )
    return {
        "max_abs_logit_diff": max(diffs),
        "mean_abs_logit_diff": sum(diffs) / len(diffs),
        "first_step": diffs[0],
        "last_step": diffs[-1],
        "argmax_agreement": sum(match) / len(match),
        "per_step": diffs,
    }


def gate2a(model_path, tok):
    print("\n=== Gate 2A: autoregressive cache parity (T=3, active paths) ===")
    from mlx_lm import load

    base, _ = load(model_path)
    base.eval()
    mx.random.seed(7)
    prompt = mx.random.randint(1000, 20000, (1, 24))

    stock = _run_cache_parity(base, prompt, label="stock  ")

    cfg = LoopConfig(num_passes=3)
    model = LoopedQwen38(base, cfg)
    model.eval()
    perturb(model, scale=1e-3)
    looped = _run_cache_parity(model, prompt, label="looped ")

    model.unwrap_lora()
    del model, base
    gc.collect()
    mx.clear_cache()
    return {"stock": stock, "looped": looped}


def _loss_fn(model, tokens, targets, weights, cache_prelude):
    logits = model.forward(
        tokens,
        deep_supervision=True,
        cache_prelude=cache_prelude,
        decode_passes=[p for p, w in enumerate(weights) if w > 0],
        cut_frozen=True,
    )
    total = mx.array(0.0)
    for p, lg in enumerate(logits):
        if lg is None or weights[p] == 0:
            continue
        total = total + weights[p] * nn.losses.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), targets.reshape(-1)
        ).mean()
    return total


def gate2b(model_path, seq_len=1024, steps=5):
    print("\n=== Gate 2B: gradient flow / prefix-cache equivalence / memory ===")
    from mlx_lm import load

    base, _ = load(model_path)
    cfg = LoopConfig(num_passes=3, deep_supervision=True, grad_checkpoint=True)
    model = LoopedQwen38(base, cfg)
    model.train()
    n_train = model.num_trainable_parameters()
    print(f"trainable params: {n_train:,}")

    mx.random.seed(11)
    tokens = mx.random.randint(1000, 20000, (1, seq_len))
    targets = mx.random.randint(1000, 20000, (1, seq_len))
    weights = [0.0, 0.35, 0.65]

    # --- prefix-cached prelude: exact gradient equivalence at 128 tokens ---
    short = tokens[:, :128]
    short_t = targets[:, :128]
    loss_and_grad = nn.value_and_grad(model, _loss_fn)
    t0 = time.time()
    l_full, g_full = loss_and_grad(model, short, short_t, weights, False)
    mx.eval(l_full, g_full)
    t_full = time.time() - t0
    t0 = time.time()
    l_cache, g_cache = loss_and_grad(model, short, short_t, weights, True)
    mx.eval(l_cache, g_cache)
    t_cache = time.time() - t0
    train_keys = set(model.trainable_state())
    gf = dict(tree_flatten(g_full))
    gc_ = dict(tree_flatten(g_cache))
    gmax = max((gf[k] - gc_[k]).abs().max().item() for k in train_keys)
    ldiff = abs(l_full.item() - l_cache.item())
    print(
        f"prelude-cache equivalence: loss_diff={ldiff:.3e} grad_max_diff={gmax:.3e} "
        f"({t_full:.1f}s vs {t_cache:.1f}s)"
    )

    # --- gradient flow with active paths ---
    perturb(model, scale=1e-3, seed=3)
    mx.reset_peak_memory()
    l1, grads = loss_and_grad(model, short, short_t, weights, True)
    mx.eval(l1, grads)
    flat = {k: v for k, v in tree_flatten(grads) if k in train_keys}
    zero, nonfinite = [], []
    for k, v in flat.items():
        if v.size == 0:
            continue
        if not bool(mx.isfinite(v).all()):
            nonfinite.append(k)
        if float(mx.abs(v).max()) == 0.0:
            zero.append(k)
    print(f"trainable tensors: {len(flat)}  zero-grad: {len(zero)}  nonfinite: {len(nonfinite)}")
    if zero:
        print("  zero:", zero[:8])
    if nonfinite:
        print("  nonfinite:", nonfinite[:8])

    # --- 5 optimizer steps at seq_len ---
    opt = optim.AdamW(learning_rate=1e-4)
    opt.init(model.trainable_parameters())
    step_times = []
    losses = []
    mx.set_cache_limit(4 * 1024**3)
    mx.set_memory_limit(85 * 1024**3)
    mx.clear_cache()
    mx.reset_peak_memory()
    for i in range(steps):
        t0 = time.time()
        loss, grads = loss_and_grad(model, tokens, targets, weights, True)
        flat_g = dict(tree_flatten(grads))
        norm = mx.sqrt(sum((v * v).sum() for v in flat_g.values()))
        scale = mx.minimum(1.0, 1.0 / (norm + 1e-6))
        grads = tree_unflatten([(k, v * scale) for k, v in flat_g.items()])
        opt.update(model, grads)
        mx.eval(loss, model.trainable_parameters(), opt.state)
        mx.clear_cache()
        step_times.append(time.time() - t0)
        losses.append(loss.item())
        print(f"step {i}: loss={loss.item():.4f} grad_norm={norm.item():.3f} {step_times[-1]:.1f}s")

    peak = mx.get_peak_memory() / 1e9
    print(f"peak memory: {peak:.2f} GB  (limit 85)")
    model.unwrap_lora()
    del model, base
    gc.collect()
    mx.clear_cache()
    return {
        "trainable_params": n_train,
        "prelude_cache_loss_diff": ldiff,
        "prelude_cache_grad_max_diff": gmax,
        "zero_grad_tensors": len(zero),
        "nonfinite_grad_tensors": len(nonfinite),
        "losses": losses,
        "step_times_s": step_times,
        "peak_memory_gb": peak,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "gate1", "gate2a", "gate2b"])
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)

    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.stage in ("all", "gate1"):
        results["gate1"] = gate1(args.model, tok)
    if args.stage in ("all", "gate2a"):
        results["gate2a"] = gate2a(args.model, tok)
    if args.stage in ("all", "gate2b"):
        results["gate2b"] = gate2b(args.model, args.seq_len, args.steps)
    with open(OUT / "gate12.json", "w") as f:
        json.dump(jsonable(results), f, indent=2)
    print(f"\nwrote {OUT/'gate12.json'}")


if __name__ == "__main__":
    main()
