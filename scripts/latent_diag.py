"""Gate 3 latent diagnostics: cross-pass drift and gate activation.

Runs a fixed held-out prompt through the looped model with ``return_core=True``
and reports, per pass p:

  * ||h_p|| and ||h_p - h_{p-1}|| / ||h_{p-1}||   (relative drift)
  * cosine similarity between mean-pooled h_p and h_{p-1}
  * ||gamma||, ||kappa - 1||, ||B A||_F per core step (gate activation)

Usage:
  python scripts/latent_diag.py --checkpoint runs/gate3/ckpt_400.safetensors \
      --passes 3 --tag gate3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load

from data.latent_tasks import build
from looped_qwen38 import LoopedQwen38, LoopConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--tag", default="diag")
    args = ap.parse_args()

    base, tok = load(args.model)
    cfg = LoopConfig(num_passes=max(4, args.passes))
    if args.checkpoint:
        from dataclasses import replace
        meta_p = Path(args.checkpoint).with_suffix(".json")
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text())
            cfg = LoopConfig.from_metadata(
                meta,
                num_passes=max(4, args.passes),
            )
    model = LoopedQwen38(base, cfg)
    if args.checkpoint:
        model.load_adapters(args.checkpoint)
    model.eval()

    items = [x for x in build("val", 60) if x["task"] == "A"][: args.n]
    # One prompt at a time: left/right padding would leak into the DeltaNet
    # recurrent state, which has no attention mask here.
    pooled = [[] for _ in range(args.passes)]
    lengths = []
    for it in items:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        lengths.append(len(ids))
        logits, core = model.forward(
            mx.array([ids]),
            num_passes=args.passes,
            deep_supervision=False,
            return_core=True,
        )
        mx.eval(logits, *core)
        for p, h in enumerate(core):
            pooled[p].append(mx.mean(h.astype(mx.float32), axis=1)[0])
    pooled = [mx.stack(ph) for ph in pooled]  # [n, d] per pass
    mx.eval(*pooled)

    norms = [float(mx.linalg.norm(h, axis=-1).mean()) for h in pooled]
    drift, cos = {}, {}
    for p in range(1, args.passes):
        d = pooled[p] - pooled[p - 1]
        rel = mx.linalg.norm(d, axis=-1) / mx.linalg.norm(pooled[p - 1], axis=-1)
        drift[p] = float(rel.mean())
        c = mx.sum(pooled[p] * pooled[p - 1], axis=-1) / (
            mx.linalg.norm(pooled[p], axis=-1) * mx.linalg.norm(pooled[p - 1], axis=-1)
        )
        cos[p] = float(c.mean())

    params = dict(tree_flatten(model.trainable_parameters()))
    gates = []
    for i in range(len(model.core_steps)):
        pre = f"core_steps.{i}.mixer."
        g = params[pre + "gamma"]
        k = (
            params[pre + "delta_kappa"]
            if (pre + "delta_kappa") in params
            else (params[pre + "kappa"] - 1.0)
        )
        a = params[pre + "mix_a"]
        b = params[pre + "mix_b"]
        ba = b @ a
        gates.append(
            {
                "step": i,
                "gamma_norm": float(mx.linalg.norm(g)),
                "gamma_absmax": float(mx.abs(g).max()),
                "kappa_m1_norm": float(mx.linalg.norm(k)),
                "BA_fro": float(mx.linalg.norm(ba)),
            }
        )

    entry_diag = None
    if "workspace_entry.g_state_base" in params:
        gs = params["workspace_entry.g_state_base"]
        gm = params["workspace_entry.g_mix_base"]
        entry_diag = {
            "g_state_base_norm": float(mx.linalg.norm(gs)),
            "g_state_base_absmax": float(mx.abs(gs).max()),
            "g_mix_base_norm": float(mx.linalg.norm(gm)),
        }

    out = {
        "checkpoint": args.checkpoint,
        "passes": args.passes,
        "n_prompts": len(items),
        "prompt_len_mean": sum(lengths) / len(lengths),
        "h_norm": {p: norms[p] for p in range(args.passes)},
        "rel_drift": drift,
        "cosine": cos,
        "workspace_entry": entry_diag,
        "gates": gates,
    }
    out_path = Path("runs") / args.tag / "latent_diag.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
