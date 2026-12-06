"""Gate 3 retention probe: KL(T-pass || base) on held-out instruct prompts.

Retention items carry no reference answer (open-ended instruct prompts), so the
regression proxy is distributional: mean KL of the looped next-token
distribution against the frozen base, plus top-1/top-5 agreement over the last
64 positions of each prompt. T=1 is exactly the base by construction, so a
non-zero KL at T>=2 measures the loop's collateral drift.

Usage:
  python scripts/retention_probe.py --checkpoint runs/gate3/ckpt_400.safetensors \
      --passes 2 3 --n 100 --tag gate3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from mlx_lm import load

from data.latent_tasks import build
from looped_qwen38 import LoopedQwen38, LoopConfig


def logsm(x):
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--passes", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--tag", default="diag")
    args = ap.parse_args()

    base, tok = load(args.model)
    cfg = LoopConfig(num_passes=max(4, max(args.passes)))
    if args.checkpoint:
        from dataclasses import replace
        meta_p = Path(args.checkpoint).with_suffix(".json")
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text())
            cfg = LoopConfig.from_metadata(
                meta,
                num_passes=max(4, max(args.passes)),
            )
    model = LoopedQwen38(base, cfg)
    if args.checkpoint:
        model.load_adapters(args.checkpoint)
    model.eval()

    seen, uniq = set(), []
    for x in build("val", 200, seed=7, tasks=("ret",)):
        if x["prompt"] not in seen:
            seen.add(x["prompt"])
            uniq.append(x)
    items = uniq[: args.n]
    print(f"{len(items)} retention prompts")

    out: dict = {"checkpoint": args.checkpoint, "n": len(items), "passes": {}}
    for T in args.passes:
        kls, top1, top5 = [], [], []
        for it in items:
            ids = tok.apply_chat_template(
                [{"role": "user", "content": it["prompt"]}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = ids[-args.window :]
            x = mx.array([ids])
            ref = model.forward(x, num_passes=1)
            got = model.forward(x, num_passes=T)
            if isinstance(ref, list):
                ref = ref[-1]
            if isinstance(got, list):
                got = got[-1]
            lp_ref = logsm(ref.astype(mx.float32))
            lp_got = logsm(got.astype(mx.float32))
            kl = mx.sum(mx.exp(lp_ref) * (lp_ref - lp_got), axis=-1)
            a1 = (mx.argmax(ref, axis=-1) == mx.argmax(got, axis=-1)).astype(
                mx.float32
            )
            r5 = mx.argpartition(ref, -5, axis=-1)[..., -5:]
            g5 = mx.argpartition(got, -5, axis=-1)[..., -5:]
            # top-5 set overlap per position
            ov = mx.sum(
                (r5[..., None] == g5[..., None, :]).any(axis=-1).astype(mx.float32),
                axis=-1,
            ) / 5.0
            mx.eval(kl, a1, ov)
            kls.append(float(kl.mean()))
            top1.append(float(a1.mean()))
            top5.append(float(ov.mean()))
        out["passes"][str(T)] = {
            "kl_mean": sum(kls) / len(kls),
            "kl_p95": sorted(kls)[int(0.95 * (len(kls) - 1))],
            "top1_agree": sum(top1) / len(top1),
            "top5_overlap": sum(top5) / len(top5),
        }
        print(T, out["passes"][str(T)])

    p = Path("runs") / args.tag / "retention_probe.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
