"""Greedy exact-match evaluation on the synthetic latent tasks.

Usage:
  python scripts/eval_synth.py --model models/Qwen3.8-27B-8bit --split val \
      --n 200 --passes 1 --tag base
  python scripts/eval_synth.py ... --checkpoint runs/gate3/ckpt_300.safetensors --passes 1,2,3,4
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

from data.latent_tasks import build


NUM_RE = re.compile(r"-?\d+")


def extract(text: str) -> str | None:
    m = NUM_RE.findall(text)
    return m[-1] if m else None


def chat_ids(tok, prompt: str) -> mx.array:
    msgs = [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=False
    )
    return mx.array([ids])


def greedy(model, tokens: mx.array, cache, max_tokens: int = 12, num_passes=None) -> list[int]:
    # The wrapper falls back to cfg.num_passes when num_passes is omitted, which
    # would desync the cache slot count when sweeping several T values.
    kw = {} if num_passes is None else {"num_passes": num_passes}
    logits = model(tokens, cache=cache, **kw)
    out = []
    cur = logits[:, -1:]
    eos_ids = getattr(model, "eos_ids", {-1})
    for _ in range(max_tokens):
        nxt = mx.argmax(cur, axis=-1)
        mx.eval(nxt)
        tid = nxt.item()
        if tid in eos_ids:
            break
        out.append(tid)
        logits = model(nxt, cache=cache, **kw)
        cur = logits[:, -1:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--passes", default="1")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--limit-per-task", type=int, default=None)
    ap.add_argument("--nll", action="store_true")
    ap.add_argument("--nll-limit", type=int, default=10**9)
    ap.add_argument("--ablate-adapters", action="store_true")
    ap.add_argument("--difficulty", choices=["easy", "hard", "mixed"], default="easy")
    args = ap.parse_args()

    base, tok = load(args.model)
    base.eval()
    eos_ids = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
    base.eos_ids = eos_ids

    model = base
    if args.checkpoint:
        from dataclasses import replace
        from looped_qwen38 import LoopedQwen38, LoopConfig

        max_p = max(int(x) for x in args.passes.split(","))
        meta_p = Path(args.checkpoint).with_suffix(".json")
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text())
            cfg = LoopConfig.from_metadata(meta, num_passes=max_p)
        else:
            cfg = LoopConfig(num_passes=max_p)
        model = LoopedQwen38(base, cfg)
        model.load_adapters(args.checkpoint)
        model.ablate_adapters = args.ablate_adapters
        model.eval()
    model.eos_ids = eos_ids

    items = build(args.split, args.n, difficulty=args.difficulty)
    if args.limit_per_task:
        by = {}
        for it in items:
            by.setdefault(it["task"], []).append(it)
        items = [x for t in by.values() for x in t[: args.limit_per_task]]

    out_path = Path("runs") / args.tag
    out_path.mkdir(parents=True, exist_ok=True)
    rows = []
    (out_path / "predictions.jsonl").write_text("")
    t0 = time.time()
    for T in [int(x) for x in args.passes.split(",")]:
        n_ok = {t: 0 for t in ("A", "B", "C")}
        n_tot = {t: 0 for t in ("A", "B", "C")}
        for i, it in enumerate(items):
            if it["task"] not in n_ok:
                continue
            tokens = chat_ids(tok, it["prompt"])
            cache = (
                model.make_loop_cache(T)
                if hasattr(model, "make_loop_cache")
                else model.make_cache()
            )
            ids = greedy(
                model,
                tokens,
                cache,
                args.max_tokens,
                num_passes=T if hasattr(model, "make_loop_cache") else None,
            )
            text = tok.decode(ids)
            pred = extract(text)
            ok = pred == it["answer"]
            n_tot[it["task"]] += 1
            n_ok[it["task"]] += int(ok)
            nll = None
            if args.nll and n_tot[it["task"]] <= args.nll_limit:
                ans = tok.encode(" " + it["answer"], add_special_tokens=False)
                full = mx.array([tokens.tolist()[0] + ans])
                plen = tokens.shape[1]
                if hasattr(model, "forward") and hasattr(model, "make_loop_cache"):
                    outs = model.forward(
                        full,
                        num_passes=T,
                        deep_supervision=True,
                        decode_passes=[0] if T == 1 else list(range(1, T)),
                    )
                else:
                    outs = model(full)
                if not isinstance(outs, list):
                    outs = [outs]
                nll = {}
                for p, lg in enumerate(outs):
                    if lg is None:
                        continue
                    sl = lg[:, plen - 1 : -1, :]
                    tgt = full[:, plen:]
                    nll[p] = float(
                        nn.losses.cross_entropy(
                            sl.reshape(-1, sl.shape[-1]), tgt.reshape(-1)
                        ).mean()
                    )
            rows.append(
                {
                    "T": T,
                    "task": it["task"],
                    "idx": i,
                    "ok": ok,
                    "pred": pred,
                    "gold": it["answer"],
                    "text": text,
                    "nll": nll,
                }
            )
            with open(out_path / "predictions.jsonl", "a") as fh:
                fh.write(json.dumps(rows[-1]) + "\n")
            if (i + 1) % 25 == 0:
                acc = sum(n_ok.values()) / max(1, sum(n_tot.values()))
                print(f"  T={T} {i+1}/{len(items)} acc={acc:.3f}", flush=True)
        acc = sum(n_ok.values()) / max(1, sum(n_tot.values()))
        per = {t: (n_ok[t] / n_tot[t] if n_tot[t] else None) for t in n_ok}
        print(f"T={T} exact={acc:.4f} per-task={per}")
        rows.append({"summary": True, "T": T, "exact": acc, "per_task": per})

    with open(out_path / "predictions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {out_path/'predictions.jsonl'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
