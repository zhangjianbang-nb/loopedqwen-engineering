"""External MMLU-redux multiple-choice evaluation (thinking off, greedy).

  python scripts/eval_mmlu.py --passes 1,2,3 --n 228 --tag base
  python scripts/eval_mmlu.py --passes 1,2,3,4 --n 228 --checkpoint ... --tag looped
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
import pyarrow.ipc as ipc

LETTER_RE = re.compile(r"\b([ABCD])\b")
PROMPT = (
    "Answer the multiple-choice question. Reply with only the letter "
    "(A, B, C, or D).\n\nQuestion: {q}\n{opts}\nAnswer:"
)


def load_items(n: int):
    snap = glob.glob(
        os.path.expanduser(
            "~/.cache/huggingface/hub/datasets--fxmarty--mmlu-redux-2.0-ok/snapshots/*/"
        )
    )[0]
    subjects = sorted(
        d for d in os.listdir(snap) if os.path.isdir(os.path.join(snap, d))
    )
    items = []
    per = max(1, n // len(subjects))
    for s in subjects:
        f = os.path.join(snap, s, "data-00000-of-00001.arrow")
        rows = ipc.open_stream(f).read_all().to_pylist()
        for r in rows[:per]:
            items.append({**r, "subject": s})
    return items[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--n", type=int, default=228)
    ap.add_argument("--passes", default="1")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--max-tokens", type=int, default=4)
    args = ap.parse_args()

    from mlx_lm import load

    items = load_items(args.n)
    print(f"{len(items)} items from {len({x['subject'] for x in items})} subjects")
    base, tok = load(args.model)
    base.eval()
    eos_ids = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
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
        model.eval()

    out = Path("runs") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for T in [int(x) for x in args.passes.split(",")]:
        kw = {"num_passes": T} if hasattr(model, "make_loop_cache") else {}
        n_ok = 0
        t_arm = time.time()
        for i, it in enumerate(items):
            opts = "\n".join(
                f"{'ABCD'[j]}. {c}" for j, c in enumerate(it["choices"])
            )
            msgs = [
                {
                    "role": "user",
                    "content": PROMPT.format(q=it["question"].strip(), opts=opts),
                }
            ]
            ids = tok.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False
            )
            cache = (
                model.make_loop_cache(T)
                if hasattr(model, "make_loop_cache")
                else model.make_cache()
            )
            logits = model(mx.array([ids]), cache=cache, **kw)
            cur = logits[:, -1:]
            out_ids = []
            for _ in range(args.max_tokens):
                nxt = mx.argmax(cur, axis=-1)
                mx.eval(nxt)
                tid = nxt.item()
                if tid in eos_ids:
                    break
                out_ids.append(tid)
                logits = model(nxt, cache=cache, **kw)
                cur = logits[:, -1:]
            text = tok.decode(out_ids)
            m = LETTER_RE.search(text.upper())
            pred = m.group(1) if m else None
            gold = "ABCD"[it["answer"]]
            ok = pred == gold
            n_ok += int(ok)
            rows.append(
                {
                    "T": T,
                    "i": i,
                    "subject": it["subject"],
                    "ok": ok,
                    "pred": pred,
                    "gold": gold,
                    "text": text,
                }
            )
            if (i + 1) % 50 == 0:
                print(
                    f"  T={T} {i+1}/{len(items)} acc={n_ok/(i+1):.3f} "
                    f"{time.time()-t_arm:.0f}s",
                    flush=True,
                )
        acc = n_ok / len(items)
        print(
            f"T={T} mmlu-redux acc={acc:.4f} ({n_ok}/{len(items)}) "
            f"{(time.time()-t_arm)/len(items):.2f}s/item"
        )
        rows.append({"summary": True, "T": T, "acc": acc})

    with open(out / "mmlu.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {out/'mmlu.jsonl'}")


if __name__ == "__main__":
    main()
