"""Evaluate a single LoopedQwen38 checkpoint on the exact 18 GPQA Diamond regressed
items + 6 passing anchor items (runs/v31_recovery/gpqa_regression_indices.json)
via mlx-serve, printing a crisp live recovery summary for M2 Max's checkpoint watcher.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer
from scripts.eval_public_mlx_serve import (
    _detect_model_id,
    build_gpqa_prompt,
    generate_with_think_cap,
    grade_gpqa,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:11234")
    ap.add_argument("--tokenizer", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--indices", default="runs/v31_recovery/gpqa_regression_indices.json")
    ap.add_argument("--label", required=True)
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    idx_cfg = json.loads(Path(args.indices).read_text())
    reg_set = set(idx_cfg["regressed"])
    anc_set = set(idx_cfg["anchors"])
    target_indices = list(idx_cfg["all"])

    items = [
        json.loads(l)
        for raw_l in (ROOT / "data/public_benchmarks/gpqa_diamond.jsonl").read_text().split("\n")
        for l in (raw_l.rstrip("\r"),)
        if l.strip()
    ]
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    model_id = _detect_model_id(args.server)

    def _run(i: int) -> dict:
        prompt_str = tok.apply_chat_template(
            [{"role": "user", "content": build_gpqa_prompt(items[i])}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            reasoning_effort="xhigh",
        )
        text, finish, n_toks, el = generate_with_think_cap(
            args.server,
            model_id,
            prompt_str,
            args.max_tokens,
            None,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=42 + i,
        )
        return {
            "label": args.label,
            "T": args.T,
            "i": i,
            "group": "regressed" if i in reg_set else "anchor",
            "passed": grade_gpqa(items[i], text),
            "finish": finish,
            "tokens": n_toks,
            "seconds": el,
        }

    t0 = time.perf_counter()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for r in ex.map(_run, target_indices):
            rows.append(r)
    dt = time.perf_counter() - t0

    reg_rows = [r for r in rows if r["group"] == "regressed"]
    anc_rows = [r for r in rows if r["group"] == "anchor"]
    reg_ok = sum(r["passed"] for r in reg_rows)
    anc_ok = sum(r["passed"] for r in anc_rows)
    mean_tok = sum(r["tokens"] for r in rows) / max(1, len(rows))
    caps = sum(r["finish"] == "length" for r in rows)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summary = {
        "label": args.label,
        "T": args.T,
        "regressed_recovered": f"{reg_ok}/{len(reg_rows)}",
        "anchors_kept": f"{anc_ok}/{len(anc_rows)}",
        "total": f"{reg_ok+anc_ok}/{len(rows)}",
        "mean_tokens": round(mean_tok, 1),
        "cap_hits": caps,
        "wall_seconds": round(dt, 1),
    }
    print(f"[M2 REGRESSION EVAL] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
