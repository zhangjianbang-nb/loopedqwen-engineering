"""Paired BFS evaluation on OpenAI GraphWalks, using its published set scorer.

Download graphwalks_128k_and_shorter.parquet from openai/graphwalks revision
be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7 into data/ before running.

  python scripts/eval_graphwalk.py --tag gate4/graphwalks_bfs_short --n 8
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from contextlib import closing
from hashlib import file_digest
from pathlib import Path
from statistics import mean
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REVISION = "be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7"
DATASET_SHA256 = "54036036c91d8e04bb2a5fcd9e36f8e2a852cacece5dfc2b1ee40e3a6182b516"
MEMORY_LIMIT_BYTES = 85_000_000_000
SHOW_WORK = (
    "You should reason through the operation step by step, and then return "
    "the set of nodes that the operation results in. Return your final answer "
    "as a list of nodes in the very last line of your response."
)
ANSWER_ONLY = "Return only the final answer line. Do not write out your reasoning."


def parse_answer(response: str) -> set[str] | None:
    line = response.rsplit("\n", 1)[-1]
    if "Final Answer:" not in line:
        return None
    match = re.search(r"\[.*\]", line)
    if not match:
        return None
    return {part.strip() for part in match[0][1:-1].split(",") if part.strip()}


def score_answer(predicted: set[str] | None, gold: set[str]) -> tuple[float, float, float]:
    if predicted is None:
        return 0.0, 0.0, 0.0
    if not predicted and not gold:
        return 1.0, 1.0, 1.0
    overlap = len(predicted & gold)
    precision = overlap / len(predicted) if predicted else 0.0
    recall = overlap / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if overlap else 0.0
    return precision, recall, f1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--checkpoint", default="runs/gate4_cotret/ckpt_300.safetensors")
    ap.add_argument("--parquet", default="data/graphwalks_128k_and_shorter.parquet")
    ap.add_argument("--passes", default="1,2,3,4")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-prompt-chars", type=int, default=0)
    ap.add_argument("--max-prompt-chars", type=int, default=5000)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--answer-only", action="store_true",
                    help="Replace the published instruction to show reasoning with an answer-only instruction.")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    passes = [int(value) for value in args.passes.split(",")]
    if len(set(passes)) != len(passes) or any(not 1 <= depth <= 8 for depth in passes):
        ap.error("--passes must contain distinct depths from 1 through 8")
    with open(args.parquet, "rb") as dataset:
        digest = file_digest(dataset, "sha256").hexdigest()

    import pyarrow.parquet as pq

    table = pq.read_table(args.parquet, columns=["prompt", "answer_nodes", "problem_type", "prompt_chars"])
    candidates = [
        (i, row) for i, row in enumerate(table.to_pylist())
        if row["problem_type"] == "bfs"
        and args.min_prompt_chars <= row["prompt_chars"] <= args.max_prompt_chars
    ]
    if not 0 < args.n <= len(candidates) or args.max_tokens <= 0:
        ap.error(f"expected 1–{len(candidates)} items and a positive token cap")
    items = random.Random(args.seed).sample(candidates, args.n)

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from looped_qwen38 import LoopConfig, LoopedQwen38

    def check_memory(*_progress: int) -> None:
        if mx.get_peak_memory() >= MEMORY_LIMIT_BYTES:
            raise MemoryError("GraphWalks run reached the 85 GB MLX peak-memory guard")

    mx.set_memory_limit(MEMORY_LIMIT_BYTES)
    mx.set_cache_limit(2_000_000_000)
    base, tok = load(args.model)
    base.eval()
    def user_prompt(prompt: str) -> str:
        if not args.answer_only:
            return prompt
        before, found, after = prompt.rpartition(SHOW_WORK)
        if not found:
            raise ValueError("GraphWalks prompt is missing the published reasoning instruction")
        return before + ANSWER_ONLY + after

    prompts = [
        (i, set(row["answer_nodes"]), tok.apply_chat_template(
            [{"role": "user", "content": user_prompt(row["prompt"])}],
            add_generation_prompt=True, enable_thinking=False,
        ))
        for i, row in items
    ]

    out = Path("runs") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    with (out / "graphwalks_bfs.jsonl").open("x", buffering=1) as results:
        results.write(json.dumps({
            "config": vars(args), "dataset": "openai/graphwalks",
            "revision": REVISION if digest == DATASET_SHA256 else None,
            "sha256": digest, "thinking": False, "rows": [i for i, _, _ in prompts],
        }) + "\n")

        def run_arm(label: str, model, make_cache) -> None:
            mx.reset_peak_memory()
            rows = []
            for i, gold, ids in prompts:
                start = perf_counter()
                parts = []
                with closing(stream_generate(
                    model, tok, ids, max_tokens=args.max_tokens,
                    prompt_cache=make_cache(), prefill_step_size=512,
                    prompt_progress_callback=check_memory,
                )) as responses:
                    for response in responses:
                        check_memory()
                        parts.append(response.text)
                generated = "".join(parts)
                predicted = parse_answer(generated)
                precision, recall, f1 = score_answer(predicted, gold)
                row = {
                    "arm": label, "row": i, "gold": sorted(gold), "text": generated,
                    "predicted": sorted(predicted) if predicted is not None else None,
                    "precision": precision, "recall": recall, "f1": f1,
                    "exact": predicted == gold, "prompt_tokens": len(ids),
                    "output_tokens": response.generation_tokens - (response.finish_reason == "stop"),
                    "finish": response.finish_reason, "seconds": perf_counter() - start,
                }
                results.write(json.dumps(row) + "\n")
                rows.append(row)
                print(f"{label} row={i} f1={f1:.3f} {row['output_tokens']} tokens "
                      f"{row['seconds']:.1f}s {row['finish']}", flush=True)
            summary = {
                "summary": label, "n": len(rows), "f1": mean(row["f1"] for row in rows),
                "exact": sum(row["exact"] for row in rows),
                "unparsed": sum(row["predicted"] is None for row in rows),
                "cap_hits": sum(row["finish"] == "length" for row in rows),
                "sec_per_item": mean(row["seconds"] for row in rows),
                "peak_gb": mx.get_peak_memory() / 1e9,
            }
            results.write(json.dumps(summary) + "\n")
            print(json.dumps(summary), flush=True)

        # Wrapping installs LoRA projections on the shared base layers.
        run_arm("base", base, base.make_cache)
        from dataclasses import replace
        meta_p = Path(args.checkpoint).with_suffix(".json")
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text())
            cfg = LoopConfig.from_metadata(meta, num_passes=max(passes))
        else:
            cfg = LoopConfig(num_passes=max(passes))
        loop = LoopedQwen38(base, cfg)
        loop.load_adapters(args.checkpoint)
        loop.eval()
        for depth in passes:
            loop.cfg.num_passes = depth
            run_arm(f"T={depth}", loop, loop.make_loop_cache)


if __name__ == "__main__":
    main()
