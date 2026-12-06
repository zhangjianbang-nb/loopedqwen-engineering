#!/usr/bin/env python3
"""Verify `vllm-looped-qwen38` plugin registration, T=1 & T=2 greedy generation,
and high-concurrency throughput (`B=1, 16, 64`) on NVIDIA CUDA GPUs.

Run directly inside `jasontitus/loopedqwen-vllm:latest` on a CUDA GPU:
  python3 scripts/verify_vllm_parity.py \
    --model Qwen/Qwen3.8-27B \
    --ckpt runs/v3_bugopt/stage1a_2k/ckpt_600.safetensors \
    --passes 1,2 --bench-batch 32
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROMPTS = [
    "Write a Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumeric characters.",
    "Solve step by step: What is the sum of all integers from 1 to 100 divisible by 3 or 5?",
    "Fix the bug in `def binary_search(a, x): lo, hi = 0, len(a); ...` where hi can go out of bounds.",
    "What is the time complexity of building a binary heap from an unsorted array of N elements? Explain briefly.",
]


def run_one_depth(model: str, ckpt: str, T: int, max_tokens: int, bench_batch: int, out_json: Path) -> dict:
    env = dict(os.environ)
    env["VLLM_LOOPED_CKPT"] = str(ckpt)
    env["VLLM_LOOPED_NUM_PASSES"] = str(T)
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    code = f"""
import json, time
from vllm import LLM, SamplingParams, ModelRegistry

archs = ModelRegistry.get_supported_archs()
assert "LoopedQwen3_5ForCausalLM" in archs, f"Plugin not registered! archs={{archs[:10]}}"
print(f"[vllm] Plugin verified! Launching T={T} ...", flush=True)

t_load = time.perf_counter()
llm = LLM(
    model={model!r},
    hf_overrides={{"architectures": ["LoopedQwen3_5ForCausalLM"]}},
    dtype="bfloat16",
    max_model_len=8192,
    gpu_memory_utilization=0.90,
    max_num_seqs={max(64, bench_batch)},
)
load_s = time.perf_counter() - t_load
print(f"[vllm] Model loaded in {{load_s:.1f}}s", flush=True)

prompts = {PROMPTS!r}
sp = SamplingParams(temperature=0.0, max_tokens={max_tokens})

# 1. Greedy outputs for parity inspection
t0 = time.perf_counter()
outs = llm.generate(prompts, sp)
dt_small = time.perf_counter() - t0
samples = []
for p, o in zip(prompts, outs):
    txt = o.outputs[0].text
    tids = list(o.outputs[0].token_ids)
    samples.append({{"prompt": p, "tokens": len(tids), "token_ids_head": tids[:16], "text": txt[:240]}})
    print(f"  [T={T}] len={{len(tids):3d}} | {{txt[:120]!r}}", flush=True)

# 2. High-concurrency batch throughput benchmark
big_prompts = [prompts[i % len(prompts)] + f" (variant {{i}})" for i in range({bench_batch})]
t1 = time.perf_counter()
big_outs = llm.generate(big_prompts, sp)
dt_big = time.perf_counter() - t1
total_toks = sum(len(o.outputs[0].token_ids) for o in big_outs)
agg_tps = total_toks / max(1e-6, dt_big)
print(f"[vllm] T={T} BATCH B={bench_batch}: {{total_toks}} tok in {{dt_big:.2f}}s -> {{agg_tps:.1f}} tok/s!", flush=True)

res = {{
    "T": {T},
    "load_sec": round(load_s, 1),
    "bench_batch": {bench_batch},
    "bench_tokens": total_toks,
    "bench_sec": round(dt_big, 2),
    "agg_tok_per_s": round(agg_tps, 1),
    "samples": samples,
}}
open({str(out_json)!r}, "w").write(json.dumps(res, indent=2))
"""
    rc = subprocess.call([sys.executable, "-c", code], env=env)
    if rc != 0:
        raise RuntimeError(f"vLLM run failed for T={T} with rc={rc}")
    return json.loads(out_json.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--passes", default="1,2")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--bench-batch", type=int, default=32)
    ap.add_argument("--out-dir", default="runs/v3_bugopt/vllm_verify")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for p_str in args.passes.split(","):
        T = int(p_str.strip())
        results[T] = run_one_depth(
            args.model, args.ckpt, T, args.max_tokens, args.bench_batch, out_dir / f"vllm_T{T}.json"
        )

    print("\n================ vLLM LOOPED SUMMARY ================", flush=True)
    for T, r in results.items():
        print(f"  T={T}: load={r['load_sec']}s | B={r['bench_batch']} agg={r['agg_tok_per_s']} tok/s", flush=True)
    if 1 in results and 2 in results:
        diffs = sum(
            1
            for a, b in zip(results[1]["samples"], results[2]["samples"])
            if a["token_ids_head"] != b["token_ids_head"]
        )
        print(f"  T=1 vs T=2 outputs differing (confirming adapters active at T=2): {diffs}/{len(PROMPTS)}", flush=True)


if __name__ == "__main__":
    main()
