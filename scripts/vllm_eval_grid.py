#!/usr/bin/env python3
"""High-throughput vLLM CUDA benchmark grid comparing Stock Qwen3.8-27B (T=1)
against Looped Qwen3.8-27B (T=2, and T=3 on AIME) across all 6 target families:

  1. HumanEval+ Direct  (n=164, thinking=False, greedy, 1024 cap)
  2. HumanEval+ Think   (n=164, thinking=True,  greedy, 2048 cap)
  3. MBPP+ Direct       (n=150, thinking=False, greedy, 1024 cap)
  4. MBPP+ Think        (n=150, thinking=True,  greedy, 2048 cap)
  5. HumanEvalFix       (n=164, thinking=True,  greedy, 2048 cap — real bug-fixing)
  6. LiveCodeBench v6   (n=60 stratified Easy/Med/Hard, 24k official sampled)
  7. AIME 2024 (4k greedy, T=1,2,3) & AIME 2025 (n=30, 24k official sampled, T=1,2,3)
  8. GPQA Diamond       (n=60, 24k official sampled)
  9. MMLU-Pro           (n=140 stratified 10/category x 14 cats, 4k <think> greedy)

Loads the 54 GB model ONCE per loop depth T inside an isolated subprocess so
CUDA memory is 100% freed between T=1, T=2, and T=3, and syncs results after
every depth so partial results are never lost.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vllm_looped_qwen38"))

import pyarrow.parquet as pq
from scripts.eval_public_coding import (
    build_aime_prompt,
    build_he_prompt,
    build_lcb_prompt,
    extract_code,
    grade_aime,
    grade_humaneval_plus,
    grade_livecodebench,
)
from scripts.eval_public_mlx_serve import (
    build_gpqa_prompt,
    build_mbpp_prompt,
    grade_gpqa,
    grade_mbpp_plus,
)

MMLU_BOXED_RE = re.compile(r"\\boxed\{\s*\(?([A-Ja-j])\)?\s*\}")
MMLU_ANS_RE = re.compile(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-Ja-j])\)?\b", re.I)
MMLU_LAST_RE = re.compile(r"\b([A-J])\b")


def download_parquet_cached(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "loopedqwen-vllm-eval/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dst.write_bytes(resp.read())
    return dst


def build_humanevalfix_prompt(item: dict) -> str:
    buggy_full = (item.get("declaration") or "") + (item.get("buggy_solution") or "")
    doc = (item.get("docstring") or "").strip()
    spec = f"Specification:\n{doc}\n\n" if doc else ""
    return (
        "The following Python function contains a bug. Identify the root cause and fix it "
        "while preserving the exact function signature. Return only a single ```python code block "
        "containing the complete corrected function (including imports).\n\n"
        f"{spec}```python\n{buggy_full.rstrip()}\n```"
    )


def grade_humanevalfix(item: dict, code: Optional[str], timeout_s: float = 8.0) -> bool:
    if not code:
        return False
    ep = item["entry_point"]
    setup = (item.get("import") or "") + "\n" + (item.get("test_setup") or "")
    if f"def {ep}" in code:
        full_src = (
            "from typing import *\nimport math, re, collections, heapq, bisect, itertools, functools\n"
            + setup + "\n" + code + "\n\n" + item["test"] + "\n"
        )
    else:
        full_src = setup + "\n" + item["declaration"] + code + "\n\n" + item["test"] + "\n"
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", full_src], capture_output=True, text=True, timeout=timeout_s)
        return proc.returncode == 0
    except Exception:
        return False


def build_mmlu_pro_prompt(item: dict) -> str:
    opts = item["options"]
    letters = "ABCDEFGHIJ"
    opt_lines = "\n".join(f"{letters[j]}. {opts[j]}" for j in range(min(len(opts), 10)))
    return (
        "Answer the following multiple-choice question. Reason carefully, then put only the "
        "single best option letter (A through J) inside \\boxed{...}.\n\n"
        f"Question: {item['question'].strip()}\n\n{opt_lines}"
    )


def grade_mmlu_pro(item: dict, raw_text: Optional[str]) -> bool:
    if not raw_text:
        return False
    text = raw_text.rpartition("</think>")[2] if "</think>" in raw_text else raw_text
    gold = str(item["answer"]).strip().upper()
    m = MMLU_BOXED_RE.findall(text)
    if m:
        return m[-1].upper() == gold
    m = MMLU_ANS_RE.findall(text)
    if m:
        return m[-1].upper() == gold
    m = MMLU_LAST_RE.findall(text[-160:])
    return (m[-1].upper() == gold) if m else False


def load_all_suites(cache_dir: Path) -> Dict[str, dict]:
    """Load deterministic, zero-bias benchmark slices."""
    he_items = pq.read_table(str(ROOT / "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet")).to_pylist()
    mbpp_items = [json.loads(l) for l in (ROOT / "data/public_benchmarks/mbpp_plus.jsonl").read_text().splitlines() if l.strip()][:150]

    # Stratified LiveCodeBench v6 (n=60 preserving Easy/Medium/Hard proportions)
    lcb_all = [json.loads(l) for l in (ROOT / "data/public_benchmarks/test6.jsonl").read_text().splitlines() if l.strip()]
    rng = random.Random(42)
    by_diff: Dict[str, list] = {}
    for row in lcb_all:
        by_diff.setdefault(str(row.get("difficulty", "medium")).lower(), []).append(row)
    lcb_sub = []
    for dname, rows in sorted(by_diff.items()):
        rows_c = list(rows)
        rng.shuffle(rows_c)
        take = max(1, round(60 * len(rows_c) / len(lcb_all)))
        lcb_sub.extend(rows_c[:take])
    lcb_sub = lcb_sub[:60]

    # AIME 2024 (n=30) & AIME 2025 (n=30)
    aime_all = pq.read_table(str(ROOT / "data/aime.parquet")).to_pylist()
    aime24 = [r for r in aime_all if "2024_AIME" in str(r.get("url", ""))] or aime_all[-30:]
    aime25 = [json.loads(l) for l in (ROOT / "data/public_benchmarks/aime_2025.jsonl").read_text().splitlines() if l.strip()]

    # GPQA Diamond (n=60 deterministic shuffled subset)
    gpqa_all = [json.loads(l) for l in (ROOT / "data/public_benchmarks/gpqa_diamond.jsonl").read_text().splitlines() if l.strip()]
    rng_g = random.Random(42)
    gpqa_shuf = list(gpqa_all)
    rng_g.shuffle(gpqa_shuf)
    gpqa_sub = gpqa_shuf[:60]

    # HumanEvalFix Python (n=164 full)
    hefix_pq = download_parquet_cached(
        "https://huggingface.co/api/datasets/bigcode/humanevalpack/parquet/python/test/0.parquet",
        cache_dir / "humanevalpack_python_test.parquet",
    )
    hefix_items = pq.read_table(str(hefix_pq)).to_pylist()

    # MMLU-Pro stratified (10 per category across all 14 categories = 140)
    mmlu_pq = download_parquet_cached(
        "https://huggingface.co/api/datasets/TIGER-Lab/MMLU-Pro/parquet/default/test/0.parquet",
        cache_dir / "mmlu_pro_test.parquet",
    )
    mmlu_all = pq.read_table(str(mmlu_pq)).to_pylist()
    rng_m = random.Random(42)
    by_cat: Dict[str, list] = {}
    for r in mmlu_all:
        by_cat.setdefault(str(r.get("category", "other")), []).append(r)
    mmlu_sub = []
    for cat in sorted(by_cat):
        rc = list(by_cat[cat])
        rng_m.shuffle(rc)
        mmlu_sub.extend(rc[:10])

    return {
        "humaneval_plus_direct": {
            "items": he_items, "thinking": False, "effort": None,
            "max_tokens": 1024, "temp": 0.0, "top_p": 1.0, "top_k": -1, "depths": (1, 2),
        },
        "humaneval_plus_think": {
            "items": he_items, "thinking": True, "effort": "medium",
            "max_tokens": 2048, "temp": 0.0, "top_p": 1.0, "top_k": -1, "depths": (1, 2),
        },
        "mbpp_plus_direct": {
            "items": mbpp_items, "thinking": False, "effort": None,
            "max_tokens": 1024, "temp": 0.0, "top_p": 1.0, "top_k": -1, "depths": (1, 2),
        },
        "mbpp_plus_think": {
            "items": mbpp_items, "thinking": True, "effort": "medium",
            "max_tokens": 2048, "temp": 0.0, "top_p": 1.0, "top_k": -1, "depths": (1, 2),
        },
        "humanevalfix_think": {
            "items": hefix_items, "thinking": True, "effort": "medium",
            "max_tokens": 2048, "temp": 0.0, "top_p": 1.0, "top_k": -1, "depths": (1, 2),
        },
        "aime_2024_4k": {
            "items": aime24, "thinking": True, "effort": "medium",
            "max_tokens": 4096, "temp": 0.0, "top_p": 1.0, "top_k": -1, "depths": (1, 2, 3),
        },
        "mmlu_pro_140": {
            "items": mmlu_sub, "thinking": True, "effort": "medium",
            "max_tokens": 4096, "temp": 0.0, "top_p": 1.0, "top_k": -1, "depths": (1, 2),
        },
        "livecodebench_v6_sub60": {
            "items": lcb_sub, "thinking": True, "effort": "xhigh",
            "max_tokens": 24576, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2),
        },
        "gpqa_diamond_sub60": {
            "items": gpqa_sub, "thinking": True, "effort": "xhigh",
            "max_tokens": 24576, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2),
        },
        "aime_2025_official": {
            "items": aime25, "thinking": True, "effort": "xhigh",
            "max_tokens": 24576, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3),
        },
    }


def build_prompt_for(suite_name: str, item: dict) -> str:
    if suite_name.startswith("humaneval_plus"):
        return build_he_prompt(item)
    if suite_name.startswith("mbpp_plus"):
        return build_mbpp_prompt(item)
    if suite_name.startswith("humanevalfix"):
        return build_humanevalfix_prompt(item)
    if suite_name.startswith("livecodebench"):
        return build_lcb_prompt(item)
    if suite_name.startswith("aime"):
        return build_aime_prompt(item)
    if suite_name.startswith("gpqa"):
        return build_gpqa_prompt(item)
    if suite_name.startswith("mmlu_pro"):
        return build_mmlu_pro_prompt(item)
    raise ValueError(suite_name)


def grade_item_for(suite_name: str, item: dict, text: str, thinking: bool) -> bool:
    if suite_name.startswith("humaneval_plus"):
        return grade_humaneval_plus(item, extract_code(text, thinking))
    if suite_name.startswith("mbpp_plus"):
        return grade_mbpp_plus(item, extract_code(text, thinking))
    if suite_name.startswith("humanevalfix"):
        return grade_humanevalfix(item, extract_code(text, thinking))
    if suite_name.startswith("livecodebench"):
        return grade_livecodebench(item, extract_code(text, thinking))
    if suite_name.startswith("aime"):
        return grade_aime(item, text)
    if suite_name.startswith("gpqa"):
        return grade_gpqa(item, text)
    if suite_name.startswith("mmlu_pro"):
        return grade_mmlu_pro(item, text)
    raise ValueError(suite_name)


def run_worker_depth(
    model_id: str,
    ckpt: str,
    T: int,
    out_dir: Path,
    cache_dir: Path,
    hf_repo: str = "",
    smoke_only: bool = False,
) -> None:
    """Executed inside an isolated subprocess with VLLM_LOOPED_NUM_PASSES=T."""
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    archs = ModelRegistry.get_supported_archs()
    assert "LoopedQwen3_5ForCausalLM" in archs, f"Plugin missing: {list(archs)[:10]}"

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb >= 110.0:
        max_num_seqs = 96
        max_model_len = 26624
        gpu_mem_util = 0.92
    else:
        max_num_seqs = 32
        max_model_len = 25600
        gpu_mem_util = 0.93
    print(
        f"[vLLM T={T}] GPU VRAM={vram_gb:.1f} GB -> max_num_seqs={max_num_seqs}, "
        f"max_model_len={max_model_len}, gdn_prefill_backend=triton",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(model_id)
    llm = LLM(
        model=model_id,
        hf_overrides={"architectures": ["LoopedQwen3_5ForCausalLM"]},
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=True,
        additional_config={"gdn_prefill_backend": "triton"},
    )

    # Always run an immediate 8-prompt smoke check right after model load (~2s)
    p_smoke = tok.apply_chat_template(
        [{"role": "user", "content": "Write `def add(a, b): return a + b` in a python block."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    outs_s = llm.generate([p_smoke] * 8, SamplingParams(temperature=0.0, max_tokens=64))
    toks_s = sum(len(o.outputs[0].token_ids) for o in outs_s)
    assert toks_s >= 16 and "def add" in outs_s[0].outputs[0].text, (
        f"Smoke output sanity check failed at T={T}: {outs_s[0].outputs[0].text!r}"
    )
    print(f"[smoke T={T}] Generated {toks_s} tokens cleanly: {outs_s[0].outputs[0].text[:80]!r}", flush=True)
    if smoke_only:
        return

    api = None
    if hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi()

    suites = load_all_suites(cache_dir)
    for sname, cfg in suites.items():
        if T not in cfg["depths"]:
            continue
        out_f = out_dir / f"{sname}_T{T}.jsonl"
        if out_f.exists():
            existing = [json.loads(l) for l in out_f.read_text().splitlines() if l.strip()]
            if any(r.get("summary") for r in existing):
                print(f"[skip] {sname} T={T} already completed!", flush=True)
                continue

        items = cfg["items"]
        thinking = cfg["thinking"]
        formatted_prompts = []
        sampling_params = []
        for idx, it in enumerate(items):
            up = build_prompt_for(sname, it)
            kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": thinking}
            if thinking and cfg["effort"]:
                kw["reasoning_effort"] = cfg["effort"]
            try:
                p_str = tok.apply_chat_template([{"role": "user", "content": up}], **kw)
            except TypeError:
                kw.pop("reasoning_effort", None)
                p_str = tok.apply_chat_template([{"role": "user", "content": up}], **kw)
            formatted_prompts.append(p_str)
            sp_kw: Dict[str, Any] = {
                "temperature": cfg["temp"],
                "top_p": cfg["top_p"],
                "max_tokens": cfg["max_tokens"],
            }
            if cfg["top_k"] > 0:
                sp_kw["top_k"] = cfg["top_k"]
            if cfg["temp"] > 0.0:
                sp_kw["seed"] = 42 + idx
            sampling_params.append(SamplingParams(**sp_kw))

        print(f"\n>>> [vLLM T={T}] Running {sname} (n={len(items)}, max_tok={cfg['max_tokens']}, thinking={thinking}) ...", flush=True)
        t0 = time.perf_counter()
        outputs = llm.generate(formatted_prompts, sampling_params)
        dt = time.perf_counter() - t0

        rows = []
        total_toks = 0
        for idx, (it, out) in enumerate(zip(items, outputs)):
            gen = out.outputs[0]
            raw_txt = gen.text
            # Remember chat_template appends `<think>\n` to prompt when thinking=True!
            full_txt = (f"<think>\n{raw_txt}" if (thinking and not raw_txt.lstrip().startswith("<think>")) else raw_txt)
            n_tok = len(gen.token_ids)
            total_toks += n_tok
            finish = str(gen.finish_reason or "stop")
            passed = grade_item_for(sname, it, full_txt, thinking)
            rows.append({
                "suite": sname,
                "T": T,
                "i": idx,
                "passed": bool(passed),
                "tokens": n_tok,
                "finish": finish,
            })

        n_pass = sum(r["passed"] for r in rows)
        n_caps = sum(r["finish"] == "length" for r in rows)
        tps = total_toks / max(1e-6, dt)
        summary = {
            "summary": True,
            "suite": sname,
            "T": T,
            "passed": n_pass,
            "n": len(rows),
            "pass_at_1": round(n_pass / max(1, len(rows)), 4),
            "cap_hits": n_caps,
            "mean_tokens": round(total_toks / max(1, len(rows)), 1),
            "wall_sec": round(dt, 1),
            "agg_tok_per_s": round(tps, 1),
        }
        with out_f.open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fh.write(json.dumps(summary) + "\n")
        print(
            f"<<< [vLLM T={T}] {sname}: {n_pass}/{len(rows)} ({100.0*n_pass/len(rows):.1f}%) | "
            f"caps={n_caps} | mean_tok={summary['mean_tokens']} | {tps:.1f} tok/s ({dt:.1f}s)",
            flush=True,
        )
        if api is not None:
            try:
                api.upload_file(
                    path_or_fileobj=str(out_f),
                    path_in_repo=f"v3_runs/vllm_eval_stage1a_600/{out_f.name}",
                    repo_id=hf_repo,
                )
            except Exception as exc:
                print(f"[hf-upload warn] {out_f.name}: {exc}", flush=True)


def aggregate_scoreboard(out_dir: Path, out_name: str = "scoreboard.json") -> dict:
    board: Dict[str, Dict[int, dict]] = {}
    items_by_suite: Dict[str, Dict[int, Dict[int, dict]]] = {}
    for p in sorted(out_dir.glob("*_T*.jsonl")):
        for ln in p.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            s = r["suite"]
            t = int(r["T"])
            if r.get("summary"):
                board.setdefault(s, {})[t] = r
            else:
                items_by_suite.setdefault(s, {}).setdefault(t, {})[int(r["i"])] = r

    paired = {}
    for s, tmap in board.items():
        paired[s] = {"depths": tmap}
        for t_cmp in (2, 3):
            if 1 in items_by_suite.get(s, {}) and t_cmp in items_by_suite.get(s, {}):
                i1 = items_by_suite[s][1]
                it = items_by_suite[s][t_cmp]
                common = sorted(set(i1) & set(it))
                wins = sum(1 for k in common if (not i1[k]["passed"] and it[k]["passed"]))
                losses = sum(1 for k in common if (i1[k]["passed"] and not it[k]["passed"]))
                paired[s][f"T{t_cmp}_vs_T1"] = {"wins": wins, "losses": losses, "net": wins - losses}
    out_json = out_dir / out_name
    out_json.write_text(json.dumps(paired, indent=2) + "\n")
    return paired


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-T", type=int, default=0, help="Internal single-depth worker mode")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--skip-standalone-smoke", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--passes", default="2,3,1")
    ap.add_argument("--out-dir", default="runs/v3_bugopt/vllm_eval_stage1a_600")
    ap.add_argument("--cache-dir", default="/workspace/eval_cache")
    ap.add_argument("--hf-repo", default="sliderforthewin/loopedqwen-v3-staging")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.worker_T > 0:
        run_worker_depth(
            args.model,
            args.ckpt,
            args.worker_T,
            out_dir,
            cache_dir,
            hf_repo=args.hf_repo,
            smoke_only=args.smoke_only,
        )
        return

    pass_list = [int(p.strip()) for p in args.passes.split(",") if p.strip()]
    # Only run a separate standalone T=2 smoke load if T=2 is NOT the very first pass
    # (when T=2 runs first, run_worker_depth executes the 8-prompt smoke gate immediately!)
    if not args.skip_standalone_smoke and (not pass_list or pass_list[0] != 2):
        env_s = dict(os.environ, VLLM_LOOPED_CKPT=str(args.ckpt), VLLM_LOOPED_NUM_PASSES="2", VLLM_WORKER_MULTIPROC_METHOD="spawn")
        rc = subprocess.call(
            [sys.executable, "-u", __file__, "--worker-T", "2", "--smoke-only", "--model", args.model, "--ckpt", args.ckpt, "--out-dir", str(out_dir), "--cache-dir", str(cache_dir), "--hf-repo", args.hf_repo],
            env=env_s,
        )
        if rc != 0:
            raise RuntimeError(f"vLLM smoke gate failed at T=2 (rc={rc})")

    # Full representative grid per depth T
    tag = "_".join(str(x) for x in pass_list)
    for T in pass_list:
        env = dict(os.environ, VLLM_LOOPED_CKPT=str(args.ckpt), VLLM_LOOPED_NUM_PASSES=str(T), VLLM_WORKER_MULTIPROC_METHOD="spawn")
        rc = subprocess.call(
            [sys.executable, "-u", __file__, "--worker-T", str(T), "--model", args.model, "--ckpt", args.ckpt, "--out-dir", str(out_dir), "--cache-dir", str(cache_dir), "--hf-repo", args.hf_repo],
            env=env,
        )
        if rc != 0:
            raise RuntimeError(f"vLLM grid worker failed at T={T} (rc={rc})")
        aggregate_scoreboard(out_dir, out_name=f"scoreboard_T{tag}.json")
        if args.hf_repo and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi
            api = HfApi()
            for f in out_dir.glob("*_T*.jsonl"):
                if f.is_file():
                    api.upload_file(path_or_fileobj=str(f), path_in_repo=f"v3_runs/vllm_eval_stage1a_600/{f.name}", repo_id=args.hf_repo)

    board = aggregate_scoreboard(out_dir, out_name=f"scoreboard_T{tag}.json")
    print("\n================ FINAL vLLM REPRESENTATIVE SCOREBOARD ================", flush=True)
    print(json.dumps(board, indent=2), flush=True)


if __name__ == "__main__":
    main()
