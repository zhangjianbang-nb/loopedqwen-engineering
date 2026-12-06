"""High-throughput concurrent public benchmark evaluator backed by `mlx-serve`.

Reuses the exact prompts, graders, resume logic, and JSONL schema of
`scripts/eval_public_coding.py` while driving our LoopedQwen38-enabled
`mlx-serve` server (`/v1/completions` with exact tokenizer token IDs,
continuous batching, prefix caching, and native BF16 MTP speculative decoding).

Usage:
  python scripts/eval_public_mlx_serve.py \
      --server http://127.0.0.1:11234 \
      --tokenizer models/Qwen3.8-27B-8bit \
      --benchmarks humaneval_plus,aime,livecodebench_v6 \
      --T 2 --thinking --effort medium --concurrency 16 \
      --out runs/v2_coder/eval_public
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from scripts.eval_public_coding import (
    build_aime_prompt,
    build_he_prompt,
    build_lcb_prompt,
    extract_code,
    grade_aime,
    grade_humaneval_plus,
    grade_livecodebench,
)


def build_mbpp_prompt(item: dict) -> str:
    tests = "\n".join(item.get("test_list") or [])
    return (
        "Write a Python function to solve the following task. "
        "Your solution must pass the given example assertions and match the exact function name and signature. "
        "Return only a single ```python code block.\n\n"
        f"### Task\n{item['prompt'].strip()}\n\n"
        f"### Example Tests\n```python\n{tests}\n```"
    )


def grade_mbpp_plus(item: dict, code: Optional[str], timeout_s: float = 10.0) -> bool:
    if not code:
        return False
    imports = "\n".join(item.get("test_imports") or [])
    full_src = (
        "from typing import *\nimport math, re, collections, heapq, bisect, itertools, functools\n"
        + imports
        + "\n"
        + code
        + "\n\n"
        + item["test"]
        + "\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_src],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode == 0
    except Exception:
        return False


def build_gpqa_prompt(item: dict) -> str:
    return (
        "Answer the following multiple-choice question. Reason carefully and put only the final "
        "option letter (A, B, C, or D) inside \\boxed{...}.\n\n"
        f"{item['question'].strip()}"
    )


_GPQA_BOXED = re.compile(r"\\boxed\{\s*\(?([A-Da-d])\)?\s*\}")
_GPQA_ANS = re.compile(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-Da-d])\)?\b", re.IGNORECASE)
_GPQA_LAST_OPT = re.compile(r"\b([A-D])\b")


def grade_gpqa(item: dict, raw_text: Optional[str]) -> bool:
    if not raw_text:
        return False
    text = raw_text.rpartition("</think>")[2] if "</think>" in raw_text else raw_text
    gold = str(item["answer"]).strip().upper()
    m = _GPQA_BOXED.findall(text)
    if m:
        return m[-1].upper() == gold
    m = _GPQA_ANS.findall(text)
    if m:
        return m[-1].upper() == gold
    m = _GPQA_LAST_OPT.findall(text[-160:])
    return (m[-1].upper() == gold) if m else False


def _post_chat_completions(
    base_url: str,
    model: str,
    user_content: str,
    max_tokens: int,
    *,
    thinking: bool = True,
    effort: Optional[str] = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: Optional[int] = None,
    presence_penalty: float = 0.0,
    seed: Optional[int] = None,
    timeout_s: float = 28800.0,
) -> tuple[str, str, int]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": user_content}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "stream": False,
    }
    if top_k is not None:
        payload["top_k"] = int(top_k)
    if presence_penalty != 0.0:
        payload["presence_penalty"] = float(presence_penalty)
    if seed is not None:
        payload["seed"] = int(seed)
    if not thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif effort:
        payload["reasoning_effort"] = effort
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = body["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if reasoning and "</think>" not in content:
        text = f"<think>{reasoning}</think>\n\n{content}"
    else:
        text = content
    finish = choice.get("finish_reason") or "stop"
    usage = body.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens", 0))
    return text, finish, comp_toks


def _post_completions(
    base_url: str,
    model: str,
    prompt: str | list[int],
    max_tokens: int,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: Optional[int] = None,
    presence_penalty: float = 0.0,
    seed: Optional[int] = None,
    timeout_s: float = 28800.0,
) -> tuple[str, str, int]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "stream": False,
    }
    if top_k is not None:
        payload["top_k"] = int(top_k)
    if presence_penalty != 0.0:
        payload["presence_penalty"] = float(presence_penalty)
    if seed is not None:
        payload["seed"] = int(seed)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = body["choices"][0]
    text = choice.get("text") or ""
    finish = choice.get("finish_reason") or "stop"
    usage = body.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens", 0))
    return text, finish, comp_toks


def _detect_model_id(base_url: str) -> str:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", method="GET")
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    models = body.get("data") or []
    if not models:
        raise RuntimeError(f"No models reported by {base_url}/v1/models")
    return str(models[0]["id"])


def generate_with_think_cap(
    base_url: str,
    model_id: str,
    prompt_str: str,
    max_tokens: int,
    think_cap: Optional[int],
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: Optional[int] = None,
    presence_penalty: float = 0.0,
    seed: Optional[int] = None,
) -> tuple[str, str, int, float]:
    kw = dict(temperature=temperature, top_p=top_p, top_k=top_k, presence_penalty=presence_penalty, seed=seed)
    t0 = time.perf_counter()
    if think_cap is None or think_cap >= max_tokens:
        text, finish, n_toks = _post_completions(base_url, model_id, prompt_str, max_tokens, **kw)
        return text, finish, n_toks, time.perf_counter() - t0

    # Phase 1: generate up to think_cap tokens.
    t1, f1, n1 = _post_completions(base_url, model_id, prompt_str, think_cap, **kw)
    if f1 != "length":
        return t1, f1, n1, time.perf_counter() - t0

    # Phase 2: if still inside <think>, close </think>\n\n; else continue remaining tokens.
    rem = max_tokens - think_cap
    if rem <= 0:
        return t1, f1, n1, time.perf_counter() - t0
    if "</think>" in t1:
        cont_prompt = prompt_str + t1
        t2, f2, n2 = _post_completions(base_url, model_id, cont_prompt, rem, **kw)
        return t1 + t2, f2, n1 + n2, time.perf_counter() - t0
    else:
        closer = "</think>\n\n"
        cont_prompt = prompt_str + t1 + closer
        t2, f2, n2 = _post_completions(base_url, model_id, cont_prompt, max(1, rem - 2), **kw)
        return t1 + closer + t2, f2, n1 + 2 + n2, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", default="http://127.0.0.1:11234")
    ap.add_argument("--api", choices=["completions", "chat"], default="completions",
                    help="Endpoint: /v1/completions (exact HF template) or /v1/chat/completions (server-native template, e.g. Inkling-2-Mini)")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--tokenizer", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--benchmarks", default="livecodebench_v6,aime,humaneval_plus")
    ap.add_argument("--T", type=int, required=True, help="Pass count T served by mlx-serve")
    ap.add_argument("--n-he", type=int, default=164)
    ap.add_argument("--n-lcb", type=int, default=175)
    ap.add_argument("--n-aime", type=int, default=90)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=None)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--effort", choices=["low", "medium", "xhigh"], default="medium")
    ap.add_argument("--temperature", type=float, default=None, help="Override benchmark default temperature")
    ap.add_argument("--top-p", type=float, default=None, help="Override benchmark default top_p")
    ap.add_argument("--top-k", type=int, default=None, help="Override benchmark default top_k")
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=None, help="Override benchmark default max_tokens")
    ap.add_argument("--no-think-cap", action="store_true", help="Disable forced </think> cap (standard leaderboard mode)")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", default="runs/v2_coder/eval_public")
    args = ap.parse_args()

    model_id = args.model_id or _detect_model_id(args.server)
    tok = None if args.api == "chat" else AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    T = int(args.T)

    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for bname in bench_list:
        use_thinking = bool(args.thinking)
        effort = args.effort
        temp = 0.0
        top_p = 1.0
        top_k: Optional[int] = None
        if bname in ("humaneval_plus", "humaneval_plus_direct"):
            items = pq.read_table(
                str(ROOT / "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet")
            ).to_pylist()[: args.n_he]
            prompt_fn = build_he_prompt
            grade_fn = grade_humaneval_plus
            if bname == "humaneval_plus_direct":
                use_thinking = False
            max_toks, think_cap = (1536, 1024) if use_thinking else (1024, None)
            id_key = "task_id"
            use_raw_text = False
        elif bname in ("mbpp_plus", "mbpp_plus_direct"):
            items = [
                json.loads(l)
                for l in (ROOT / "data/public_benchmarks/mbpp_plus.jsonl").read_text().splitlines()
                if l.strip()
            ]
            prompt_fn = build_mbpp_prompt
            grade_fn = grade_mbpp_plus
            if bname == "mbpp_plus_direct":
                use_thinking = False
            max_toks, think_cap = (2048, 1536) if use_thinking else (1024, None)
            id_key = "task_id"
            use_raw_text = False
        elif bname in ("livecodebench_v6", "livecodebench_v6_16k", "livecodebench_v6_official"):
            items = [
                json.loads(l)
                for l in (ROOT / "data/public_benchmarks/test6.jsonl").read_text().splitlines()
                if l.strip()
            ][: args.n_lcb]
            prompt_fn = build_lcb_prompt
            grade_fn = grade_livecodebench
            if bname == "livecodebench_v6_official":
                use_thinking = True
                effort = "xhigh"
                max_toks, think_cap = 81920, None
                temp, top_p, top_k = 1.0, 0.95, 20
            elif bname == "livecodebench_v6_16k":
                use_thinking = True
                effort = "xhigh"
                max_toks, think_cap = 16384, None
            else:
                max_toks, think_cap = (3072, 2048) if use_thinking else (1536, None)
            id_key = "question_id"
            use_raw_text = False
        elif bname == "aime":
            items = pq.read_table(str(ROOT / "data/aime.parquet")).to_pylist()[: args.n_aime]
            prompt_fn = build_aime_prompt
            grade_fn = grade_aime
            max_toks, think_cap = (4096, 3072) if use_thinking else (2048, None)
            id_key = "id"
            use_raw_text = True
        elif bname in ("aime_2024_16k", "aime_2024_official"):
            all_aime = pq.read_table(str(ROOT / "data/aime.parquet")).to_pylist()
            items = [r for r in all_aime if "2024_AIME" in str(r.get("url", ""))]
            prompt_fn = build_aime_prompt
            grade_fn = grade_aime
            use_thinking = True
            effort = "xhigh"
            if bname == "aime_2024_official":
                max_toks, think_cap = 81920, None
                temp, top_p, top_k = 1.0, 0.95, 20
            else:
                max_toks, think_cap = 16384, None
            id_key = "id"
            use_raw_text = True
        elif bname in ("aime_2025_16k", "aime_2025_official"):
            items = [
                json.loads(l)
                for l in (ROOT / "data/public_benchmarks/aime_2025.jsonl").read_text().splitlines()
                if l.strip()
            ]
            prompt_fn = build_aime_prompt
            grade_fn = grade_aime
            use_thinking = True
            effort = "xhigh"
            if bname == "aime_2025_official":
                max_toks, think_cap = 81920, None
                temp, top_p, top_k = 1.0, 0.95, 20
            else:
                max_toks, think_cap = 16384, None
            id_key = "problem_idx"
            use_raw_text = True
        elif bname in ("gpqa_diamond", "gpqa_diamond_official"):
            items = [
                json.loads(l)
                for l in (ROOT / "data/public_benchmarks/gpqa_diamond.jsonl").read_text().splitlines()
                if l.strip()
            ]
            prompt_fn = build_gpqa_prompt
            grade_fn = grade_gpqa
            use_thinking = True
            effort = "xhigh"
            if bname == "gpqa_diamond_official":
                max_toks, think_cap = 81920, None
                temp, top_p, top_k = 1.0, 0.95, 20
            else:
                max_toks, think_cap = 16384, None
            id_key = "id"
            use_raw_text = True
        else:
            raise ValueError(f"Unknown benchmark: {bname}")

        if args.temperature is not None:
            temp = float(args.temperature)
        if args.top_p is not None:
            top_p = float(args.top_p)
        if args.top_k is not None:
            top_k = int(args.top_k)
        if args.max_tokens is not None:
            max_toks = int(args.max_tokens)
        if args.no_think_cap:
            think_cap = None

        out_file = out_root / f"{bname}.jsonl"
        done: dict[tuple[int, int], dict] = {}
        if out_file.exists():
            for ln in out_file.read_text().splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if (
                    not r.get("summary")
                    and "T" in r
                    and "i" in r
                    and int(r.get("tokens", 0)) > 0
                    and r.get("finish") != "abort"
                ):
                    done[(int(r["T"]), int(r["i"]))] = r

        n_total = len(items)
        hi = min(n_total, args.end_idx) if args.end_idx is not None else n_total
        todo = [i for i in range(args.start_idx, hi) if (T, i) not in done]
        print(
            f"\n=== [mlx-serve] {bname} T={T} model={model_id} todo={len(todo)}/{hi-args.start_idx} "
            f"(conc={args.concurrency}, thinking={use_thinking}, effort={effort if use_thinking else None}, "
            f"max_tok={max_toks}, think_cap={think_cap}, temp={temp}, top_p={top_p}, top_k={top_k}) ===",
            flush=True,
        )
        if not todo:
            continue

        lock = threading.Lock()
        t_wall0 = time.perf_counter()
        completed_toks = 0
        completed_n = 0

        def _run_one(i: int) -> dict[str, Any]:
            user_prompt = prompt_fn(items[i])
            req_seed = (args.seed + i) if (args.seed is not None and temp > 0.0) else None
            if args.api == "chat":
                t0_req = time.perf_counter()
                text, finish, n_toks = _post_chat_completions(
                    args.server,
                    model_id,
                    user_prompt,
                    max_toks,
                    thinking=use_thinking,
                    effort=effort if use_thinking else None,
                    temperature=temp,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=args.presence_penalty,
                    seed=req_seed,
                )
                el = time.perf_counter() - t0_req
            else:
                prompt_str = tok.apply_chat_template(
                    [{"role": "user", "content": user_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=use_thinking,
                    reasoning_effort=effort,
                )
                text, finish, n_toks, el = generate_with_think_cap(
                    args.server,
                    model_id,
                    prompt_str,
                    max_toks,
                    think_cap,
                    temperature=temp,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=args.presence_penalty,
                    seed=req_seed,
                )
            if n_toks == 0 or finish == "abort":
                raise RuntimeError(f"Aborted/empty response for {bname} T={T} i={i} (finish={finish}, tokens={n_toks})")
            if use_raw_text:
                passed = grade_fn(items[i], text)
            else:
                # For chat API where server already stripped reasoning into content, don't require <think> tags
                code = extract_code(text, use_thinking and (args.api != "chat" or "<think>" in text))
                passed = grade_fn(items[i], code)
            return {
                "benchmark": bname,
                "T": T,
                "i": i,
                "id": items[i].get(id_key, str(i)),
                "difficulty": items[i].get("difficulty"),
                "passed": passed,
                "finish": finish,
                "tokens": n_toks,
                "seconds": el,
                "engine": "mlx-serve",
            }

        with out_file.open("a", buffering=1) as fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = [ex.submit(_run_one, i) for i in todo]
                for fut in concurrent.futures.as_completed(futs):
                    row = fut.result()
                    with lock:
                        done[(T, row["i"])] = row
                        fh.write(json.dumps(row) + "\n")
                        completed_n += 1
                        completed_toks += row["tokens"]
                        if completed_n % 8 == 0 or completed_n == len(todo):
                            dt = time.perf_counter() - t_wall0
                            rows_t = [r for (rt, _), r in done.items() if rt == T]
                            n_ok = sum(r["passed"] for r in rows_t)
                            print(
                                f"  [{bname}] T={T} {len(rows_t)}/{n_total} "
                                f"pass@1={n_ok}/{len(rows_t)} ({n_ok/len(rows_t):.1%}) | "
                                f"agg_tps={completed_toks/max(1e-6, dt):.1f} tok/s ({dt:.1f}s)",
                                flush=True,
                            )

        rows_t = [done[(T, i)] for i in range(n_total) if (T, i) in done]
        if len(rows_t) == n_total:
            n_pass = sum(r["passed"] for r in rows_t)
            wall_s = time.perf_counter() - t_wall0
            summary = {
                "summary": True,
                "benchmark": bname,
                "T": T,
                "passed": n_pass,
                "n": n_total,
                "pass_at_1": n_pass / n_total,
                "cap_hits": sum(r["finish"] == "length" for r in rows_t),
                "mean_tokens": sum(r["tokens"] for r in rows_t) / n_total,
                "mean_item_seconds": sum(r["seconds"] for r in rows_t) / n_total,
                "wall_seconds": wall_s,
                "sec_per_item": wall_s / max(1, len(todo)),
                "agg_tok_per_s": completed_toks / max(1e-6, wall_s),
                "max_tokens": max_toks,
                "think_cap": think_cap,
                "thinking": use_thinking,
                "effort": effort if use_thinking else None,
                "temperature": temp,
                "top_p": top_p,
                "top_k": top_k,
                "engine": "mlx-serve",
            }
            with out_file.open("a", buffering=1) as fh:
                fh.write(json.dumps(summary) + "\n")
            print(f"[{bname} FINAL T={T}] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
