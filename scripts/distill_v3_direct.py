#!/usr/bin/env python3
"""Overnight unit-test-verified Direct (enable_thinking=False) self-distillation
for Looped Qwen3.8-27B v3 on a local 24 GB Apple Silicon Mac.

What this script does:
  1. Downloads public unit-tested Python problem pools (KodCode-V1-SFT-R1,
     LeetCodeDataset, MBPP train split) and deduplicates strictly against all
     3,929 benchmark strings (HumanEval+, MBPP+, LiveCodeBench v5/v6, AIME,
     GSM8K test/platinum, GPQA Diamond).
  2. Saves ~2,000 deduped unit-tested problems to `data/v3_bugopt/rlvr_pool.jsonl`
     so Stage 2 RLVR is pre-staged at $0.
  3. Runs 2-worker concurrent rejection sampling against local `qwen38-serve`
     (`http://127.0.0.1:8080/v1/chat/completions`, `enable_thinking=False`) so
     every completion genuinely matches Stock Qwen3.8-27B's Direct docstring /
     inline-comment style.
  4. Executes each completion's fenced Python code against real unit tests in a
     sandboxed subprocess (timeout=4s) and keeps ONLY 100%-passing solutions.
  5. Merges passing Direct completions into `sft_train.jsonl`, `sft_train_2k.jsonl`,
     `sft_train_4k.jsonl`, updates `manifest.json`, and uploads the finalized v3
     dataset bundle to `sliderforthewin/loopedqwen-v3-staging`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v3_dataset import (
    BenchmarkDedup,
    TokenCounter,
    _norm_text,
    discover_parquet_urls,
    download_cached,
)

PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


# ---------------------------------------------------------------------------
# Subprocess Unit-Test Harnesses (KodCode / LeetCode / MBPP)
# ---------------------------------------------------------------------------
def extract_python_code(text: str) -> str:
    blocks = PY_FENCE_RE.findall(text)
    if blocks:
        # Prefer the longest block defining a function or class
        def_blocks = [b for b in blocks if ("def " in b or "class " in b)]
        return (max(def_blocks, key=len) if def_blocks else max(blocks, key=len)).strip()
    if "def " in text or "class " in text:
        return text.strip()
    return ""


def verify_problem_solution(problem: dict, code: str, timeout_s: float = 4.0) -> Tuple[bool, str]:
    if not code or len(code) < 15:
        return False, "empty_code"
    harness = problem["harness"]
    with tempfile.TemporaryDirectory(prefix="v3_ver_") as td:
        td_path = Path(td)
        if harness == "kodcode":
            (td_path / "solution.py").write_text(code + "\n")
            (td_path / "test_sol.py").write_text(problem["test_code"] + "\n")
            runner = (
                "import sys, types\n"
                "sys.path.insert(0, '.')\n"
                "import test_sol\n"
                "ran = 0\n"
                "for k, v in list(vars(test_sol).items()):\n"
                "    if k.startswith('test_') and callable(v):\n"
                "        v()\n"
                "        ran += 1\n"
                "assert ran > 0, 'no tests ran'\n"
            )
            cmd = [sys.executable, "-I", "-c", runner]
        elif harness == "leetcode":
            prefix = problem.get("prefix_code", "")
            entry = problem["entry_point"]
            script = (
                f"{prefix}\n\n{code}\n\n{problem['test_code']}\n\n"
                f"check({entry})\n"
            )
            (td_path / "run.py").write_text(script)
            cmd = [sys.executable, "-I", "run.py"]
        else:  # mbpp
            setup = problem.get("prefix_code", "")
            script = f"{setup}\n\n{code}\n\n{problem['test_code']}\n"
            (td_path / "run.py").write_text(script)
            cmd = [sys.executable, "-I", "run.py"]

        try:
            proc = subprocess.run(
                cmd,
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return True, "ok"
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return False, (err[-1][:160] if err else f"rc={proc.returncode}")
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, str(exc)[:160]


# ---------------------------------------------------------------------------
# Problem Pool Loaders (KodCode + LeetCodeDataset + MBPP train)
# ---------------------------------------------------------------------------
def load_unit_tested_pool(
    cache_dir: Path,
    dedup: BenchmarkDedup,
    *,
    max_pool: int = 2200,
    seed: int = 42,
    hf_token: Optional[str] = None,
) -> List[dict]:
    rng = random.Random(seed)
    pool: List[dict] = []
    seen_prompts: Set[str] = set()

    def _try_add(prob: dict) -> bool:
        if dedup.is_contaminated(prob["prompt"]):
            return False
        h = hashlib.sha256(_norm_text(prob["prompt"]).encode()).hexdigest()
        if h in seen_prompts:
            return False
        seen_prompts.add(h)
        pool.append(prob)
        return True

    # 1. KodCode/KodCode-V1-SFT-R1 (first 2 shards, diverse Python + pytest assertions)
    try:
        urls = discover_parquet_urls("KodCode/KodCode-V1-SFT-R1", token=hf_token, max_shards=2)
        kc_added = 0
        for u in urls:
            if kc_added >= int(max_pool * 0.55):
                break
            pq_path = download_cached(u, cache_dir, token=hf_token)
            rows = pq.read_table(pq_path).to_pylist()
            rng.shuffle(rows)
            for r in rows:
                if kc_added >= int(max_pool * 0.55):
                    break
                q = str(r.get("question") or "").strip()
                test_code = str(r.get("test") or "").strip()
                sol = str(r.get("solution") or "").strip()
                if not q or not test_code or "from solution import" not in test_code:
                    continue
                if "pytest." in test_code:
                    continue  # Keep stdlib-assert tests so runner needs zero third-party deps
                sig_hint = ""
                ti = r.get("test_info")
                if isinstance(ti, list) and ti and isinstance(ti[0], dict):
                    decl = ti[0].get("function_declaration")
                    if decl:
                        sig_hint = f"\n\nUse the exact function signature:\n```python\n{decl}\n```"
                prompt = (
                    f"Write a clean, well-documented Python solution for the following task. "
                    f"Include concise docstrings or brief inline comments for tricky edge cases, "
                    f"and return the complete code inside a ```python``` block.\n\n{q}{sig_hint}"
                )
                prob = {
                    "id": f"kodcode:{r.get('question_id', kc_added)}",
                    "source": "KodCode/KodCode-V1-SFT-R1",
                    "harness": "kodcode",
                    "prompt": prompt,
                    "test_code": test_code,
                    "prefix_code": "",
                    "entry_point": "",
                }
                # Sanity-check reference solution passes our runner so bad tests never waste inference
                if sol:
                    ok, _ = verify_problem_solution(prob, sol, timeout_s=3.0)
                    if not ok:
                        continue
                if _try_add(prob):
                    kc_added += 1
        print(f"[pool] KodCode verified problems: {kc_added}", flush=True)
    except Exception as exc:
        print(f"[pool] KodCode error: {exc}", flush=True)

    # 2. newfacade/LeetCodeDataset (Easy + Medium Python algorithmic problems)
    try:
        urls = discover_parquet_urls("newfacade/LeetCodeDataset", token=hf_token, max_shards=2)
        lc_added = 0
        for u in urls:
            if lc_added >= int(max_pool * 0.35):
                break
            pq_path = download_cached(u, cache_dir, token=hf_token)
            rows = pq.read_table(pq_path).to_pylist()
            rng.shuffle(rows)
            for r in rows:
                if lc_added >= int(max_pool * 0.35):
                    break
                if str(r.get("difficulty") or "") == "Hard":
                    continue  # Direct mode targets Easy/Medium; Hard belongs in <think>
                desc = str(r.get("problem_description") or "").strip()
                starter = str(r.get("starter_code") or "").strip()
                test_code = str(r.get("test") or "").strip()
                prefix = str(r.get("prompt") or "").strip()
                entry = str(r.get("entry_point") or "").strip()
                comp = str(r.get("completion") or "").strip()
                if not desc or not starter or not test_code or not entry:
                    continue
                prompt = (
                    f"Solve the following Python programming problem cleanly and directly. "
                    f"Include brief inline comments for key invariants/edge cases and return the "
                    f"complete `class Solution` implementation inside a ```python``` block.\n\n"
                    f"{desc}\n\nStarter code:\n```python\n{starter}\n```"
                )
                prob = {
                    "id": f"leetcode:{r.get('task_id', lc_added)}",
                    "source": "newfacade/LeetCodeDataset",
                    "harness": "leetcode",
                    "prompt": prompt,
                    "test_code": test_code,
                    "prefix_code": prefix,
                    "entry_point": entry,
                }
                if comp:
                    ok, _ = verify_problem_solution(prob, comp, timeout_s=3.0)
                    if not ok:
                        continue
                if _try_add(prob):
                    lc_added += 1
        print(f"[pool] LeetCode verified problems: {lc_added}", flush=True)
    except Exception as exc:
        print(f"[pool] LeetCode error: {exc}", flush=True)

    # 3. google-research-datasets/mbpp (train split ONLY, strictly deduped against mbpp_plus!)
    try:
        url = "https://huggingface.co/api/datasets/google-research-datasets/mbpp/parquet/full/train"
        req = urllib.request.Request(url, headers={"User-Agent": "loopedqwen-v3/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            shard_urls = json.loads(resp.read().decode())
        mbpp_added = 0
        for u in shard_urls[:1]:
            pq_path = download_cached(u, cache_dir, token=hf_token)
            rows = pq.read_table(pq_path).to_pylist()
            rng.shuffle(rows)
            for r in rows:
                text = str(r.get("text") or "").strip()
                code = str(r.get("code") or "").strip()
                setup = str(r.get("test_setup_code") or "").strip()
                tlist = r.get("test_list") or []
                if not text or not tlist:
                    continue
                # Extract function signature from reference code so model knows exact function name
                m_def = re.search(r"^(def\s+[a-zA-Z0-9_]+\([^)]*\)\s*:)", code, re.M)
                sig = f"\n\nUse the function signature `{m_def.group(1)}`." if m_def else ""
                prompt = (
                    f"{text}{sig}\n\n"
                    f"Write a clean, well-commented Python solution inside a ```python``` block."
                )
                prob = {
                    "id": f"mbpp_train:{r.get('task_id', mbpp_added)}",
                    "source": "google-research-datasets/mbpp:train",
                    "harness": "mbpp",
                    "prompt": prompt,
                    "test_code": "\n".join(str(t) for t in tlist),
                    "prefix_code": setup,
                    "entry_point": "",
                }
                if code:
                    ok, _ = verify_problem_solution(prob, code, timeout_s=3.0)
                    if not ok:
                        continue
                if _try_add(prob):
                    mbpp_added += 1
        print(f"[pool] MBPP train verified & deduped problems: {mbpp_added}", flush=True)
    except Exception as exc:
        print(f"[pool] MBPP error: {exc}", flush=True)

    rng.shuffle(pool)
    print(f"[pool] Total verified, zero-contamination pool: {len(pool)} problems", flush=True)
    return pool


# ---------------------------------------------------------------------------
# Local qwen38-serve Client (enable_thinking=False)
# ---------------------------------------------------------------------------
def query_direct(
    base_url: str,
    model: str,
    prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    timeout_s: float = 120.0,
) -> Tuple[str, int, float]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": 0.9,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = str(msg.get("content") or "").strip()
    n_tok = int(data.get("usage", {}).get("completion_tokens") or max(1, len(content) // 4))
    return content, n_tok, dt


def merge_and_upload(
    out_dir: Path,
    tok: TokenCounter,
    direct_path: Path,
    hf_repo: Optional[str],
    hf_token: Optional[str],
    seed: int = 42,
) -> None:
    base_path = out_dir / "sft_train.jsonl"
    base_rows = [json.loads(ln) for ln in base_path.read_text().splitlines() if ln.strip()] if base_path.exists() else []
    # Strip any older direct_distilled rows on re-merge so merge is idempotent
    base_rows = [r for r in base_rows if r.get("task") != "v3_direct_code"]
    direct_rows = [json.loads(ln) for ln in direct_path.read_text().splitlines() if ln.strip()] if direct_path.exists() else []

    seen: Set[str] = set()
    merged: List[dict] = []
    for r in base_rows + direct_rows:
        h = hashlib.sha256(_norm_text(r["prompt"]).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        if "tokens" not in r or not r["tokens"]:
            r["tokens"] = tok.count_item(r)
        merged.append(r)

    rng = random.Random(seed)
    rng.shuffle(merged)

    items_2k = [x for x in merged if x["tokens"] <= 2048]
    items_4k = [x for x in merged if x["tokens"] <= 4096]

    def _dump(path: Path, rows: List[dict]) -> None:
        tmp = path.with_suffix(".jsonl.tmp")
        with tmp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, path)

    _dump(out_dir / "sft_train.jsonl", merged)
    _dump(out_dir / "sft_train_2k.jsonl", items_2k)
    _dump(out_dir / "sft_train_4k.jsonl", items_4k)

    toks_sorted = sorted(x["tokens"] for x in merged)
    def _pct(p: float) -> int:
        return toks_sorted[min(len(toks_sorted) - 1, int(len(toks_sorted) * p))] if toks_sorted else 0

    buckets: Dict[str, int] = {}
    for x in merged:
        b = x.get("bucket", "unknown")
        buckets[b] = buckets.get(b, 0) + 1

    manifest = {
        "total_items": len(merged),
        "items_le_2048": len(items_2k),
        "items_le_4096": len(items_4k),
        "direct_items": sum(1 for x in merged if x.get("is_direct")),
        "direct_code_verified": len(direct_rows),
        "think_items": sum(1 for x in merged if not x.get("is_direct")),
        "buckets": buckets,
        "tokens_p50": _pct(0.50),
        "tokens_p90": _pct(0.90),
        "tokens_p99": _pct(0.99),
        "tokens_max": toks_sorted[-1] if toks_sorted else 0,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[merge] Updated manifest:\n{json.dumps(manifest, indent=2)}", flush=True)

    if hf_repo and hf_token:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hf_repo, private=True, exist_ok=True)
        for fname in ("sft_train.jsonl", "sft_train_2k.jsonl", "sft_train_4k.jsonl", "rlvr_pool.jsonl", "direct_distilled.jsonl", "manifest.json"):
            fpath = out_dir / fname
            if fpath.exists():
                print(f"[upload] Uploading {fname} ({fpath.stat().st_size / 1e6:.2f} MB) -> {hf_repo}/v3_data/{fname}", flush=True)
                api.upload_file(path_or_fileobj=str(fpath), path_in_repo=f"v3_data/{fname}", repo_id=hf_repo)
        print("[upload] All v3 dataset files uploaded to private HF staging repo!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data/v3_bugopt")
    ap.add_argument("--cache-dir", default="/Volumes/FastExt/loopedqwen-v3/cache")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--target-direct", type=int, default=1000)
    ap.add_argument("--max-pool", type=int, default=2200)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--hf-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.time()
    deadline = t_start + args.max_hours * 3600.0
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        tp = Path.home() / ".cache/huggingface/token"
        if tp.exists():
            hf_token = tp.read_text().strip()

    tok = TokenCounter(cache_dir)
    dedup = BenchmarkDedup(repo_root)

    # 1. Build or reuse unit-tested RLVR + Direct problem pool
    pool_path = out_dir / "rlvr_pool.jsonl"
    if pool_path.exists() and pool_path.stat().st_size > 10_000:
        pool = [json.loads(ln) for ln in pool_path.read_text().splitlines() if ln.strip()]
        print(f"[pool] Reusing {len(pool)} problems from {pool_path}", flush=True)
    else:
        pool = load_unit_tested_pool(cache_dir, dedup, max_pool=args.max_pool, seed=args.seed, hf_token=hf_token)
        with pool_path.open("w") as f:
            for p in pool:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"[pool] Saved {len(pool)} unit-tested problems to {pool_path}", flush=True)

    # 2. Resume support
    direct_path = out_dir / "direct_distilled.jsonl"
    done_ids: Set[str] = set()
    if direct_path.exists():
        for ln in direct_path.read_text().splitlines():
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln).get("problem_id", ""))
                except Exception:
                    pass
    n_passed = len(done_ids)
    print(f"[distill] Resuming with {n_passed}/{args.target_direct} verified Direct completions", flush=True)

    remaining = [p for p in pool if p["id"] not in done_ids]
    lock = threading.Lock()
    stats = {"passed": n_passed, "attempted": 0, "tokens": 0, "stop": False}

    def _worker(prob: dict) -> Optional[dict]:
        if stats["stop"] or time.time() >= deadline:
            return None
        for attempt, temp in enumerate((0.35, 0.70)):
            if stats["stop"] or time.time() >= deadline:
                return None
            try:
                content, n_tok, _ = query_direct(
                    args.base_url,
                    args.model,
                    prob["prompt"],
                    temperature=temp,
                    max_tokens=args.max_tokens,
                )
            except Exception as exc:
                print(f"  [warn] LLM error on {prob['id']}: {exc}", flush=True)
                time.sleep(2.0)
                continue

            with lock:
                stats["tokens"] += n_tok

            # Reject if model leaked non-empty <think> block; strip empty <think></think>
            m_th = THINK_BLOCK_RE.search(content)
            if m_th:
                if m_th.group(1).strip():
                    continue
                content = THINK_BLOCK_RE.sub("", content).strip()

            code = extract_python_code(content)
            ok, reason = verify_problem_solution(prob, code, timeout_s=4.0)
            if ok:
                item = {
                    "task": "v3_direct_code",
                    "bucket": "bucket3_direct_code",
                    "problem_id": prob["id"],
                    "prompt": prob["prompt"],
                    "reasoning": "",
                    "answer": content,
                    "source": f"v3_direct_qwen38:{prob['source']}",
                    "is_direct": True,
                    "attempt": attempt + 1,
                }
                item["tokens"] = tok.count_item(item)
                return item
        return None

    with direct_path.open("a") as out_f, ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = []
        idx = 0
        # Feed lazily so we stop cleanly right at target_direct
        while idx < len(remaining) and len(futs) < args.concurrency * 2:
            futs.append(ex.submit(_worker, remaining[idx]))
            idx += 1

        while futs:
            done_set = []
            for f in as_completed(futs):
                done_set.append(f)
                res = f.result()
                with lock:
                    stats["attempted"] += 1
                    if res is not None:
                        out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        out_f.flush()
                        stats["passed"] += 1
                    if stats["passed"] >= args.target_direct or time.time() >= deadline:
                        stats["stop"] = True
                    if stats["attempted"] % 10 == 0 or (res is not None and stats["passed"] <= 5):
                        dt = max(1.0, time.time() - t_start)
                        tps = stats["tokens"] / dt
                        rate = 100.0 * (stats["passed"] - n_passed) / max(1, stats["attempted"])
                        rem_need = max(0, args.target_direct - stats["passed"])
                        pass_per_min = max(1e-4, (stats["passed"] - n_passed) / (dt / 60.0))
                        eta_min = rem_need / pass_per_min if stats["passed"] > n_passed else -1.0
                        print(
                            f"[distill] passed={stats['passed']}/{args.target_direct} "
                            f"tried={stats['attempted']} ({rate:.1f}% pass) "
                            f"tok/s={tps:.1f} elapsed={dt/60:.1f}m eta={eta_min:.0f}m",
                            flush=True,
                        )
                break
            for f in done_set:
                futs.remove(f)
            while not stats["stop"] and idx < len(remaining) and len(futs) < args.concurrency * 2:
                futs.append(ex.submit(_worker, remaining[idx]))
                idx += 1

    print(
        f"[distill] Finished Direct rejection sampling: {stats['passed']} verified items in {(time.time() - t_start)/60:.1f}m",
        flush=True,
    )
    merge_and_upload(out_dir, tok, direct_path, args.hf_repo, hf_token, seed=args.seed)
    print("[distill] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
