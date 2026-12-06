"""Broad Comparative Public Benchmark Runner for Bonsai 2.5 27B (T=3 + LoopCD=0.15) on 24 GB Mac mini.

Runs the exact 4 public suites matching `docs/V31_AND_LOOPCD_REVIEW.md` using pure Python stdlib
at the optimal verified 24 GB M4 Pro concurrency (`--max-concurrent 6 --no-mtp --kv-quant 8`):
  1. HumanEval+ Direct (n=164, no <think>)     [BF16 Stock 79.9% | BF16 Looped 80.5%]
  2. AIME 2025 Official (n=30, <think>)        [BF16 Stock 24k 73.3% / 64k 90.0% | BF16 Looped 90.0%]
  3. LiveCodeBench v6 sub40 (n=40, <think>)    [BF16 Stock 24k 55.0% / 64k 65.0% | BF16 Looped 77.5%]
  4. GPQA Diamond Gate-50 (n=50, <think>)      [BF16 Stock 24k 86.0% | BF16 Looped 80.0%]

Features per-item JSONL checkpointing, exact macOS Unified Memory (`ri_phys_footprint`) tracking,
and live side-by-side comparison against 54 GB BF16 Stock & Looped Qwen3.8-27B.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import ctypes
import gzip
import json
import pickle
import re
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Optional

_LIBSYS = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
GPQA_BOXED = re.compile(r"\\boxed\{\s*\(?([A-Da-d])\)?\s*\}")
GPQA_ANS = re.compile(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-Da-d])\)?\b", re.IGNORECASE)
GPQA_LAST_OPT = re.compile(r"\b([A-D])\b")

LCB_IMPORTS = (
    "from typing import *\n"
    "import math, sys, os, re, json, bisect, heapq, collections, itertools, functools\n"
    "from collections import defaultdict, deque, Counter, OrderedDict\n"
    "from functools import lru_cache, cache, cmp_to_key\n"
    "from itertools import accumulate, combinations, permutations, product, groupby\n"
    "sys.setrecursionlimit(200000)\n"
)

BF16_REFS = {
    "humaneval_plus_direct": ("79.9% (131/164, 255t)", "80.5% (132/164, 237t)"),
    "aime_2025": ("24k: 73.3% (22/30) | 64k: 90.0% (27/30, 19021t)", "90.0% (27/30, 9957t)"),
    "livecodebench_v6_sub40": ("24k: 55.0% (22/40) | 64k: 65.0% (26/40, 27374t)", "77.5% (31/40, 8917t)"),
    "gpqa_gate50": ("24k: 86.0% (43/50) | 64k: 94.0% (47/50, 17250t)", "80.0% (40/50, 5529t)"),
}


def get_mem_gb(pid: int) -> dict[str, float]:
    buf = (ctypes.c_uint64 * 64)()
    rc = _LIBSYS.proc_pid_rusage(int(pid), 4, ctypes.byref(buf))
    if rc != 0:
        return {"rss_gb": 0.0, "phys_gb": 0.0, "peak_phys_gb": 0.0}
    gib = float(1024**3)
    return {
        "rss_gb": round(buf[8] / gib, 2),
        "phys_gb": round(buf[9] / gib, 2),
        "peak_phys_gb": round(buf[30] / gib, 2),
    }


def extract_code(body: str) -> Optional[str]:
    if not body:
        return None
    if "</think>" in body:
        _, _, body = body.rpartition("</think>")
    blocks = CODE_BLOCK_RE.findall(body)
    if blocks:
        return blocks[-1].strip()
    stripped = body.strip()
    if any(k in stripped for k in ("def ", "class Solution", "import ", "input(")):
        return stripped
    return None


def grade_humaneval_plus(item: dict, content: str, timeout_s: float = 8.0) -> bool:
    code = extract_code(content)
    if not code:
        return False
    ep = item["entry_point"]
    if f"def {ep}" in code:
        full_src = (
            "from typing import *\nimport math, re, collections, heapq, bisect, itertools, functools\n"
            + item["prompt"]
            + "\n    pass\n\n"
            + code
            + "\n\n"
            + item["test"]
            + f"\ncheck({ep})\n"
        )
    else:
        full_src = item["prompt"] + code + "\n\n" + item["test"] + f"\ncheck({ep})\n"
    try:
        proc = subprocess.run([sys.executable, "-c", full_src], capture_output=True, text=True, timeout=timeout_s)
        return proc.returncode == 0
    except Exception:
        return False


def decode_lcb_tests(item: dict) -> list[dict]:
    tests = list(json.loads(item["public_test_cases"]))
    priv_raw = item["private_test_cases"]
    try:
        priv = json.loads(priv_raw)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw.encode("utf-8")))))
    tests.extend(priv)
    return tests


def _norm_stdout(s: str) -> list[str]:
    return [line.strip() for line in s.strip().splitlines() if line.strip()]


def grade_livecodebench(item: dict, content: str, timeout_s: float = 12.0) -> bool:
    code = extract_code(content)
    if not code:
        return False
    tests = decode_lcb_tests(item)
    if not tests:
        return False
    testtype = tests[0].get("testtype", "stdin")
    if testtype == "functional":
        meta = json.loads(item["metadata"]) if isinstance(item["metadata"], str) else (item["metadata"] or {})
        fn_name = meta.get("func_name")
        if not fn_name:
            return False
        runner = (
            LCB_IMPORTS
            + code
            + "\n\nimport json as _json, sys as _sys\n"
            + "_tests = _json.loads(_sys.stdin.read())\n"
            + "_sol = Solution() if 'Solution' in globals() else None\n"
            + f"_fn = getattr(_sol, {fn_name!r}) if (_sol is not None and hasattr(_sol, {fn_name!r})) else globals()[{fn_name!r}]\n"
            + "for _t in _tests:\n"
            + "    _args = [_json.loads(_l) for _l in _t['input'].splitlines() if _l.strip()]\n"
            + "    _exp = _json.loads(_t['output'])\n"
            + "    _got = _fn(*_args)\n"
            + "    if isinstance(_got, tuple): _got = list(_got)\n"
            + "    if _got != _exp: raise AssertionError((_got, _exp))\n"
        )
        try:
            proc = subprocess.run([sys.executable, "-c", runner], input=json.dumps(tests), capture_output=True, text=True, timeout=timeout_s)
            return proc.returncode == 0
        except Exception:
            return False
    # stdin/stdout test runner
    full_src = LCB_IMPORTS + code
    for t in tests:
        try:
            proc = subprocess.run([sys.executable, "-c", full_src], input=str(t["input"]), capture_output=True, text=True, timeout=4.0)
            if proc.returncode != 0:
                return False
            if _norm_stdout(proc.stdout) != _norm_stdout(str(t["output"])):
                return False
        except Exception:
            return False
    return True


def grade_aime(item: dict, content: str) -> bool:
    if not content:
        return False
    text = content.rpartition("</think>")[2] if "</think>" in content else content
    gold = str(item["answer"]).strip().lstrip("0") or "0"
    boxed = BOXED_RE.findall(text)
    cand = None
    if boxed:
        nums = re.findall(r"-?\d+", boxed[-1].replace(",", ""))
        if nums:
            cand = nums[-1].lstrip("0") or "0"
    if cand is None:
        m = re.findall(r"####\s*(-?\d+)", text)
        if m:
            cand = m[-1].lstrip("0") or "0"
    if cand is None:
        nums = re.findall(r"\b\d{1,3}\b", text[-200:])
        if nums:
            cand = nums[-1].lstrip("0") or "0"
    return cand == gold


def grade_gpqa(item: dict, content: str) -> bool:
    if not content:
        return False
    text = content.rpartition("</think>")[2] if "</think>" in content else content
    gold = str(item["answer"]).strip().upper()
    m = GPQA_BOXED.findall(text)
    if m:
        return m[-1].upper() == gold
    m = GPQA_ANS.findall(text)
    if m:
        return m[-1].upper() == gold
    m = GPQA_LAST_OPT.findall(text[-160:])
    return (m[-1].upper() == gold) if m else False


def build_prompt(suite: str, item: dict) -> str:
    if suite == "humaneval_plus_direct":
        return (
            "Complete the following Python function. Return only a single ```python code block "
            "containing the complete, self-contained implementation (including any needed imports).\n\n"
            f"```python\n{item['prompt']}```"
        )
    if suite == "aime_2025":
        return (
            "Solve the following AIME math competition problem. Show your reasoning clearly "
            "and put the final integer answer (0 to 999) inside \\boxed{...}.\n\n"
            f"{item['problem'].strip()}"
        )
    if suite == "livecodebench_v6_sub40":
        starter = (item.get("starter_code") or "").strip()
        if starter:
            return (
                "Solve the following programming problem in Python 3. "
                "Implement the required method inside `class Solution` and return only a single ```python code block.\n\n"
                f"### Problem\n{item['question_content']}\n\n"
                f"### Starter Code\n```python\n{starter}\n```"
            )
        return (
            "Solve the following competitive programming problem in Python 3, reading from standard input "
            "and writing to standard output. Return only a single ```python code block.\n\n"
            f"### Problem\n{item['question_content']}"
        )
    return (
        "Answer the following multiple-choice question. Reason carefully and put only the final "
        "option letter (A, B, C, or D) inside \\boxed{...}.\n\n"
        f"{item['question'].strip()}"
    )


def grade_item(suite: str, item: dict, content: str) -> bool:
    if suite == "humaneval_plus_direct":
        return grade_humaneval_plus(item, content)
    if suite == "aime_2025":
        return grade_aime(item, content)
    if suite == "livecodebench_v6_sub40":
        return grade_livecodebench(item, content)
    return grade_gpqa(item, content)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(Path.home() / "experiments" / "looped_mini_bench"))
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--pack", default=str(Path.home() / "experiments" / "looped_mini_bench" / "pack_bonsai_T3_mtp"))
    ap.add_argument("--arm-tag", default="bonsai_T3_loopcd_c6")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ctx-size", type=int, default=16384)
    ap.add_argument("--port", type=int, default=11239)
    args = ap.parse_args()

    work = Path(args.work_dir).expanduser().resolve()
    out_dir = work / "comparative_eval" / args.arm_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    mlx_bin = "/opt/homebrew/bin/mlx-serve"
    url = f"http://127.0.0.1:{args.port}"

    # Ensure 0.3.5 plugin is installed
    dylib_035 = work / "liblooped_qwen38.dylib"
    if dylib_035.is_file():
        subprocess.run([mlx_bin, "plugin", "install", str(dylib_035), "--yes"], check=True)

    with gzip.open(args.bundle, "rt", encoding="utf-8") as gz:
        bundle = json.load(gz)

    subprocess.run(["pkill", "-9", "-x", "mlx-serve"], check=False)
    time.sleep(2.5)

    srv_log = out_dir / "mlx_serve.log"
    fh = srv_log.open("w")
    cmd = [
        mlx_bin,
        "--model",
        args.pack,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--no-mtp",
        "--max-concurrent",
        str(args.workers),
        "--ctx-size",
        str(args.ctx_size),
        "--kv-quant",
        "8",
        "--timeout",
        "28800",
    ]
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    try:
        for _ in range(150):
            if proc.poll() is not None:
                raise RuntimeError(f"mlx-serve exited early:\n{srv_log.read_text()[-2000:]}")
            try:
                urllib.request.urlopen(f"{url}/v1/models", timeout=2).read()
                break
            except Exception:
                time.sleep(1.0)
        else:
            raise TimeoutError("mlx-serve failed to start")

        print(
            f"==> Started {args.arm_tag} (c={args.workers}, --no-mtp, --kv-quant 8, ctx={args.ctx_size}) | "
            f"idle_mem={get_mem_gb(proc.pid)}",
            flush=True,
        )

        suite_plan = [
            # (suite_key, thinking, temp, top_p, max_tokens)
            ("humaneval_plus_direct", False, 0.0, 1.0, 1536),
            ("aime_2025", True, 0.6, 0.95, 14336),
            ("livecodebench_v6_sub40", True, 0.6, 0.95, 12288),
            ("gpqa_gate50", True, 0.6, 0.95, 12288),
        ]

        summary_all: dict[str, Any] = {}
        summary_path = out_dir / "summary.json"
        if summary_path.is_file():
            summary_all = json.loads(summary_path.read_text())

        for suite_key, thinking, temp, top_p, max_tok in suite_plan:
            items = bundle[suite_key]
            jsonl_f = out_dir / f"{suite_key}.jsonl"
            done_map: dict[int, dict] = {}
            if jsonl_f.is_file():
                for line in jsonl_f.read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        done_map[int(r["idx"])] = r

            print(
                f"\n==================== [{time.strftime('%H:%M:%S')}] SUITE: {suite_key} "
                f"(n={len(items)}, done={len(done_map)}, c={args.workers}, think={thinking}) ====================",
                flush=True,
            )
            todo = [(i, it) for i, it in enumerate(items) if i not in done_map]
            t_suite0 = time.perf_counter()

            def _eval_one(pair: tuple[int, dict]) -> dict:
                idx, it = pair
                prompt = build_prompt(suite_key, it)
                payload: dict[str, Any] = {
                    "model": "local",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tok,
                    "temperature": temp,
                    "top_p": top_p,
                    "seed": 42 + idx,
                    "chat_template_kwargs": {"enable_thinking": thinking},
                }
                if thinking:
                    payload["top_k"] = 20
                req = urllib.request.Request(
                    f"{url}/v1/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                t0 = time.perf_counter()
                resp = json.loads(urllib.request.urlopen(req, timeout=3600).read())
                el = time.perf_counter() - t0
                ch = resp["choices"][0]
                msg = ch["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                fin = ch.get("finish_reason", "")
                ctoks = int((resp.get("usage") or {}).get("completion_tokens", 0))
                ok = grade_item(suite_key, it, content)
                qid = it.get("task_id") or it.get("question_id") or f"{suite_key}:{idx}"
                return {
                    "idx": idx,
                    "qid": str(qid),
                    "passed": bool(ok),
                    "tokens": ctoks,
                    "has_reasoning": bool(reasoning),
                    "finish": fin,
                    "sec": round(el, 1),
                }

            done_cnt = len(done_map)
            pass_cnt = sum(1 for r in done_map.values() if r["passed"])
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_eval_one, pair) for pair in todo]
                for fut in concurrent.futures.as_completed(futs):
                    row = fut.result()
                    done_map[int(row["idx"])] = row
                    done_cnt += 1
                    if row["passed"]:
                        pass_cnt += 1
                    with jsonl_f.open("a") as jh:
                        jh.write(json.dumps(row) + "\n")
                    if suite_key != "humaneval_plus_direct" or done_cnt % 16 == 0 or done_cnt == len(items):
                        print(
                            f"  [{suite_key}] {done_cnt:3d}/{len(items)} | running={pass_cnt}/{done_cnt} ({100*pass_cnt/done_cnt:5.1f}%) | "
                            f"last={row['qid'][:24]:24s} -> {'PASS' if row['passed'] else 'FAIL'} ({row['tokens']:5d}t, {row['sec']:5.1f}s, {row['finish']})",
                            flush=True,
                        )

            wall = time.perf_counter() - t_suite0
            all_rows = [done_map[i] for i in sorted(done_map)]
            n_tot = len(all_rows)
            n_pass = sum(1 for r in all_rows if r["passed"])
            tot_tok = sum(int(r["tokens"]) for r in all_rows)
            mean_tok = tot_tok / max(1, n_tot)
            mem = get_mem_gb(proc.pid)
            n_len = sum(1 for r in all_rows if r.get("finish") == "length")
            agg_tps = tot_tok / max(1e-6, wall) if todo else 0.0
            bf16_stock, bf16_loop = BF16_REFS[suite_key]
            summary_all[suite_key] = {
                "n": n_tot,
                "passed": n_pass,
                "pct": round(100.0 * n_pass / max(1, n_tot), 1),
                "mean_tokens": round(mean_tok, 0),
                "finish_length_count": n_len,
                "wall_min": round(wall / 60.0, 1),
                "agg_tok_s": round(agg_tps, 2),
                "peak_phys_gb": mem["peak_phys_gb"],
                "bf16_stock_ref": bf16_stock,
                "bf16_looped_ref": bf16_loop,
            }
            summary_path.write_text(json.dumps(summary_all, indent=2) + "\n")
            print(
                f"  ==> [SUITE DONE: {suite_key}] Bonsai T=3+CD (12 GB on 24 GB Mini): "
                f"{n_pass}/{n_tot} ({100*n_pass/n_tot:.1f}%) | mean_tok={mean_tok:.0f} (len_cap={n_len}) | "
                f"wall={wall/60:.1f}m | agg={agg_tps:.1f} t/s | PeakRAM={mem['peak_phys_gb']:.2f}GB\n"
                f"      vs 54 GB BF16 Stock  : {bf16_stock}\n"
                f"      vs 54 GB BF16 Looped : {bf16_loop}",
                flush=True,
            )

        print("\n================ ALL 4 COMPARATIVE PUBLIC SUITES COMPLETE ================", flush=True)
        for k, s in summary_all.items():
            print(
                f"  {k:24s} | Bonsai T=3+CD: {s['passed']:3d}/{s['n']:3d} ({s['pct']:5.1f}%, {s['mean_tokens']:5.0f}t, {s['wall_min']:4.1f}m, {s['peak_phys_gb']:4.1f}GB) | "
                f"BF16 Stock: {s['bf16_stock_ref']} | BF16 Looped: {s['bf16_looped_ref']}",
                flush=True,
            )
    finally:
        proc.kill()
        proc.wait()


if __name__ == "__main__":
    main()
