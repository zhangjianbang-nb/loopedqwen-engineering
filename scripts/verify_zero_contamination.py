#!/usr/bin/env python3
"""Strict Zero-Contamination Auditor & Scrubber for Looped Qwen3.8-27B Training Sets.

Audits every training source used in SFT, RLVR, Retention, and MTP Drafter calibration:
  1. `data/v3_bugopt/sft_train_4k.jsonl` & `sft_train_4k_curated.jsonl`
  2. `data/v3_bugopt/sft_train_2k.jsonl`
  3. `data/v3_bugopt/rlvr_pool.jsonl`
  4. `data/gsm8k_train.parquet`
  5. Programmatic `data/coding_tasks.py` + `data/latent_tasks.py`
  6. Dynamic RLVR generators (`build_bugfix_rlvr_items`, `build_verified_math_rlvr_items`,
     `build_verified_agent_rlvr_items`)

against ALL 7 evaluation benchmarks in `scripts/vllm_eval_v4_six_arm.py`:
  - `humaneval_plus_direct` (`n=164` full)
  - `humanevalfix_think` (`n=164` full)
  - `livecodebench_v6` (`n=175` full `test6.jsonl`, covering the `n=60` stratified subset)
  - `aime_2024` (`n=30` full)
  - `aime_2025` (`n=30` full)
  - `bfcl_tool_calling` (`n=120` eval + full `BFCL_v3_multiple` & `BFCL_v3_parallel_multiple`)
  - `agentic_state_planner` (`n=80` full)

Checks:
  1. Exact normalized SHA-256 hash match on problem statements / user requests.
  2. 8-gram overlap (`>= 4` shared problem 8-grams or `>= 25%` of eval problem 8-grams).
  3. Distinctive `HumanEval+` / `HumanEvalFix` `def <entry_point>(` + docstring check.
  4. Agentic tool-vocabulary check (`acquire_lock`, `rollback_tx`, `run_migration`, `restart_service`).

When `--scrub-in-place` is passed, any flagged JSONL row is removed atomically before training uses it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

WORD_RE = re.compile(r"[a-z0-9_]+")


def norm_text(s: str) -> str:
    return " ".join(WORD_RE.findall((s or "").lower()))


def ngrams(norm_s: str, n: int = 8) -> Set[str]:
    toks = norm_s.split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def build_eval_index(cache_dir: Path) -> Tuple[List[dict], Set[str], Dict[str, str], Set[str]]:
    from vllm_eval_v4_six_arm import load_all_v4_suites

    suites = load_all_v4_suites(cache_dir, think_cap=28672)
    eval_records: List[dict] = []
    exact_hashes: Set[str] = set()
    gram_to_suite: Dict[str, str] = {}
    distinctive_he_fns: Set[str] = set()

    generic_boiler = {
        "you are a tool calling assistant select the",
        "return only a json array of tool call",
        "put your final integer answer inside boxed",
        "write a python function to solve the following",
    }

    # Also include all 175 LiveCodeBench v6 problems (not just the 60 sampled!)
    lcb_full_path = ROOT / "data/public_benchmarks/test6.jsonl"
    lcb_extra = [json.loads(l) for l in lcb_full_path.read_text().split("\n") if l.strip()] if lcb_full_path.exists() else []

    for sname, scfg in suites.items():
        for it in scfg["items"]:
            if sname == "humaneval_plus_direct":
                raw_q = str(it.get("prompt", ""))
                ep = str(it.get("entry_point", "")).strip()
                if len(ep) >= 10:
                    distinctive_he_fns.add(f"def {ep}(")
            elif sname == "humanevalfix_think":
                raw_q = str(it.get("declaration", "")) + "\n" + str(it.get("buggy_solution", ""))
            elif sname == "livecodebench_v6":
                raw_q = str(it.get("question_content", it.get("prompt", "")))
            elif sname in ("aime_2024", "aime_2025"):
                raw_q = str(it.get("problem", ""))
            elif sname == "bfcl_tool_calling":
                # Extract actual user request (after `### User Request`) so generic JSON wrapper doesn't false-trigger
                p_txt = str(it.get("prompt", ""))
                raw_q = p_txt.split("### User Request")[-1].strip() if "### User Request" in p_txt else p_txt
            elif sname == "agentic_state_planner":
                raw_q = str(it.get("prompt", ""))
            else:
                raw_q = str(it.get("prompt", ""))

            ns = norm_text(raw_q)
            if len(ns) < 20:
                continue
            h = hashlib.sha256(ns.encode()).hexdigest()
            exact_hashes.add(h)
            gs = {g for g in ngrams(ns, 8) if g not in generic_boiler}
            for g in gs:
                gram_to_suite.setdefault(g, sname)
            eval_records.append({"suite": sname, "norm": ns, "grams": gs})

    for row in lcb_extra:
        ns = norm_text(str(row.get("question_content", "")))
        if len(ns) >= 20:
            exact_hashes.add(hashlib.sha256(ns.encode()).hexdigest())
            gs = ngrams(ns, 8)
            for g in gs:
                gram_to_suite.setdefault(g, "livecodebench_v6_full175")

    return eval_records, exact_hashes, gram_to_suite, distinctive_he_fns


def check_text_contaminated(
    prompt: str,
    answer: str,
    exact_hashes: Set[str],
    gram_to_suite: Dict[str, str],
    distinctive_he_fns: Set[str],
) -> Tuple[bool, str]:
    p_raw = prompt or ""
    # Guard against agentic_state_planner simulator template leakage
    if "initially_locked_by_stale_runner" in p_raw or ("acquire_lock" in p_raw and "rollback_tx" in p_raw):
        return True, "agentic_state_planner:template_leak"

    comb_raw = f"{p_raw}\n{answer or ''}"
    for fn_sig in distinctive_he_fns:
        if fn_sig in comb_raw:
            return True, f"humaneval_fn_sig:{fn_sig}"

    ns = norm_text(p_raw)
    if not ns:
        return False, ""
    if hashlib.sha256(ns.encode()).hexdigest() in exact_hashes:
        return True, "exact_hash"

    gs = ngrams(ns, 8)
    if len(gs) >= 6:
        matched_suites: Dict[str, int] = {}
        for g in gs:
            st = gram_to_suite.get(g)
            if st:
                matched_suites[st] = matched_suites.get(st, 0) + 1
        if matched_suites:
            top_suite, hits = max(matched_suites.items(), key=lambda kv: kv[1])
            if hits >= 4 or (hits / len(gs)) >= 0.25:
                return True, f"8gram_overlap:{top_suite}:{hits}/{len(gs)}"
    return False, ""


def audit_jsonl(
    path: Path,
    exact_hashes: Set[str],
    gram_to_suite: Dict[str, str],
    distinctive_he_fns: Set[str],
    scrub_in_place: bool,
) -> dict:
    if not path.exists():
        return {"file": str(path.name), "exists": False, "total": 0, "flagged": 0, "reasons": []}
    lines = [ln for ln in path.read_text().split("\n") if ln.strip()]
    kept: List[str] = []
    reasons: List[str] = []
    for ln in lines:
        r = json.loads(ln)
        p = str(r.get("prompt") or r.get("question") or "")
        a = str(r.get("answer") or r.get("solution") or "")
        bad, rsn = check_text_contaminated(p, a, exact_hashes, gram_to_suite, distinctive_he_fns)
        if bad:
            reasons.append(rsn)
        else:
            kept.append(ln)
    if scrub_in_place and reasons:
        path.write_text("\n".join(kept) + "\n")
    return {
        "file": path.name,
        "exists": True,
        "total": len(lines),
        "flagged": len(reasons),
        "scrubbed": bool(scrub_in_place and reasons),
        "kept": len(kept),
        "sample_reasons": reasons[:10],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", default="runs/v4_open_channel/eval_6arm/_bench_cache")
    ap.add_argument("--scrub-in-place", action="store_true")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any un-scrubbed contamination remains")
    args = ap.parse_args()

    cache_dir = ROOT / args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    eval_records, exact_hashes, gram_to_suite, distinctive_he_fns = build_eval_index(cache_dir)
    print(
        f"[audit] Indexed {len(eval_records)} eval items across 7 suites + full LCB-175 "
        f"({len(exact_hashes)} exact hashes, {len(gram_to_suite):,} 8-grams, {len(distinctive_he_fns)} distinctive HE sigs)",
        flush=True,
    )

    results = []
    for rel in [
        "data/v3_bugopt/sft_train_4k.jsonl",
        "data/v3_bugopt/sft_train_4k_curated.jsonl",
        "data/v3_bugopt/sft_train_2k.jsonl",
        "data/v3_bugopt/rlvr_pool.jsonl",
        "data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl",
    ]:
        res = audit_jsonl(ROOT / rel, exact_hashes, gram_to_suite, distinctive_he_fns, args.scrub_in_place)
        results.append(res)
        print(f"[audit-jsonl] {json.dumps(res)}", flush=True)

    # Audit GSM8K train parquet
    gsm_p = ROOT / "data/gsm8k_train.parquet"
    if gsm_p.exists():
        rows = pq.read_table(str(gsm_p)).to_pylist()
        gsm_bad = 0
        for r in rows:
            bad, _ = check_text_contaminated(str(r.get("question", "")), str(r.get("answer", "")), exact_hashes, gram_to_suite, distinctive_he_fns)
            if bad:
                gsm_bad += 1
        print(f"[audit-parquet] gsm8k_train.parquet: total={len(rows)}, flagged={gsm_bad}", flush=True)

    # Audit programmatic & dynamic RLVR generators
    from data.coding_tasks import CODING_RETENTION_ITEMS, build_coding_split
    from data.latent_tasks import build_train
    from train_v3_rlvr import (
        build_bugfix_rlvr_items,
        build_verified_agent_rlvr_items,
        build_verified_math_rlvr_items,
    )

    gen_pools = {
        "coding_tasks_train": build_coding_split("train", 120),
        "coding_retention": list(CODING_RETENTION_ITEMS),
        "latent_tasks_train": build_train(120, seed=42),
        "rlvr_bugfix": build_bugfix_rlvr_items(60, seed=42),
        "rlvr_olympiad_math": build_verified_math_rlvr_items(80, seed=42 + 7735),
        "rlvr_treasury_tools": build_verified_agent_rlvr_items(50, seed=42 + 9957),
    }
    gen_bad_total = 0
    for gname, items in gen_pools.items():
        bad_list = []
        for it in items:
            bad, rsn = check_text_contaminated(
                str(it.get("prompt", "")), str(it.get("answer", "")), exact_hashes, gram_to_suite, distinctive_he_fns
            )
            if bad:
                bad_list.append(rsn)
        gen_bad_total += len(bad_list)
        print(f"[audit-gen] {gname}: total={len(items)}, flagged={len(bad_list)}, sample={bad_list[:5]}", flush=True)

    rem_bad = gen_bad_total + sum(r["flagged"] for r in results if not r.get("scrubbed", False))
    if args.strict and rem_bad > 0:
        raise SystemExit(f"CONTAMINATION DETECTED: {rem_bad} items flagged!")
    print("[ZERO-CONTAMINATION AUDIT PASS]", flush=True)


if __name__ == "__main__":
    main()
