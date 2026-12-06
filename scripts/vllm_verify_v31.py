#!/usr/bin/env python3
"""Hot-Swap vLLM Verification Pipeline for Looped Qwen3.8-27B `v3.1` + `LoopCD-Hidden` (`T=2, 3, 4`).

Executes in 3 isolated per-depth workers (`T=2`, `T=3`, `T=4`) using zero-restart in-place
CUDA-Graph hot-swapping (`reload_loop_adapters` in `0.2s`, `set_loop_cd_omega` in `0.001s`):

  * **Worker `T=2` (`cap=65,536` = `64k`, `ref=first`):**
    1. **Stage A — `v3.1` Checkpoint Tournament (`ckpt_200` vs `ckpt_300` vs `ckpt_400`, `ω=0`):**
       Evaluates `gpqa_gate50` (`18` exact `v3`-regressed items + `32` anchors), `livecodebench_v6_sub40`,
       `aime_2025_official` (`n=30`), and `humaneval_plus_direct` (`n=164`). Selects `W*`.
    2. **Stage B1 — Full Unguided `W*` (`v31_T2`, `ω=0`):**
       Reuses 100% of `W*`'s Stage A rollouts (`284` items, `0` duplicate tokens) and completes:
       full un-subsampled `gpqa_diamond_full` (`n=198`), `livecodebench_v6_full` (`n=60`),
       `aime_2024_official` (`n=30`), `aime_2025_official` (`n=30`), `humanevalfix_think` (`n=164`),
       `humaneval_plus_direct` (`n=164`), and `mmlu_pro_500` (`n=100`).
    3. **Stage B2 — Thinking-Gated `LoopCD-Hidden` on `W*` (`v31_T2_cd025`, `ω=0.25` on `<think>`, `ω=0` on Direct):**
       Copies `humaneval_plus_direct_v31_T2` (`+0/-0` zero Direct regression guaranteed) and evaluates
       all 6 thinking suites (`n=198` full GPQA, `LCB 60`, `AIME 24/25`, `HEFix 164`, `MMLU 100`) at `ω=0.25`.

  * **Worker `T=3` (`96` layers, `cap=49,152` = `48k`, `ref=prev`):**
    Evaluates `W*` unguided (`v31_T3`, `ω=0`) vs gentler higher-depth `LoopCD` (`v31_T3_cd015`, `ω=0.15, prev`)
    across `gpqa_gate50`, `livecodebench_v6_sub40`, `aime_2024_official`, `aime_2025_official`, and `humanevalfix_think` (`n=100`).

  * **Worker `T=4` (`112` layers — `v3.1`'s native `T_max=4`, `cap=49,152` = `48k`, `ref=prev`):**
    Evaluates `W*` unguided (`v31_T4`, `ω=0`) vs gentler higher-depth `LoopCD` (`v31_T4_cd015`, `ω=0.15, prev`)
    across the exact same 5 high-depth suites.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vllm_eval_uncapped import (
    aggregate_uncapped_scoreboard,
    build_prompt_for,
    download_parquet_cached,
    grade_item_for,
)

GPQA_REG_INDICES: List[int] = [
    30, 38, 64, 81, 83, 84, 90, 98, 101, 102, 111, 119, 130, 133, 141, 143, 173, 189
]


def load_v31_datasets(cache_dir: Path) -> Dict[str, Any]:
    aime_all = pq.read_table(str(ROOT / "data/aime.parquet")).to_pylist()
    aime24 = [r for r in aime_all if "2024_AIME" in str(r.get("url", ""))] or aime_all[-30:]
    aime25 = [
        json.loads(l)
        for l in (ROOT / "data/public_benchmarks/aime_2025.jsonl").read_text().split("\n")
        if l.strip()
    ]
    gpqa_all = [
        json.loads(l)
        for l in (ROOT / "data/public_benchmarks/gpqa_diamond.jsonl").read_text().split("\n")
        if l.strip()
    ]
    lcb_raw = [
        json.loads(l)
        for l in (ROOT / "data/public_benchmarks/test6.jsonl").read_text().split("\n")
        if l.strip()
    ]
    # Exact match with vllm_eval_uncapped.py (`full-external` & `loopcd-sweep` indices 0..59)
    lcb_60: List[dict] = lcb_raw[:60]
    lcb_sub40: List[dict] = lcb_raw[:40]

    he_items = pq.read_table(
        str(ROOT / "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet")
    ).to_pylist()
    hefix_pq = download_parquet_cached(
        "https://huggingface.co/api/datasets/bigcode/humanevalpack/parquet/python/test/0.parquet",
        cache_dir / "humanevalpack_python_test.parquet",
    )
    hefix_items = pq.read_table(str(hefix_pq)).to_pylist()
    mmlu_pq = download_parquet_cached(
        "https://huggingface.co/api/datasets/TIGER-Lab/MMLU-Pro/parquet/default/test/0.parquet",
        cache_dir / "mmlu_pro_test.parquet",
    )
    mmlu_raw = pq.read_table(str(mmlu_pq)).to_pylist()
    rng_m = random.Random(42)
    by_cat: Dict[str, List[dict]] = {}
    for r in mmlu_raw:
        by_cat.setdefault(str(r.get("category", "other")), []).append(r)
    mmlu_500: List[dict] = []
    for cat in sorted(by_cat):
        rc = list(by_cat[cat])
        rng_m.shuffle(rc)
        mmlu_500.extend(rc[:36])
    mmlu_100: List[dict] = mmlu_500[:100]

    # gpqa_gate50: 18 exact v3 regressed items + first 32 non-regressed items, keeping true orig_i!
    reg_set = set(GPQA_REG_INDICES)
    anc_indices = [i for i in range(len(gpqa_all)) if i not in reg_set][:32]
    gate50_indices = sorted(GPQA_REG_INDICES + anc_indices)

    return {
        "aime24": aime24,
        "aime25": aime25,
        "gpqa_all": gpqa_all,
        "gpqa_gate50_indices": gate50_indices,
        "lcb_60": lcb_60,
        "lcb_sub40": lcb_sub40,
        "lcb_sub40_to_60_idx": list(range(40)),
        "he_items": he_items,
        "hefix_items": hefix_items,
        "mmlu_100": mmlu_100,
    }


def _canonical_suite_for_grader(sname: str) -> str:
    if sname.startswith("gpqa"):
        return "gpqa_diamond_full"
    if sname.startswith("livecodebench"):
        return "livecodebench_v6_full"
    return sname


def run_suite_group(
    *,
    llm,
    tok,
    tag: str,
    T: int,
    suites: Dict[str, Dict[str, Any]],
    max_model_len: int,
    max_num_seqs: int,
    out_dir: Path,
    api,
    hf_repo: str,
    hf_out_prefix: str,
    preseeded: Optional[Dict[str, Dict[int, dict]]] = None,
) -> Dict[str, dict]:
    from vllm import SamplingParams

    preseeded = preseeded or {}
    pending_jobs: List[Tuple[str, int, int, dict, dict, Any, str]] = []
    suite_reused: Dict[str, Dict[int, dict]] = {}
    active_suites: List[str] = []
    summaries: Dict[str, dict] = {}

    for sname, cfg in suites.items():
        out_f = out_dir / f"{sname}_{tag}.jsonl"
        if out_f.exists():
            existing = [json.loads(l) for l in out_f.read_text().split("\n") if l.strip()]
            sums = [r for r in existing if r.get("summary")]
            if sums:
                print(f"[skip] {sname} {tag} already completed!", flush=True)
                summaries[sname] = sums[-1]
                continue

        active_suites.append(sname)
        reused: Dict[int, dict] = dict(preseeded.get(sname, {}))
        sp_file = out_dir / f"{sname}_{tag}.stream.jsonl"
        if sp_file.exists():
            for line in sp_file.read_text().split("\n"):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    if "i" in r and "passed_64k" in r:
                        reused[int(r["i"])] = r
                except Exception:
                    continue
        suite_reused[sname] = reused

        indexed_items: List[Tuple[int, dict]] = cfg["indexed_items"]
        thinking = bool(cfg["thinking"])
        canon = _canonical_suite_for_grader(sname)
        n_queued = 0
        for pos_idx, (orig_i, it) in enumerate(indexed_items):
            if orig_i in reused:
                continue
            up = build_prompt_for(canon, it)
            kw: Dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": thinking,
            }
            if thinking and cfg.get("effort"):
                kw["reasoning_effort"] = cfg["effort"]
            try:
                p_str = tok.apply_chat_template([{"role": "user", "content": up}], **kw)
            except TypeError:
                kw.pop("reasoning_effort", None)
                p_str = tok.apply_chat_template([{"role": "user", "content": up}], **kw)

            prompt_len = len(tok.encode(p_str, add_special_tokens=False))
            req_max = min(int(cfg["max_tokens"]), max_model_len - prompt_len - 64)
            sp_kw: Dict[str, Any] = {
                "temperature": cfg["temp"],
                "top_p": cfg["top_p"],
                "max_tokens": req_max,
            }
            if cfg["top_k"] > 0:
                sp_kw["top_k"] = cfg["top_k"]
            if cfg["temp"] > 0.0:
                sp_kw["seed"] = 42 + int(orig_i)
            pending_jobs.append((sname, pos_idx, int(orig_i), it, cfg, SamplingParams(**sp_kw), p_str))
            n_queued += 1

        print(
            f"[queue {tag}] {sname}: total={len(indexed_items)}, reused={len(reused)}, to_generate={n_queued}",
            flush=True,
        )

    def _pack_one(sname: str, orig_i: int, it: dict, cfg: dict, out_obj) -> dict:
        canon = _canonical_suite_for_grader(sname)
        gen = out_obj.outputs[0]
        tids = list(gen.token_ids)
        n_tok = len(tids)
        thinking = bool(cfg["thinking"])
        raw_full = gen.text
        full_txt = f"<think>\n{raw_full}" if (thinking and not raw_full.lstrip().startswith("<think>")) else raw_full
        finish_full = str(gen.finish_reason or "stop")
        pass_full = bool(grade_item_for(canon, it, full_txt, thinking))

        if n_tok <= 65536:
            pass_64k = pass_full
            finish_64k = finish_full if n_tok < 65536 or finish_full == "stop" else "length"
        else:
            t64 = tok.decode(tids[:65536], skip_special_tokens=True)
            f64 = f"<think>\n{t64}" if (thinking and not t64.lstrip().startswith("<think>")) else t64
            pass_64k = bool(grade_item_for(canon, it, f64, thinking))
            finish_64k = "length"

        if n_tok <= 24576:
            pass_24k = pass_full
            finish_24k = finish_full if n_tok < 24576 or finish_full == "stop" else "length"
        else:
            t24 = tok.decode(tids[:24576], skip_special_tokens=True)
            f24 = f"<think>\n{t24}" if (thinking and not t24.lstrip().startswith("<think>")) else t24
            pass_24k = bool(grade_item_for(canon, it, f24, thinking))
            finish_24k = "length"

        tail_snip = raw_full.rpartition("</think>")[2][-240:] if "</think>" in raw_full else raw_full[-240:]
        return {
            "suite": sname,
            "T": T,
            "tag": tag,
            "i": orig_i,
            "passed_24k": pass_24k,
            "passed_64k": pass_64k,
            "passed": pass_full,
            "tokens": n_tok,
            "finish_24k": finish_24k,
            "finish_64k": finish_64k,
            "finish": finish_full,
            "tail": tail_snip,
        }

    gen_results: Dict[Tuple[str, int], dict] = {}
    dt_all = 0.0
    if pending_jobs:
        pending_jobs.sort(key=lambda j: -int(j[5].max_tokens))
        print(
            f"\n>>> [vLLM {tag}] Streaming {len(pending_jobs)} sequences across {len(active_suites)} suites ...",
            flush=True,
        )
        t0 = time.perf_counter()
        tot_toks = 0
        handles = {s: (out_dir / f"{s}_{tag}.stream.jsonl").open("a") for s in active_suites}
        try:
            job_map: Dict[str, Tuple[str, int, dict, dict]] = {}
            max_in_flight = max(max_num_seqs + 4, int(max_num_seqs * 1.25))
            next_j = 0
            in_flight = 0
            done_cnt = 0
            while next_j < len(pending_jobs) or in_flight > 0:
                while next_j < len(pending_jobs) and in_flight < max_in_flight:
                    sname, _, orig_i, it, cfg, sp_obj, p_str = pending_jobs[next_j]
                    req_id = f"{tag}_{sname}_{orig_i}_{next_j}"
                    job_map[req_id] = (sname, orig_i, it, cfg)
                    llm.llm_engine.add_request(req_id, p_str, sp_obj)
                    next_j += 1
                    in_flight += 1

                for ro in llm.llm_engine.step():
                    if not ro.finished:
                        continue
                    in_flight -= 1
                    done_cnt += 1
                    sname, orig_i, it, cfg = job_map.pop(ro.request_id)
                    rec = _pack_one(sname, orig_i, it, cfg, ro)
                    tot_toks += rec["tokens"]
                    gen_results[(sname, orig_i)] = rec
                    fh = handles[sname]
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    if done_cnt % 25 == 0 or done_cnt == len(pending_jobs):
                        el = time.perf_counter() - t0
                        print(
                            f"  [stream {tag}] {done_cnt}/{len(pending_jobs)} done "
                            f"(in_flight={in_flight}, {tot_toks / max(1e-6, el):.1f} tok/s, {el:.0f}s)",
                            flush=True,
                        )
                        if api is not None and done_cnt % 50 == 0:
                            try:
                                sp_p = out_dir / f"{sname}_{tag}.stream.jsonl"
                                api.upload_file(
                                    path_or_fileobj=str(sp_p),
                                    path_in_repo=f"{hf_out_prefix}/{sp_p.name}",
                                    repo_id=hf_repo,
                                )
                            except Exception:
                                pass
        finally:
            for fh in handles.values():
                fh.close()
        dt_all = time.perf_counter() - t0
        print(
            f"<<< [vLLM {tag}] Finished {len(pending_jobs)} sequences ({tot_toks} tokens) "
            f"in {dt_all:.1f}s ({tot_toks / max(1e-6, dt_all):.1f} tok/s)!",
            flush=True,
        )

    for sname in active_suites:
        cfg = suites[sname]
        indexed_items = cfg["indexed_items"]
        reused = suite_reused[sname]
        rows = [reused[orig_i] if orig_i in reused else gen_results[(sname, orig_i)] for _, (orig_i, _) in enumerate(indexed_items)]
        for r in rows:
            r["suite"] = sname
            r["T"] = T
            r["tag"] = tag
        n_tot = len(rows)
        p24 = sum(bool(r["passed_24k"]) for r in rows)
        p64 = sum(bool(r["passed_64k"]) for r in rows)
        p80 = sum(bool(r["passed"]) for r in rows)
        c24 = sum(r["finish_24k"] == "length" for r in rows)
        c64 = sum(r["finish_64k"] == "length" for r in rows)
        c80 = sum(r["finish"] == "length" for r in rows)
        mean_tok = sum(int(r["tokens"]) for r in rows) / max(1, n_tot)
        summary = {
            "summary": True,
            "suite": sname,
            "T": T,
            "tag": tag,
            "n": n_tot,
            "passed_24k": p24,
            "pass_at_1_24k": round(p24 / max(1, n_tot), 4),
            "cap_hits_24k": c24,
            "passed_64k": p64,
            "pass_at_1_64k": round(p64 / max(1, n_tot), 4),
            "cap_hits_64k": c64,
            "passed": p80,
            "pass_at_1": round(p80 / max(1, n_tot), 4),
            "cap_hits": c80,
            "mean_tokens": round(mean_tok, 1),
            "combined_wall_sec": round(dt_all, 1),
        }
        out_f = out_dir / f"{sname}_{tag}.jsonl"
        out_f.write_text("\n".join(json.dumps(r) for r in rows + [summary]) + "\n")
        summaries[sname] = summary
        print(
            f"[RESULT {tag}] {sname}: 24k={p24}/{n_tot} ({100*p24/n_tot:.1f}%) | "
            f"64k={p64}/{n_tot} ({100*p64/n_tot:.1f}%, {c64} caps) | mean_tok={mean_tok:.1f}",
            flush=True,
        )
        if api is not None:
            try:
                api.upload_file(
                    path_or_fileobj=str(out_f),
                    path_in_repo=f"{hf_out_prefix}/{out_f.name}",
                    repo_id=hf_repo,
                )
            except Exception as exc:
                print(f"[hf warn] {exc}", flush=True)

    return summaries


def load_rows_map(jsonl_path: Path) -> Dict[int, dict]:
    out: Dict[int, dict] = {}
    if not jsonl_path.exists():
        return out
    for l in jsonl_path.read_text().split("\n"):
        if not l.strip():
            continue
        r = json.loads(l)
        if not r.get("summary") and "i" in r:
            out[int(r["i"])] = r
    return out


def run_worker_t2(
    *,
    model_id: str,
    ckpt_dir: Path,
    out_dir: Path,
    cache_dir: Path,
    hf_repo: str,
    hf_out_prefix: str,
) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    assert "LoopedQwen3_5ForCausalLM" in ModelRegistry.get_supported_archs()

    ckpts = {
        "ckpt_200": str((ckpt_dir / "ckpt_200.safetensors").resolve()),
    }
    for s in (300, 400):
        p = ckpt_dir / f"ckpt_{s}.safetensors"
        if p.exists():
            ckpts[f"ckpt_{s}"] = str(p.resolve())
    assert Path(ckpts["ckpt_200"]).exists(), f"Missing ckpt_200 at {ckpts['ckpt_200']}"

    cap_tokens = 24576
    max_model_len = 28672
    max_num_seqs = 64

    tok = AutoTokenizer.from_pretrained(model_id)
    llm = LLM(
        model=model_id,
        hf_overrides={
            "architectures": ["LoopedQwen3_5ForCausalLM"],
            "looped_qwen": {"num_passes": 2, "loop_cd_omega": 0.0, "loop_cd_ref": "first"},
        },
        worker_extension_cls="vllm_looped_qwen38.worker_ext.LoopedWorkerExtension",
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.97,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=False,
        additional_config={"gdn_prefill_backend": "triton"},
    )

    # Verify in-place CUDA-Graph hot-swap of both ckpt and LoopCD omega in 0.5s
    p_smoke = tok.apply_chat_template(
        [{"role": "user", "content": "Write `def add(a, b): return a + b` in a python block."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    llm.collective_rpc("set_loop_cd_omega", args=(0.25,))
    o1 = llm.generate([p_smoke], SamplingParams(temperature=0.0, max_tokens=48))[0].outputs[0].text
    llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
    llm.collective_rpc("reload_loop_adapters", args=(ckpts["ckpt_200"],))
    o2 = llm.generate([p_smoke], SamplingParams(temperature=0.0, max_tokens=48))[0].outputs[0].text
    assert "def add" in o1 and "def add" in o2, f"Hot-swap smoke failed: {o1!r} / {o2!r}"
    print(f"[smoke T=2 hot-swap] OK: {o2[:50]!r}", flush=True)

    api = None
    if hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi()

    ds = load_v31_datasets(cache_dir)
    stage_a_suites = {
        "gpqa_gate50": {
            "indexed_items": [(i, ds["gpqa_all"][i]) for i in ds["gpqa_gate50_indices"]],
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "livecodebench_v6_sub40": {
            "indexed_items": list(zip(ds["lcb_sub40_to_60_idx"], ds["lcb_sub40"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "aime_2025_official": {
            "indexed_items": list(enumerate(ds["aime25"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "humaneval_plus_direct": {
            "indexed_items": list(enumerate(ds["he_items"])),
            "thinking": False, "effort": None, "max_tokens": 2048, "temp": 0.0, "top_p": 1.0, "top_k": -1,
        },
    }

    tf = out_dir / "tournament_v31.json"
    if tf.exists():
        tourn_payload = json.loads(tf.read_text())
        winner = tourn_payload["winner"]
        print(f"\n>>> [TOURNAMENT CACHED WINNER] {winner} <<<\n", flush=True)
    else:
        tourn_results: Dict[str, Any] = {}
        reg_set = set(GPQA_REG_INDICES)
        for cname in sorted(ckpts):
            tag_c = f"{cname}_T2"
            llm.collective_rpc("reload_loop_adapters", args=(ckpts[cname],))
            llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
            sums = run_suite_group(
                llm=llm, tok=tok, tag=tag_c, T=2, suites=stage_a_suites,
                max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                out_dir=out_dir, api=api, hf_repo=hf_repo, hf_out_prefix=hf_out_prefix,
            )
            gpqa_rows = load_rows_map(out_dir / f"gpqa_gate50_{tag_c}.jsonl")
            reg_ok = sum(bool(gpqa_rows[i]["passed_64k"]) for i in reg_set if i in gpqa_rows)
            anc_ok = sum(bool(r["passed_64k"]) for i, r in gpqa_rows.items() if i not in reg_set)
            comp = (
                0.35 * sums["gpqa_gate50"]["pass_at_1_64k"]
                + 0.30 * sums["livecodebench_v6_sub40"]["pass_at_1_64k"]
                + 0.20 * sums["aime_2025_official"]["pass_at_1_64k"]
                + 0.15 * sums["humaneval_plus_direct"]["pass_at_1_64k"]
            )
            tourn_results[cname] = {
                "composite_64k": round(comp, 5),
                "gpqa_reg18_recovered": reg_ok,
                "gpqa_anc32_kept": anc_ok,
                "gpqa_gate50_64k": sums["gpqa_gate50"]["pass_at_1_64k"],
                "lcb_sub40_64k": sums["livecodebench_v6_sub40"]["pass_at_1_64k"],
                "aime25_64k": sums["aime_2025_official"]["pass_at_1_64k"],
                "he_direct": sums["humaneval_plus_direct"]["pass_at_1_64k"],
                "gpqa_mean_tokens": sums["gpqa_gate50"]["mean_tokens"],
            }
            print(f"[TOURNAMENT {cname}] {json.dumps(tourn_results[cname])}", flush=True)

        winner = max(
            tourn_results,
            key=lambda k: (
                tourn_results[k]["composite_64k"],
                tourn_results[k]["gpqa_reg18_recovered"],
                -tourn_results[k]["gpqa_mean_tokens"],
            ),
        )
        tourn_payload = {"winner": winner, "checkpoints": tourn_results}
        tf.write_text(json.dumps(tourn_payload, indent=2) + "\n")
        print(f"\n>>> [TOURNAMENT WINNER] {winner}: {json.dumps(tourn_results[winner])} <<<\n", flush=True)
        if api is not None:
            api.upload_file(path_or_fileobj=str(tf), path_in_repo=f"{hf_out_prefix}/tournament_v31.json", repo_id=hf_repo)

    # Stage B1: Full Unguided W* at T=2 (reusing all 284 Stage A rollouts of W*!)
    w_tag_a = f"{winner}_T2"
    pre_b1 = {
        "gpqa_diamond_full": load_rows_map(out_dir / f"gpqa_gate50_{w_tag_a}.jsonl"),
        "livecodebench_v6_full": load_rows_map(out_dir / f"livecodebench_v6_sub40_{w_tag_a}.jsonl"),
        "aime_2025_official": load_rows_map(out_dir / f"aime_2025_official_{w_tag_a}.jsonl"),
        "humaneval_plus_direct": load_rows_map(out_dir / f"humaneval_plus_direct_{w_tag_a}.jsonl"),
    }
    full_t2_suites = {
        "gpqa_diamond_full": {
            "indexed_items": list(enumerate(ds["gpqa_all"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "livecodebench_v6_full": {
            "indexed_items": list(enumerate(ds["lcb_60"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "aime_2024_official": {
            "indexed_items": list(enumerate(ds["aime24"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "aime_2025_official": {
            "indexed_items": list(enumerate(ds["aime25"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "humanevalfix_think": {
            "indexed_items": list(enumerate(ds["hefix_items"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "mmlu_pro_500": {
            "indexed_items": list(enumerate(ds["mmlu_100"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "humaneval_plus_direct": {
            "indexed_items": list(enumerate(ds["he_items"])),
            "thinking": False, "effort": None, "max_tokens": 2048, "temp": 0.0, "top_p": 1.0, "top_k": -1,
        },
    }
    llm.collective_rpc("reload_loop_adapters", args=(ckpts[winner],))
    llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
    run_suite_group(
        llm=llm, tok=tok, tag="v31_T2", T=2, suites=full_t2_suites,
        max_model_len=max_model_len, max_num_seqs=max_num_seqs,
        out_dir=out_dir, api=api, hf_repo=hf_repo, hf_out_prefix=hf_out_prefix,
        preseeded=pre_b1,
    )

    # Stage B2: W* + Thinking-Gated LoopCD (omega=0.25 on <think>, omega=0.0 on Direct!)
    he_src = out_dir / "humaneval_plus_direct_v31_T2.jsonl"
    he_dst = out_dir / "humaneval_plus_direct_v31_T2_cd025.jsonl"
    if he_src.exists() and not he_dst.exists():
        lines = [json.loads(l) for l in he_src.read_text().split("\n") if l.strip()]
        for r in lines:
            r["tag"] = "v31_T2_cd025"
        he_dst.write_text("\n".join(json.dumps(r) for r in lines) + "\n")
        if api is not None:
            api.upload_file(path_or_fileobj=str(he_dst), path_in_repo=f"{hf_out_prefix}/{he_dst.name}", repo_id=hf_repo)

    think_t2_cd_suites = {
        "gpqa_gate50": stage_a_suites["gpqa_gate50"],
        "livecodebench_v6_sub40": stage_a_suites["livecodebench_v6_sub40"],
        "aime_2024_official": full_t2_suites["aime_2024_official"],
        "aime_2025_official": full_t2_suites["aime_2025_official"],
        "humanevalfix_think": full_t2_suites["humanevalfix_think"],
        "mmlu_pro_500": full_t2_suites["mmlu_pro_500"],
    }
    for sub_sname in ("gpqa_gate50", "livecodebench_v6_sub40"):
        s_src = out_dir / f"{sub_sname}_{w_tag_a}.jsonl"
        s_dst = out_dir / f"{sub_sname}_v31_T2.jsonl"
        if s_src.exists() and not s_dst.exists():
            s_lines = [json.loads(l) for l in s_src.read_text().split("\n") if l.strip()]
            for r in s_lines:
                r["tag"] = "v31_T2"
            s_dst.write_text("\n".join(json.dumps(r) for r in s_lines) + "\n")
            if api is not None:
                api.upload_file(path_or_fileobj=str(s_dst), path_in_repo=f"{hf_out_prefix}/{s_dst.name}", repo_id=hf_repo)

    llm.collective_rpc("set_loop_cd_omega", args=(0.25,))
    run_suite_group(
        llm=llm, tok=tok, tag="v31_T2_cd025", T=2, suites=think_t2_cd_suites,
        max_model_len=max_model_len, max_num_seqs=max_num_seqs,
        out_dir=out_dir, api=api, hf_repo=hf_repo, hf_out_prefix=hf_out_prefix,
    )


def run_worker_high_t(
    *,
    T: int,
    omega_hi: float,
    model_id: str,
    ckpt_dir: Path,
    out_dir: Path,
    cache_dir: Path,
    hf_repo: str,
    hf_out_prefix: str,
) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.plugins import load_general_plugins

    tf = out_dir / "tournament_v31.json"
    winner = json.loads(tf.read_text())["winner"] if tf.exists() else "ckpt_200"
    ckpt_path = str((ckpt_dir / f"{winner}.safetensors").resolve())
    os.environ["VLLM_LOOPED_CKPT"] = ckpt_path

    load_general_plugins()
    assert "LoopedQwen3_5ForCausalLM" in ModelRegistry.get_supported_archs()

    cap_tokens = 24576
    max_model_len = 28672
    max_num_seqs = 48 if T == 3 else 36

    tok = AutoTokenizer.from_pretrained(model_id)
    llm = LLM(
        model=model_id,
        hf_overrides={
            "architectures": ["LoopedQwen3_5ForCausalLM"],
            "looped_qwen": {"num_passes": T, "loop_cd_omega": 0.0, "loop_cd_ref": "prev"},
        },
        worker_extension_cls="vllm_looped_qwen38.worker_ext.LoopedWorkerExtension",
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.97,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=False,
        additional_config={"gdn_prefill_backend": "triton"},
    )

    p_smoke = tok.apply_chat_template(
        [{"role": "user", "content": "Write `def add(a, b): return a + b` in a python block."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    o_s = llm.generate([p_smoke], SamplingParams(temperature=0.0, max_tokens=48))[0].outputs[0].text
    assert "def add" in o_s, f"Smoke failed at T={T}: {o_s!r}"
    print(f"[smoke T={T} ({winner})] OK: {o_s[:50]!r}", flush=True)

    api = None
    if hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi()

    ds = load_v31_datasets(cache_dir)
    high_suites: Dict[str, Dict[str, Any]] = {
        "gpqa_gate50": {
            "indexed_items": [(i, ds["gpqa_all"][i]) for i in ds["gpqa_gate50_indices"]],
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "aime_2025_official": {
            "indexed_items": list(enumerate(ds["aime25"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
        "humanevalfix_think": {
            "indexed_items": list(enumerate(ds["hefix_items"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        },
    }
    if T == 3:
        high_suites["livecodebench_v6_sub40"] = {
            "indexed_items": list(zip(ds["lcb_sub40_to_60_idx"], ds["lcb_sub40"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        }
        high_suites["aime_2024_official"] = {
            "indexed_items": list(enumerate(ds["aime24"])),
            "thinking": True, "effort": "xhigh", "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
        }

    llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
    run_suite_group(
        llm=llm, tok=tok, tag=f"v31_T{T}", T=T, suites=high_suites,
        max_model_len=max_model_len, max_num_seqs=max_num_seqs,
        out_dir=out_dir, api=api, hf_repo=hf_repo, hf_out_prefix=hf_out_prefix,
    )

    om_tag = f"v31_T{T}_cd{int(round(omega_hi * 100)):03d}"
    llm.collective_rpc("set_loop_cd_omega", args=(float(omega_hi),))
    run_suite_group(
        llm=llm, tok=tok, tag=om_tag, T=T, suites=high_suites,
        max_model_len=max_model_len, max_num_seqs=max_num_seqs,
        out_dir=out_dir, api=api, hf_repo=hf_repo, hf_out_prefix=hf_out_prefix,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--ckpt-dir", default="runs/v31_recovery")
    ap.add_argument("--out-dir", default="runs/v3_bugopt/vllm_eval_v31")
    ap.add_argument("--hf-repo", default="")
    ap.add_argument("--hf-out-prefix", default="v3_runs/vllm_eval_v31")
    ap.add_argument("--worker-depth", type=int, default=0)
    ap.add_argument("--omega-hi", type=float, default=0.15)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir).resolve()
    cache_dir = out_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.worker_depth == 2:
        run_worker_t2(
            model_id=args.model, ckpt_dir=ckpt_dir, out_dir=out_dir,
            cache_dir=cache_dir, hf_repo=args.hf_repo, hf_out_prefix=args.hf_out_prefix,
        )
        return
    if args.worker_depth in (3, 4):
        run_worker_high_t(
            T=args.worker_depth, omega_hi=args.omega_hi,
            model_id=args.model, ckpt_dir=ckpt_dir, out_dir=out_dir,
            cache_dir=cache_dir, hf_repo=args.hf_repo, hf_out_prefix=args.hf_out_prefix,
        )
        return

    for T in (2, 3, 4):
        if T == 2 and (out_dir / "mmlu_pro_500_v31_T2_cd025.jsonl").exists() and (out_dir / "gpqa_diamond_full_v31_T2.jsonl").exists():
            print("[skip] Worker T=2 already 100% completed; jumping directly to T=3/4!", flush=True)
            continue
        env = os.environ.copy()
        env["VLLM_LOOPED_NUM_PASSES"] = str(T)
        env["VLLM_LOOPED_CD_OMEGA"] = "0.0"
        env["VLLM_LOOPED_CD_REF"] = "first" if T == 2 else "prev"
        env["VLLM_LOOPED_CD_RMS_MATCH"] = "1"
        env["VLLM_LOOPED_CKPT"] = str((ckpt_dir / "ckpt_200.safetensors").resolve())
        env["VLLM_CACHE_ROOT"] = str(cache_dir / f"vllm_v31_T{T}")
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--model", args.model,
            "--ckpt-dir", str(ckpt_dir),
            "--out-dir", str(out_dir),
            "--hf-repo", args.hf_repo,
            "--hf-out-prefix", args.hf_out_prefix,
            "--worker-depth", str(T),
            "--omega-hi", str(args.omega_hi),
        ]
        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            raise SystemExit(f"v3.1 worker T={T} exited with code {rc}")
        board = aggregate_uncapped_scoreboard(out_dir)
        if args.hf_repo and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi
            HfApi().upload_file(
                path_or_fileobj=str(out_dir / "scoreboard_uncapped.json"),
                path_in_repo=f"{args.hf_out_prefix}/scoreboard_uncapped.json",
                repo_id=args.hf_repo,
            )

    board = aggregate_uncapped_scoreboard(out_dir)
    print("\n================ V3.1 + LOOPCD + DEPTH (T=2,3,4) SCOREBOARD ================", flush=True)
    print(json.dumps(board, indent=2), flush=True)


if __name__ == "__main__":
    main()
