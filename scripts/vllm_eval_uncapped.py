#!/usr/bin/env python3
"""Uncapped / External-Settings (64k & 80k = 81,920 tokens) vLLM CUDA Evaluator.

Supports two modes:
  1. `--mode stage1a-completion`:
     Re-runs ONLY the cap-truncated (`finish == "length"`) or missing items from
     our Stage 1A 24k evaluation (`aime_2025_official`, `livecodebench_v6_sub60`,
     `gpqa_diamond_sub60`), plus full `aime_2024_official` (`n=30`) under official
     Qwen3.8-27B Thinking parameters (`temp=1.0, top_p=0.95, top_k=20, effort=xhigh`,
     `max_tokens=81920`), plus `humaneval_plus_{direct,think}` with helper imports fixed.
     Merges completed `finish == "stop"` items from `--prev-dir` (`seed = 42 + i`)
     and slices `token_ids[:65536]` & `token_ids[:24576]` so a single 80k pass
     reports exact 24k, 64k (`65,536`), and 80k (`81,920`) pass@1!

  2. `--mode full-external`:
     Full un-subsampled end-of-v3 comparison of Stock `Qwen/Qwen3.8-27B` (`T=1`,
     unmodified) vs Looped v3 (`T=2` and `T=3`) at official external Qwen settings
     (`80k` cap, reporting both `64k` and `80k`) across:
       - AIME 2024 (`n=30`) & AIME 2025 (`n=30`) [with optional `--aime-trials 4` avg@4]
       - LiveCodeBench v6 FULL (`n=175`, 80k)
       - GPQA Diamond FULL (`n=198`, 80k)
       - MMLU-Pro (`n=500` stratified across 14 categories, 64k)
       - HumanEval+ (`n=164`, Think & Direct)
       - MBPP+ FULL (`n=378`, Think & Direct)
       - HumanEvalFix FULL (`n=164`, Think)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vllm_looped_qwen38"))

import pyarrow.parquet as pq
from scripts.vllm_eval_grid import (
    build_prompt_for,
    download_parquet_cached,
    grade_item_for,
    load_all_suites,
)


def load_suites_for_mode(mode: str, cache_dir: Path, cap_tokens: int = 81920, aime_trials: int = 1) -> Dict[str, dict]:
    if mode == "stage1a-completion":
        he_items = pq.read_table(str(ROOT / "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet")).to_pylist()
        lcb_all = [json.loads(l) for l in (ROOT / "data/public_benchmarks/test6.jsonl").read_text().splitlines() if l.strip()]
        rng = random.Random(42)
        by_diff: Dict[str, list] = {}
        for row in lcb_all:
            by_diff.setdefault(str(row.get("difficulty", "medium")).lower(), []).append(row)
        lcb_sub = []
        for _, rows in sorted(by_diff.items()):
            rows_c = list(rows)
            rng.shuffle(rows_c)
            take = max(1, round(60 * len(rows_c) / len(lcb_all)))
            lcb_sub.extend(rows_c[:take])
        lcb_sub = lcb_sub[:60]

        gpqa_all = [json.loads(l) for l in (ROOT / "data/public_benchmarks/gpqa_diamond.jsonl").read_text().splitlines() if l.strip()]
        rng_g = random.Random(42)
        gpqa_shuf = list(gpqa_all)
        rng_g.shuffle(gpqa_shuf)
        gpqa_sub = gpqa_shuf[:60]

        aime_all = pq.read_table(str(ROOT / "data/aime.parquet")).to_pylist()
        aime24 = [r for r in aime_all if "2024_AIME" in str(r.get("url", ""))] or aime_all[-30:]
        aime25 = [json.loads(l) for l in (ROOT / "data/public_benchmarks/aime_2025.jsonl").read_text().splitlines() if l.strip()]

        return {
            "humaneval_plus_direct": {
                "items": he_items, "thinking": False, "effort": None,
                "max_tokens": 1024, "temp": 0.0, "top_p": 1.0, "top_k": -1,
                "depths": (1, 2), "reuse_prev": False,
            },
            "humaneval_plus_think": {
                "items": he_items, "thinking": True, "effort": "medium",
                "max_tokens": 16384, "temp": 0.0, "top_p": 1.0, "top_k": -1,
                "depths": (1, 2), "reuse_prev": False,
            },
            "gpqa_diamond_sub60": {
                "items": gpqa_sub, "thinking": True, "effort": "xhigh",
                "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
                "depths": (1, 2), "reuse_prev": True,
            },
            "livecodebench_v6_sub60": {
                "items": lcb_sub, "thinking": True, "effort": "xhigh",
                "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
                "depths": (1, 2), "reuse_prev": True,
            },
            "aime_2025_official": {
                "items": aime25, "thinking": True, "effort": "xhigh",
                "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
                "depths": (1, 2, 3), "reuse_prev": True,
            },
            "aime_2024_official": {
                "items": aime24, "thinking": True, "effort": "xhigh",
                "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
                "depths": (1, 2, 3), "reuse_prev": False,
            },
        }

    if mode in ("full-external", "loopcd-sweep"):
        he_items = pq.read_table(str(ROOT / "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet")).to_pylist()
        mbpp_items = [json.loads(l) for l in (ROOT / "data/public_benchmarks/mbpp_plus.jsonl").read_text().split("\n") if l.strip()]
        lcb_all = [json.loads(l) for l in (ROOT / "data/public_benchmarks/test6.jsonl").read_text().split("\n") if l.strip()]
        aime_all = pq.read_table(str(ROOT / "data/aime.parquet")).to_pylist()
        aime24 = ([r for r in aime_all if "2024_AIME" in str(r.get("url", ""))] or aime_all[-30:]) * aime_trials
        aime25 = [json.loads(l) for l in (ROOT / "data/public_benchmarks/aime_2025.jsonl").read_text().split("\n") if l.strip()] * aime_trials
        gpqa_all = [json.loads(l) for l in (ROOT / "data/public_benchmarks/gpqa_diamond.jsonl").read_text().split("\n") if l.strip()]

        hefix_pq = download_parquet_cached(
            "https://huggingface.co/api/datasets/bigcode/humanevalpack/parquet/python/test/0.parquet",
            cache_dir / "humanevalpack_python_test.parquet",
        )
        hefix_items = pq.read_table(str(hefix_pq)).to_pylist()

        mmlu_pq = download_parquet_cached(
            "https://huggingface.co/api/datasets/TIGER-Lab/MMLU-Pro/parquet/default/test/0.parquet",
            cache_dir / "mmlu_pro_test.parquet",
        )
        mmlu_all = pq.read_table(str(mmlu_pq)).to_pylist()
        rng_m = random.Random(42)
        by_cat: Dict[str, list] = {}
        for r in mmlu_all:
            by_cat.setdefault(str(r.get("category", "other")), []).append(r)
        mmlu_500 = []
        for cat in sorted(by_cat):
            rc = list(by_cat[cat])
            rng_m.shuffle(rc)
            mmlu_500.extend(rc[:36])
        mmlu_500 = mmlu_500[:500]

        if mode == "loopcd-sweep":
            return {
                "humaneval_plus_direct": {
                    "items": he_items, "thinking": False, "effort": None,
                    "max_tokens": 2048, "temp": 0.0, "top_p": 1.0, "top_k": -1, "depths": (1, 2, 3, 4), "reuse_prev": False,
                },
                "humanevalfix_think": {
                    "items": hefix_items, "thinking": True, "effort": "xhigh",
                    "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3, 4), "reuse_prev": False,
                },
                "mmlu_pro_500": {
                    "items": mmlu_500[:150], "thinking": True, "effort": "xhigh",
                    "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3, 4), "reuse_prev": False,
                },
                "gpqa_diamond_full": {
                    "items": gpqa_all[:80], "thinking": True, "effort": "xhigh",
                    "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3, 4), "reuse_prev": False,
                },
                "livecodebench_v6_full": {
                    "items": lcb_all[:60], "thinking": True, "effort": "xhigh",
                    "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3, 4), "reuse_prev": False,
                },
                "aime_2024_official": {
                    "items": aime24, "thinking": True, "effort": "xhigh",
                    "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3, 4), "reuse_prev": False,
                },
                "aime_2025_official": {
                    "items": aime25, "thinking": True, "effort": "xhigh",
                    "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3, 4), "reuse_prev": False,
                },
            }

        return {
            "humaneval_plus_direct": {
                "items": he_items, "thinking": False, "effort": None,
                "max_tokens": 2048, "temp": 0.0, "top_p": 1.0, "top_k": -1, "depths": (1, 2, 3), "reuse_prev": False,
            },
            "mbpp_plus_direct": {
                "items": mbpp_items, "thinking": False, "effort": None,
                "max_tokens": 2048, "temp": 0.0, "top_p": 1.0, "top_k": -1, "depths": (1, 2, 3), "reuse_prev": False,
            },
            "humaneval_plus_think": {
                "items": he_items, "thinking": True, "effort": "xhigh",
                "max_tokens": 32768, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3), "reuse_prev": False,
            },
            "mbpp_plus_think": {
                "items": mbpp_items, "thinking": True, "effort": "xhigh",
                "max_tokens": 32768, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3), "reuse_prev": False,
            },
            "humanevalfix_think": {
                "items": hefix_items, "thinking": True, "effort": "xhigh",
                "max_tokens": 32768, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3), "reuse_prev": False,
            },
            "mmlu_pro_500": {
                "items": mmlu_500, "thinking": True, "effort": "xhigh",
                "max_tokens": 32768, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3), "reuse_prev": False,
            },
            "gpqa_diamond_full": {
                "items": gpqa_all, "thinking": True, "effort": "xhigh",
                "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3), "reuse_prev": False,
            },
            "livecodebench_v6_full": {
                "items": lcb_all, "thinking": True, "effort": "xhigh",
                "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3), "reuse_prev": False,
            },
            "aime_2024_official": {
                "items": aime24, "thinking": True, "effort": "xhigh",
                "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3), "reuse_prev": False,
            },
            "aime_2025_official": {
                "items": aime25, "thinking": True, "effort": "xhigh",
                "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20, "depths": (1, 2, 3), "reuse_prev": False,
            },
        }

    if mode == "gate0-deep":
        aime_all = pq.read_table(str(ROOT / "data/aime.parquet")).to_pylist()
        aime24 = [r for r in aime_all if "2024_AIME" in str(r.get("url", ""))] or aime_all[-30:]
        aime25 = [json.loads(l) for l in (ROOT / "data/public_benchmarks/aime_2025.jsonl").read_text().splitlines() if l.strip()]
        hefix_pq = download_parquet_cached(
            "https://huggingface.co/api/datasets/bigcode/humanevalpack/parquet/python/test/0.parquet",
            cache_dir / "humanevalpack_python_test.parquet",
        )
        hefix_items = pq.read_table(str(hefix_pq)).to_pylist()
        deep_depths = (1, 2, 3, 4, 5, 6)
        return {
            "humanevalfix_think": {
                "items": hefix_items, "thinking": True, "effort": "xhigh",
                "max_tokens": 32768, "temp": 1.0, "top_p": 0.95, "top_k": 20,
                "depths": deep_depths, "reuse_prev": False,
            },
            "aime_2024_official": {
                "items": aime24, "thinking": True, "effort": "xhigh",
                "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
                "depths": deep_depths, "reuse_prev": False,
            },
            "aime_2025_official": {
                "items": aime25, "thinking": True, "effort": "xhigh",
                "max_tokens": cap_tokens, "temp": 1.0, "top_p": 0.95, "top_k": 20,
                "depths": deep_depths, "reuse_prev": False,
            },
        }

    raise ValueError(f"Unknown mode: {mode}")


def load_cached_or_prev(
    out_dir: Path,
    prev_dir: Optional[Path],
    sname: str,
    T: int,
    *,
    reuse_prev_stops: bool,
    reuse_t1_completed: bool,
    tag: str = "",
) -> Dict[int, dict]:
    done: Dict[int, dict] = {}

    # 1. For unmodified Stock T=1, reuse already-completed 80k full suites (AIME 24/25, HE+)
    if T == 1 and reuse_t1_completed and prev_dir:
        p80 = prev_dir / f"{sname}_T1.jsonl"
        if p80.exists():
            lines = [json.loads(l) for l in p80.read_text().split("\n") if l.strip()]
            if any(r.get("summary") for r in lines) and any("passed_64k" in r for r in lines):
                for r in lines:
                    if not r.get("summary"):
                        done[int(r["i"])] = r

    # 2. For stage1a-completion, reuse deterministic 24k stop items
    if reuse_prev_stops and prev_dir:
        p = prev_dir / f"{sname}_T{T}.jsonl"
        if p.exists():
            for line in p.read_text().split("\n"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("summary"):
                    continue
                if r.get("finish") != "length":
                    idx = int(r["i"])
                    ok = bool(r["passed"])
                    ntok = int(r["tokens"])
                    done[idx] = {
                        "suite": sname,
                        "T": T,
                        "i": idx,
                        "passed_24k": ok,
                        "passed_64k": ok,
                        "passed": ok,
                        "tokens": ntok,
                        "finish_24k": "stop",
                        "finish_64k": "stop",
                        "finish": str(r.get("finish", "stop")),
                        "reused_24k_stop": True,
                    }

    # 3. Resume any crash-safe per-rollout streamed items from .stream.jsonl
    eff_tag = tag or f"T{T}"
    sp = out_dir / f"{sname}_{eff_tag}.stream.jsonl"
    if sp.exists():
        for line in sp.read_text().split("\n"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                if "i" in r and "passed_64k" in r:
                    done[int(r["i"])] = r
            except Exception:
                continue
    return done


def run_worker_depth(
    *,
    model_id: str,
    ckpt: str,
    T: int,
    mode: str,
    cap_tokens: int,
    aime_trials: int,
    out_dir: Path,
    prev_dir: Optional[Path],
    cache_dir: Path,
    hf_repo: str = "",
    hf_out_prefix: str = "v3_runs/vllm_eval_stage1a_80k",
    tag: str = "",
) -> None:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.plugins import load_general_plugins

    # Refresh prev_dir from HF right before running depth T in stage1a-completion mode
    if mode == "stage1a-completion" and prev_dir and hf_repo and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=hf_repo,
                allow_patterns=["v3_runs/vllm_eval_stage1a_600/*_T*.jsonl"],
                local_dir=str(prev_dir),
            )
            sub = prev_dir / "v3_runs/vllm_eval_stage1a_600"
            if sub.exists():
                for fp in sub.glob("*_T*.jsonl"):
                    fp.replace(prev_dir / fp.name)
        except Exception as exc:
            print(f"[prev-sync warn] {exc}", flush=True)

    load_general_plugins()
    archs = ModelRegistry.get_supported_archs()
    assert "LoopedQwen3_5ForCausalLM" in archs, f"Plugin missing: {list(archs)[:10]}"

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    max_model_len = max(cap_tokens + 4096, 32768 if cap_tokens <= 32768 else 69632)
    if vram_gb >= 130.0:
        if cap_tokens <= 32768:
            max_num_seqs = 32 if T >= 4 else (48 if T == 3 else 64)
        else:
            max_num_seqs = 24 if T >= 4 else (36 if T == 3 else 48)
        gpu_mem_util = 0.97
    elif vram_gb >= 90.0:
        # 94-96 GB GPUs (H100 NVL / RTX PRO 6000 Blackwell) have ~36 GiB (~400k-590k tok)
        # of pure BF16 KV cache after 55 GiB weights+CUDA graphs -> full 81,920 cap!
        max_num_seqs = 14 if T >= 4 else (20 if T == 3 else 24)
        gpu_mem_util = 0.97
    elif vram_gb >= 75.0:
        # 80 GB fallback: cap context to 67,584 and concurrency to 6
        max_model_len = min(max_model_len, 68608)
        cap_tokens = min(cap_tokens, 65536)
        max_num_seqs = 6
        gpu_mem_util = 0.94
    else:
        raise RuntimeError(f"Insufficient VRAM ({vram_gb:.1f} GB) for 64k/80k evaluation")

    print(
        f"[vLLM-80k T={T}] GPU VRAM={vram_gb:.1f} GB -> max_num_seqs={max_num_seqs}, "
        f"max_model_len={max_model_len}, cap_tokens={cap_tokens}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(model_id)
    # Note: for T=1 with unmodified stock baseline, LoopedQwen3_5ForCausalLM with T=1 is
    # mathematically & bit-for-bit identical to stock Qwen3_5ForCausalLM (verified 100% parity).
    hf_ov: Dict[str, Any] = {"architectures": ["LoopedQwen3_5ForCausalLM"]}
    if os.environ.get("VLLM_LOOPED_CD_OMEGA"):
        hf_ov["looped_qwen"] = {
            "num_passes": T,
            "loop_cd_omega": float(os.environ["VLLM_LOOPED_CD_OMEGA"]),
            "loop_cd_ref": os.environ.get("VLLM_LOOPED_CD_REF", "prev"),
            "loop_cd_rms_match": os.environ.get("VLLM_LOOPED_CD_RMS_MATCH", "1") not in ("0", "false", "False"),
        }
    llm_kwargs: Dict[str, Any] = dict(
        model=model_id,
        hf_overrides=hf_ov,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=bool(aime_trials > 1),
        additional_config={"gdn_prefill_backend": "triton"},
    )
    llm = LLM(**llm_kwargs)

    # 2-second smoke test
    p_smoke = tok.apply_chat_template(
        [{"role": "user", "content": "Write `def add(a, b): return a + b` in a python block."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    outs_s = llm.generate([p_smoke] * 4, SamplingParams(temperature=0.0, max_tokens=64))
    assert "def add" in outs_s[0].outputs[0].text, f"Smoke failed at T={T}"
    print(f"[smoke T={T}] OK: {outs_s[0].outputs[0].text[:60]!r}", flush=True)

    api = None
    if hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi()

    suites = load_suites_for_mode(mode, cache_dir, cap_tokens=cap_tokens, aime_trials=aime_trials)

    # Collect ALL pending prompts across all suites for depth T so vLLM continuous batching
    # overlaps long stragglers across AIME24, AIME25, LCB v6, and GPQA simultaneously!
    pending_jobs: List[Tuple[str, int, dict, dict, SamplingParams, str]] = []
    suite_reused: Dict[str, Dict[int, dict]] = {}
    active_suites: List[str] = []
    t1_reusable_suites = {"aime_2024_official", "aime_2025_official", "humaneval_plus_direct"}

    eff_tag = tag or f"T{T}"
    for sname, cfg in suites.items():
        if T not in cfg["depths"]:
            continue
        out_f = out_dir / f"{sname}_{eff_tag}.jsonl"
        if out_f.exists():
            existing = [json.loads(l) for l in out_f.read_text().split("\n") if l.strip()]
            if any(r.get("summary") for r in existing):
                print(f"[skip] {sname} {eff_tag} already completed in {out_f}!", flush=True)
                continue

        active_suites.append(sname)
        reused = load_cached_or_prev(
            out_dir,
            prev_dir,
            sname,
            T,
            reuse_prev_stops=bool(cfg.get("reuse_prev")),
            reuse_t1_completed=(T == 1 and aime_trials == 1 and sname in t1_reusable_suites),
            tag=eff_tag,
        )
        suite_reused[sname] = reused
        items = cfg["items"]
        thinking = cfg["thinking"]

        n_queued = 0
        for idx, it in enumerate(items):
            if idx in reused:
                continue
            up = build_prompt_for(sname, it)
            kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": thinking}
            if thinking and cfg["effort"]:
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
                sp_kw["seed"] = 42 + idx
            pending_jobs.append((sname, idx, it, cfg, SamplingParams(**sp_kw), p_str))
            n_queued += 1

        print(
            f"[queue T={T}] {sname}: total={len(items)}, reused_or_cached={len(reused)}, "
            f"to_generate_at_{cfg['max_tokens']}={n_queued}",
            flush=True,
        )

    def _grade_and_pack(sname: str, idx: int, it: dict, cfg: dict, out_obj) -> dict:
        gen = out_obj.outputs[0]
        tids = list(gen.token_ids)
        n_tok = len(tids)
        thinking = cfg["thinking"]
        raw_80k = gen.text
        full_80k = f"<think>\n{raw_80k}" if (thinking and not raw_80k.lstrip().startswith("<think>")) else raw_80k
        finish_80k = str(gen.finish_reason or "stop")
        pass_80k = bool(grade_item_for(sname, it, full_80k, thinking))

        if n_tok <= 65536:
            pass_64k = pass_80k
            finish_64k = finish_80k if n_tok < 65536 or finish_80k == "stop" else "length"
        else:
            txt_64k = tok.decode(tids[:65536], skip_special_tokens=True)
            full_64k = f"<think>\n{txt_64k}" if (thinking and not txt_64k.lstrip().startswith("<think>")) else txt_64k
            pass_64k = bool(grade_item_for(sname, it, full_64k, thinking))
            finish_64k = "length"

        if n_tok <= 24576:
            pass_24k = pass_80k
            finish_24k = finish_80k if n_tok < 24576 or finish_80k == "stop" else "length"
        else:
            txt_24k = tok.decode(tids[:24576], skip_special_tokens=True)
            full_24k = f"<think>\n{txt_24k}" if (thinking and not txt_24k.lstrip().startswith("<think>")) else txt_24k
            pass_24k = bool(grade_item_for(sname, it, full_24k, thinking))
            finish_24k = "length"

        tail_snip = raw_80k.rpartition("</think>")[2][-240:] if "</think>" in raw_80k else raw_80k[-240:]
        return {
            "suite": sname,
            "T": T,
            "i": idx,
            "passed_24k": pass_24k,
            "passed_64k": pass_64k,
            "passed": pass_80k,
            "tokens": n_tok,
            "finish_24k": finish_24k,
            "finish_64k": finish_64k,
            "finish": finish_80k,
            "reused_24k_stop": False,
            "tail": tail_snip,
        }

    gen_results: Dict[Tuple[str, int], dict] = {}
    dt_all = 0.0
    if pending_jobs:
        # Longest-Job-First + Sliding-Window Backfill:
        # 80k prompts enter at t=0; medium/short prompts continuously backfill freed KV slots
        # during the 80k straggler tail, while every finished rollout flushes immediately!
        pending_jobs.sort(key=lambda j: -int(j[4].max_tokens))
        print(
            f"\n>>> [vLLM-80k {eff_tag}] Streaming {len(pending_jobs)} sequences "
            f"(cap={cap_tokens}) across {len(active_suites)} suites with crash-safe .stream.jsonl cache ...",
            flush=True,
        )
        t0 = time.perf_counter()
        tot_gen_toks = 0

        stream_handles = {s: (out_dir / f"{s}_{eff_tag}.stream.jsonl").open("a") for s in active_suites}
        try:
            if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "add_request") and hasattr(llm.llm_engine, "step"):
                job_map: Dict[str, Tuple[str, int, dict, dict]] = {}
                max_in_flight = max(max_num_seqs + 4, int(max_num_seqs * 1.25))
                next_j = 0
                in_flight = 0
                done_cnt = 0

                while next_j < len(pending_jobs) or in_flight > 0:
                    while next_j < len(pending_jobs) and in_flight < max_in_flight:
                        sname, idx, it, cfg, sp_obj, p_str = pending_jobs[next_j]
                        req_id = f"{eff_tag}_{sname}_{idx}_{next_j}"
                        job_map[req_id] = (sname, idx, it, cfg)
                        llm.llm_engine.add_request(req_id, p_str, sp_obj)
                        next_j += 1
                        in_flight += 1

                    step_outs = llm.llm_engine.step()
                    for ro in step_outs:
                        if not ro.finished:
                            continue
                        in_flight -= 1
                        done_cnt += 1
                        sname, idx, it, cfg = job_map.pop(ro.request_id)
                        rec = _grade_and_pack(sname, idx, it, cfg, ro)
                        tot_gen_toks += rec["tokens"]
                        gen_results[(sname, idx)] = rec
                        fh = stream_handles[sname]
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()

                        if done_cnt % 25 == 0 or done_cnt == len(pending_jobs):
                            el = time.perf_counter() - t0
                            print(
                                f"  [stream {eff_tag}] {done_cnt}/{len(pending_jobs)} done "
                                f"(in_flight={in_flight}, {tot_gen_toks / max(1e-6, el):.1f} tok/s, {el:.0f}s)",
                                flush=True,
                            )
                            if api is not None and done_cnt % 50 == 0:
                                try:
                                    sp_path = out_dir / f"{sname}_{eff_tag}.stream.jsonl"
                                    api.upload_file(
                                        path_or_fileobj=str(sp_path),
                                        path_in_repo=f"{hf_out_prefix}/{sp_path.name}",
                                        repo_id=hf_repo,
                                    )
                                except Exception:
                                    pass
            else:
                outputs = llm.generate([j[5] for j in pending_jobs], [j[4] for j in pending_jobs])
                for (sname, idx, it, cfg, _, _), out in zip(pending_jobs, outputs):
                    rec = _grade_and_pack(sname, idx, it, cfg, out)
                    tot_gen_toks += rec["tokens"]
                    gen_results[(sname, idx)] = rec
                    stream_handles[sname].write(json.dumps(rec) + "\n")
                    stream_handles[sname].flush()
        finally:
            for fh in stream_handles.values():
                fh.close()

        dt_all = time.perf_counter() - t0
        print(
            f"<<< [vLLM-80k {eff_tag}] Finished {len(pending_jobs)} sequences ({tot_gen_toks} tokens) "
            f"in {dt_all:.1f}s ({tot_gen_toks / max(1e-6, dt_all):.1f} tok/s)!",
            flush=True,
        )

    for sname in active_suites:
        cfg = suites[sname]
        items = cfg["items"]
        reused = suite_reused[sname]
        rows = []
        for idx in range(len(items)):
            if idx in reused:
                rows.append(reused[idx])
            else:
                rows.append(gen_results[(sname, idx)])

        n_tot = len(rows)
        p24 = sum(r["passed_24k"] for r in rows)
        p64 = sum(r["passed_64k"] for r in rows)
        p80 = sum(r["passed"] for r in rows)
        c24 = sum(r["finish_24k"] == "length" for r in rows)
        c64 = sum(r["finish_64k"] == "length" for r in rows)
        c80 = sum(r["finish"] == "length" for r in rows)
        mean_tok = sum(r["tokens"] for r in rows) / max(1, n_tot)
        max_tok_seen = max((r["tokens"] for r in rows), default=0)

        summary = {
            "summary": True,
            "suite": sname,
            "T": T,
            "tag": eff_tag,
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
            "max_tokens_seen": max_tok_seen,
            "reused_stops": len(reused),
            "newly_generated": n_tot - len(reused),
            "combined_wall_sec": round(dt_all, 1),
        }
        out_f = out_dir / f"{sname}_{eff_tag}.jsonl"
        out_f.write_text("\n".join(json.dumps(r) for r in rows + [summary]) + "\n")
        print(
            f"[RESULT {eff_tag}] {sname}: 24k={p24}/{n_tot} ({100*p24/n_tot:.1f}%, {c24} caps) | "
            f"64k={p64}/{n_tot} ({100*p64/n_tot:.1f}%, {c64} caps) | "
            f"80k={p80}/{n_tot} ({100*p80/n_tot:.1f}%, {c80} caps) | mean_tok={mean_tok:.1f} (max={max_tok_seen})",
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


def aggregate_uncapped_scoreboard(out_dir: Path, out_name: str = "scoreboard_uncapped.json") -> dict:
    board: Dict[str, Any] = {}
    for p in sorted(out_dir.glob("*_T*.jsonl")):
        if p.name.endswith(".stream.jsonl"):
            continue
        lines = [json.loads(l) for l in p.read_text().split("\n") if l.strip()]
        sums = [r for r in lines if r.get("summary")]
        if not sums:
            continue
        s = sums[-1]
        sname = s["suite"]
        key_tag = str(s.get("tag") or s["T"])
        items = {int(r["i"]): r for r in lines if not r.get("summary")}
        entry = board.setdefault(sname, {"depths": {}, "items": {}})
        entry["depths"][key_tag] = s
        entry["items"][key_tag] = items

    report: Dict[str, Any] = {}
    for sname, data in board.items():
        rep_s: Dict[str, Any] = {"depths": data["depths"]}
        for cap_key, field in (("24k", "passed_24k"), ("64k", "passed_64k"), ("80k", "passed")):
            for base_k in ("1", "2", "3", "T1", "T2", "T3", "v3_T2", "v3_T3", "v31_T2", "v31_T3", "v31_T4"):
                if base_k not in data["items"]:
                    continue
                ib = data["items"][base_k]
                for d_str in sorted(data["items"]):
                    if d_str == base_k:
                        continue
                    id_map = data["items"][d_str]
                    common = sorted(set(ib) & set(id_map))
                    w = sum((not ib[k][field]) and id_map[k][field] for k in common)
                    l = sum(ib[k][field] and (not id_map[k][field]) for k in common)
                    rep_s[f"{d_str}_vs_{base_k}_{cap_key}"] = {"wins": w, "losses": l, "net": w - l}
        report[sname] = rep_s

    (out_dir / out_name).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--ckpt", default="", help="Adapter safetensors (optional for stock T=1)")
    ap.add_argument("--passes", default="2,3,1")
    ap.add_argument("--cd-specs", default="", help="Comma-sep LoopCD specs 'TAG:T:OMEGA:REF:RMS' (overrides --passes)")
    ap.add_argument("--mode", choices=["stage1a-completion", "full-external", "gate0-deep", "loopcd-sweep"], default="stage1a-completion")
    ap.add_argument("--cap-tokens", type=int, default=81920, help="Max new tokens (default 81920 = 80k)")
    ap.add_argument("--aime-trials", type=int, default=1)
    ap.add_argument("--clamp-pass-idx", default="", help="Optional VLLM_LOOPED_CLAMP_PASS_IDX (e.g. '2' for T=5,6 Gate 0)")
    ap.add_argument("--out-dir", default="runs/v3_bugopt/vllm_eval_stage1a_80k")
    ap.add_argument("--prev-dir", default="runs/v3_bugopt/vllm_eval_stage1a_600")
    ap.add_argument("--hf-repo", default="")
    ap.add_argument("--hf-out-prefix", default="v3_runs/vllm_eval_stage1a_80k")
    ap.add_argument("--worker-depth", type=int, default=0)
    ap.add_argument("--worker-tag", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_dir = Path(args.prev_dir).resolve() if args.prev_dir else None
    cache_dir = out_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_abs = str(Path(args.ckpt).resolve()) if args.ckpt else ""

    if args.worker_depth > 0:
        run_worker_depth(
            model_id=args.model,
            ckpt=ckpt_abs,
            T=args.worker_depth,
            mode=args.mode,
            cap_tokens=args.cap_tokens,
            aime_trials=args.aime_trials,
            out_dir=out_dir,
            prev_dir=prev_dir,
            cache_dir=cache_dir,
            hf_repo=args.hf_repo,
            hf_out_prefix=args.hf_out_prefix,
            tag=args.worker_tag,
        )
        return

    run_specs: List[Tuple[str, int, Optional[float], str, str]] = []
    if args.cd_specs.strip():
        for raw_sp in args.cd_specs.split(","):
            raw_sp = raw_sp.strip()
            if not raw_sp:
                continue
            parts = raw_sp.split(":")
            tag_s = parts[0]
            t_val = int(parts[1])
            om_val = float(parts[2])
            ref_val = parts[3] if len(parts) > 3 else "prev"
            rms_val = parts[4] if len(parts) > 4 else "1"
            run_specs.append((tag_s, t_val, om_val, ref_val, rms_val))
    else:
        for x in args.passes.split(","):
            if x.strip():
                t_val = int(x.strip())
                run_specs.append((f"T{t_val}", t_val, None, "prev", "1"))

    for tag_s, T, om_val, ref_val, rms_val in run_specs:
        env = os.environ.copy()
        env["VLLM_LOOPED_NUM_PASSES"] = str(T)
        env["VLLM_CACHE_ROOT"] = str(cache_dir / f"vllm_cache_{tag_s}")
        if om_val is not None:
            env["VLLM_LOOPED_CD_OMEGA"] = str(om_val)
            env["VLLM_LOOPED_CD_REF"] = ref_val
            env["VLLM_LOOPED_CD_RMS_MATCH"] = rms_val
        else:
            env.pop("VLLM_LOOPED_CD_OMEGA", None)
        if args.clamp_pass_idx:
            env["VLLM_LOOPED_CLAMP_PASS_IDX"] = str(args.clamp_pass_idx)
        if T > 1:
            assert ckpt_abs and Path(ckpt_abs).exists(), f"Missing --ckpt for T={T}: {ckpt_abs}"
            env["VLLM_LOOPED_CKPT"] = ckpt_abs
        else:
            env.pop("VLLM_LOOPED_CKPT", None)
            if ckpt_abs and Path(ckpt_abs).exists():
                env["VLLM_LOOPED_CKPT"] = ckpt_abs

        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--model", args.model,
            "--mode", args.mode,
            "--cap-tokens", str(args.cap_tokens),
            "--aime-trials", str(args.aime_trials),
            "--out-dir", str(out_dir),
            "--prev-dir", str(prev_dir) if prev_dir else "",
            "--hf-repo", args.hf_repo,
            "--hf-out-prefix", args.hf_out_prefix,
            "--worker-depth", str(T),
            "--worker-tag", tag_s,
        ]
        if ckpt_abs:
            cmd.extend(["--ckpt", ckpt_abs])

        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            raise SystemExit(f"Worker for {tag_s} (T={T}) exited with code {rc}")

    board = aggregate_uncapped_scoreboard(out_dir)
    print("\n================ UNCAPPED 64k / 80k PAIRED SCOREBOARD ================", flush=True)
    print(json.dumps(board, indent=2), flush=True)
    if args.hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        HfApi().upload_file(
            path_or_fileobj=str(out_dir / "scoreboard_uncapped.json"),
            path_in_repo=f"{args.hf_out_prefix}/scoreboard_uncapped.json",
            repo_id=args.hf_repo,
        )


if __name__ == "__main__":
    main()
