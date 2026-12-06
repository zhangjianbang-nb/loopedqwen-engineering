"""Complete Low-Bit Quantization & Bonsai Non-Looped vs. Looped + Memory/Speed Matrix.

Designed to auto-wait for `eval_hard18_and_bonsai.py` if it is currently running on the host,
then execute unattended with per-item JSONL resume to populate EVERY cell of the comparison:
  1. 14-point Apple Silicon Unified Memory (`ri_phys_footprint` & `ri_lifetime_max_phys_footprint`
     via `libSystem.proc_pid_rusage`, capturing Metal wired GPU buffers) + Prefill/Decode Speed
     matrix across `8-bit`, `4-bit`, `Mixed 4/6/8`, and `1.76-bit Ternary Bonsai 2.5 27B`
     (`T=1`, `T=2`, `T=3+LoopCD`, both with MTP and `--no-mtp`).
  2. Full Hard-18 `<think>` evaluations (accuracy, mean tokens, single-stream sec/question,
     3-worker wall sec/question, and total wall minutes) on the exact same M2 hardware for:
       * `uniform_4bit_T1_stock`  (15.2 GB 4-bit Non-Looped T=1)
       * `ref_8bit_T1_stock`      (29.0 GB 8-bit Non-Looped T=1 — higher-memory baseline)
       * `uniform_4bit_T2_looped` (15.2 GB 4-bit Looped T=2 — speed + accuracy sweet spot)
       * `ref_8bit_T3_loopcd`     (29.0 GB 8-bit Looped T=3 + LoopCD=0.15)
  3. Prints a unified apples-to-apples scoreboard across all 8 Non-Looped vs. Looped arms.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_LIBSYS = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


def get_macos_memory_gb(pid: int) -> dict[str, float]:
    """Return RSS, live Unified Memory (`phys_footprint`), and peak Unified Memory in GB."""
    buf = (ctypes.c_uint64 * 64)()
    rc = _LIBSYS.proc_pid_rusage(int(pid), 4, ctypes.byref(buf))
    if rc != 0:
        return {"rss_gb": 0.0, "phys_footprint_gb": 0.0, "peak_phys_footprint_gb": 0.0}
    gib = float(1024**3)
    return {
        "rss_gb": round(buf[8] / gib, 2),
        "phys_footprint_gb": round(buf[9] / gib, 2),
        "peak_phys_footprint_gb": round(buf[30] / gib, 2),
    }


def pack_disk_gb(pack_dir: Path) -> float:
    seen: set[Path] = set()
    total = 0
    for p in pack_dir.iterdir():
        if p.name.endswith(".safetensors"):
            rp = p.resolve()
            if rp not in seen and rp.is_file():
                seen.add(rp)
                total += rp.stat().st_size
    return round(total / (1024**3), 2)


def kv_and_gdn_budget(num_passes: int) -> dict[str, float]:
    gdn_slots = 18 + 12 * num_passes + 18
    attn_slots = 6 + 4 * num_passes + 6
    gdn_fixed_mb = round(gdn_slots * 1.5, 1)
    kv_bf16_mb_per_1k = round(attn_slots * 4.0, 1)
    kv_q8_mb_per_1k = round(attn_slots * 2.1, 1)
    return {
        "cache_slots": gdn_slots + attn_slots,
        "gdn_fixed_mb": gdn_fixed_mb,
        "kv_bf16_mb_per_1k_tok": kv_bf16_mb_per_1k,
        "kv_q8_mb_per_1k_tok": kv_q8_mb_per_1k,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--port", type=int, default=11234)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()

    # Wait with zero CPU/GPU impact if Phase 2 (`eval_hard18_and_bonsai.py`) is still active
    waited = False
    while True:
        r = subprocess.run(["pgrep", "-f", "eval_hard18_and_bonsai.py"], capture_output=True, text=True)
        if r.returncode != 0:
            break
        if not waited:
            print(f"[{time.strftime('%H:%M:%S')}] Waiting for eval_hard18_and_bonsai.py to finish...", flush=True)
            waited = True
        time.sleep(15.0)
    if waited:
        time.sleep(4.0)
        print(f"[{time.strftime('%H:%M:%S')}] eval_hard18_and_bonsai.py finished — starting follow-up suite!", flush=True)

    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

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
    from scripts.eval_public_mlx_serve import build_gpqa_prompt, grade_gpqa

    out_dir = root / "runs" / "mixed468_exp" / "hard18"
    out_dir.mkdir(parents=True, exist_ok=True)
    server_url = f"http://127.0.0.1:{args.port}"
    mlx_bin = root / "mlx-serve-bin" / "mlx-serve"
    exporter = root / "scripts" / "export_mlx_serve_pack.py"

    ckpt = root / "runs/v3_bugopt/v31_recovery/ckpt_200.safetensors"
    if not ckpt.is_file():
        ckpt = root / "runs/v31_recovery/ckpt_200.safetensors"
    mtp = root / "runs/v31_recovery/model-mtp-v3.safetensors"

    u4_base = root / "runs/mixed468_exp/pack_uniform_4bit"
    for cand in (
        root / "models/Qwen3.8-27B-4bit",
        Path.home() / ".mlx-serve/models/ddalcu/Qwen3.8-27B-MLX-Serve-4bit",
        root / "runs/mixed468_exp/pack_uniform_4bit",
    ):
        if cand.is_dir():
            u4_base = cand
            break
    ref8_base = root / "models/Qwen3.8-27B-8bit"
    bonsai_base = root / "runs/bonsai_exp/Ternary-Bonsai-2.5-27B-mlx-2bit"

    pack_specs = [
        ("u4_T1_mtp", u4_base, 1, 0.0, True),
        ("u4_T1_nomtp", u4_base, 1, 0.0, False),
        ("u4_T2_mtp", u4_base, 2, 0.0, True),
        ("u4_T3_nomtp", u4_base, 3, 0.15, False),
        ("r8_T1_mtp", ref8_base, 1, 0.0, True),
        ("b2_T1_nomtp", bonsai_base, 1, 0.0, False),
        ("b2_T2_nomtp", bonsai_base, 2, 0.0, False),
        ("b2_T3_nomtp", bonsai_base, 3, 0.15, False),
    ]
    built_packs: dict[str, Path] = {
        "r8_T3_mtp": root / "runs/mixed468_exp/pack_ref_8bit",
        "mx_T3_mtp": root / "runs/mixed468_exp/pack_mixed468_gauged",
        "u4_T3_mtp": root / "runs/mixed468_exp/pack_uniform_4bit",
        "b2_T1_mtp": root / "runs/bonsai_exp/pack_bonsai_T1_stock",
        "b2_T2_mtp": root / "runs/bonsai_exp/pack_bonsai_T2_looped",
        "b2_T3_mtp": root / "runs/bonsai_exp/pack_bonsai_T3_loopcd",
    }
    matrix_dir = out_dir / "matrix_packs"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    for tag, base_p, passes, omega, use_mtp in pack_specs:
        if not base_p.is_dir():
            continue
        dst = matrix_dir / f"pack_{tag}"
        cmd = [
            sys.executable,
            str(exporter),
            "--base-model",
            str(base_p),
            "--checkpoint",
            str(ckpt),
            "--num-passes",
            str(passes),
            "--loop-cd-omega",
            str(omega),
            "--out",
            str(dst),
        ]
        cmd.extend(["--mtp", str(mtp)] if use_mtp else ["--no-mtp"])
        subprocess.run(cmd, check=True)
        built_packs[tag] = dst

    def start_srv(pack_dir: Path, log_path: Path, max_conc: int = 1, extra_args: list[str] | None = None) -> subprocess.Popen:
        subprocess.run(["pkill", "-9", "-f", f"mlx-serve.*{args.port}"], check=False)
        time.sleep(1.5)
        env = dict(os.environ)
        env["DYLD_LIBRARY_PATH"] = str(root / "mlx-serve-bin")
        fh = log_path.open("w")
        cmd = [
            str(mlx_bin),
            "--model",
            str(pack_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--max-concurrent",
            str(max_conc),
            "--timeout",
            "28800",
        ]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        for _ in range(150):
            if proc.poll() is not None:
                raise RuntimeError(f"mlx-serve exited early on {pack_dir.name}:\n{log_path.read_text()[-2500:]}")
            try:
                urllib.request.urlopen(f"{server_url}/v1/models", timeout=2).read()
                return proc
            except Exception:
                time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for mlx-serve on {pack_dir.name}")

    def post_json(path: str, payload: dict, timeout: float = 2400.0) -> dict:
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{server_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

    tok = AutoTokenizer.from_pretrained(str(root / "models/Qwen3.8-27B-8bit"), local_files_only=True)

    lcb_all = [json.loads(l) for l in (root / "data/public_benchmarks/test6.jsonl").read_text().splitlines() if l.strip()]
    he_all = pq.read_table(str(root / "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet")).to_pylist()
    gpqa_all = [json.loads(l) for l in (root / "data/public_benchmarks/gpqa_diamond.jsonl").read_text().splitlines() if l.strip()]
    aime_all = [json.loads(l) for l in (root / "data/public_benchmarks/aime_2025.jsonl").read_text().splitlines() if l.strip()]

    questions: list[dict[str, Any]] = []
    for idx in (23, 25, 33, 35, 38, 39):
        r = lcb_all[idx]
        questions.append({"qid": f"LCB:{r.get('question_id', '')}:{r.get('difficulty', '')}", "suite": "LiveCodeBench v6 (Med/Hard)", "prompt": build_lcb_prompt(r), "item": r, "kind": "lcb", "max_tokens": 5120})
    for idx in (76, 95, 97, 101, 113, 132):
        r = he_all[idx]
        questions.append({"qid": f"HE+:{r['task_id']}", "suite": "HumanEval+ Hard (Think)", "prompt": build_he_prompt(r), "item": r, "kind": "he", "max_tokens": 4096})
    for idx in (1, 31, 64, 119):
        r = gpqa_all[idx]
        questions.append({"qid": f"GPQA:{idx}", "suite": "GPQA Diamond (Boundary)", "prompt": build_gpqa_prompt(r), "item": r, "kind": "gpqa", "max_tokens": 5120})
    for idx in (15, 20):
        r = aime_all[idx]
        questions.append({"qid": f"AIME25:{idx}", "suite": "AIME 2025", "prompt": build_aime_prompt(r), "item": r, "kind": "aime", "max_tokens": 6144})

    def grade_q(q: dict[str, Any], raw_text: str) -> bool:
        k = q["kind"]
        if k == "lcb":
            return grade_livecodebench(q["item"], extract_code(raw_text, True))
        if k == "he":
            return grade_humaneval_plus(q["item"], extract_code(raw_text, True))
        if k == "gpqa":
            return grade_gpqa(q["item"], raw_text)
        return grade_aime(q["item"], raw_text)

    # ---------------- STEP 1: 14-Row Unified Memory & Prefill/Decode Speed Matrix ----------------
    long_code_ctx = ("# Reference module context\n" + "\n".join(
        f"def helper_fn_{k}(arr: list[int]) -> int:\n    return sum((v * {k + 3}) ^ {k} for v in arr)\n"
        for k in range(95)
    ))
    prefill_prompt = tok.apply_chat_template(
        [{"role": "user", "content": long_code_ctx + "\nSummarize the time complexity of calling all helpers once in 2 sentences."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    direct_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Implement Dijkstra's shortest path algorithm and Kruskal's MST with Union-Find in Python with type annotations."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    think_prompt = tok.apply_chat_template(
        [{"role": "user", "content": questions[6]["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        reasoning_effort="xhigh",
    )

    matrix_order = [
        ("8-bit (29 GB)", "r8_T1_mtp", 1, True),
        ("8-bit (29 GB)", "r8_T3_mtp", 3, True),
        ("Mixed 4/6/8+Gauge (17.7 GB)", "mx_T3_mtp", 3, True),
        ("4-bit (15.2 GB)", "u4_T1_mtp", 1, True),
        ("4-bit (15.2 GB)", "u4_T2_mtp", 2, True),
        ("4-bit (15.2 GB)", "u4_T3_mtp", 3, True),
        ("4-bit (15.2 GB)", "u4_T1_nomtp", 1, False),
        ("4-bit (15.2 GB)", "u4_T3_nomtp", 3, False),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T1_mtp", 1, True),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T2_mtp", 2, True),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T3_mtp", 3, True),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T1_nomtp", 1, False),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T2_nomtp", 2, False),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T3_nomtp", 3, False),
    ]

    matrix_out_file = out_dir / "speed_memory_matrix.json"
    existing_rows: dict[str, dict] = {}
    if matrix_out_file.is_file():
        for r in json.loads(matrix_out_file.read_text()):
            existing_rows[r["tag"]] = r

    results_list: list[dict] = []
    print("\n================ STEP 1: UNIFIED MEMORY & SPEED MATRIX ================", flush=True)
    for label, tag, passes, has_mtp in matrix_order:
        if tag not in built_packs or not built_packs[tag].is_dir():
            continue
        if tag in existing_rows:
            results_list.append(existing_rows[tag])
            continue
        pdir = built_packs[tag]
        log_f = matrix_dir / f"srv_{tag}.log"
        extra = [] if has_mtp else ["--no-mtp"]
        proc = start_srv(pdir, log_f, max_conc=1, extra_args=extra)
        try:
            mid = json.loads(urllib.request.urlopen(f"{server_url}/v1/models").read())["data"][0]["id"]
            post_json("/v1/completions", {"model": mid, "prompt": "Hello", "max_tokens": 8, "temperature": 0.0})
            idle_mem = get_macos_memory_gb(proc.pid)

            r_pre = post_json("/v1/completions", {"model": mid, "prompt": prefill_prompt, "max_tokens": 8, "temperature": 0.0})
            pre_toks = int(r_pre["usage"]["prompt_tokens"])

            t0 = time.perf_counter()
            r_dir = post_json("/v1/completions", {"model": mid, "prompt": direct_prompt, "max_tokens": 320, "temperature": 0.0})
            dt_dir = time.perf_counter() - t0
            dir_toks = int(r_dir["usage"]["completion_tokens"])

            t1 = time.perf_counter()
            r_thk = post_json("/v1/completions", {"model": mid, "prompt": think_prompt, "max_tokens": 320, "temperature": 0.0})
            dt_thk = time.perf_counter() - t1
            thk_toks = int(r_thk["usage"]["completion_tokens"])

            active_mem = get_macos_memory_gb(proc.pid)
            srv_txt = log_f.read_text()
            pre_matches = re.findall(r"\[prefill:\s*([0-9.]+)\s*tok/s,\s*decode:\s*([0-9.]+)\s*tok/s\]", srv_txt)
            prefill_tps = float(pre_matches[1][0]) if len(pre_matches) >= 2 else 0.0
            mtp_matches = re.findall(r"avg_per_round=([0-9.]+)\s+per_draft_pct=([0-9.]+)%", srv_txt)
            mtp_accept_pct = float(mtp_matches[-1][1]) if mtp_matches else 0.0

            row = {
                "tag": tag,
                "quant_tier": label,
                "num_passes": passes,
                "mtp_enabled": has_mtp,
                "disk_weights_gb": pack_disk_gb(pdir),
                "idle_phys_gb": idle_mem["phys_footprint_gb"],
                "active_phys_gb": active_mem["phys_footprint_gb"],
                "peak_phys_gb": active_mem["peak_phys_footprint_gb"],
                "rss_gb": active_mem["rss_gb"],
                "prefill_prompt_tokens": pre_toks,
                "prefill_tok_per_s": round(prefill_tps, 1),
                "direct_decode_tok_per_s": round(dir_toks / max(1e-6, dt_dir), 2),
                "think_decode_tok_per_s": round(thk_toks / max(1e-6, dt_thk), 2),
                "mtp_per_draft_pct": mtp_accept_pct,
                **kv_and_gdn_budget(passes),
            }
            results_list.append(row)
            existing_rows[tag] = row
            matrix_out_file.write_text(json.dumps(results_list, indent=2) + "\n")
            print(
                f"  [MATRIX] {tag:14s} | disk={row['disk_weights_gb']:5.2f}G | "
                f"phys={row['active_phys_gb']:5.2f}G (peak {row['peak_phys_gb']:5.2f}G) | "
                f"prefill={row['prefill_tok_per_s']:5.1f} t/s | "
                f"decode(direct/think)={row['direct_decode_tok_per_s']:5.2f}/{row['think_decode_tok_per_s']:5.2f} t/s",
                flush=True,
            )
        finally:
            proc.kill()
            proc.wait()

    # ---------------- STEP 2: Full Hard-18 Non-Looped vs. Looped Arms ----------------
    def run_hard18_arm(arm_name: str, pack_tag: str) -> None:
        if pack_tag not in built_packs or not built_packs[pack_tag].is_dir():
            return
        arm_dir = out_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        res_f = arm_dir / "results_18q.json"
        jsonl_f = arm_dir / "items.jsonl"
        if res_f.is_file():
            c = json.loads(res_f.read_text())
            if len(c.get("items", [])) == len(questions):
                print(f"\n[resume] {arm_name} already completed ({sum(r['passed'] for r in c['items'])}/18).", flush=True)
                return

        done_map: dict[int, dict] = {}
        prev_sec = 0.0
        if jsonl_f.is_file():
            for l in jsonl_f.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    done_map[int(r["idx"])] = r
                    prev_sec += float(r.get("seconds", 0.0))

        print(f"\n==================== [{time.strftime('%H:%M:%S')}] ARM: {arm_name} (done={len(done_map)}/18) ====================", flush=True)
        proc = start_srv(built_packs[pack_tag], arm_dir / "server.log", max_conc=args.workers)
        try:
            mid = json.loads(urllib.request.urlopen(f"{server_url}/v1/models").read())["data"][0]["id"]
            # Single-stream <think> speed probe before 3-worker batch
            t_sp = time.perf_counter()
            r_sp = post_json("/v1/completions", {"model": mid, "prompt": think_prompt, "max_tokens": 256, "temperature": 0.0})
            sp_tps = round(int(r_sp["usage"]["completion_tokens"]) / max(1e-6, time.perf_counter() - t_sp), 2)
            todo = [(i, q) for i, q in enumerate(questions) if i not in done_map]

            def _ev(iq):
                idx, q = iq
                pstr = tok.apply_chat_template(
                    [{"role": "user", "content": q["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                    reasoning_effort="xhigh",
                )
                t0 = time.perf_counter()
                resp = post_json("/v1/completions", {"model": mid, "prompt": pstr, "max_tokens": q["max_tokens"], "temperature": 0.0})
                el = time.perf_counter() - t0
                ch = resp["choices"][0]
                ntoks = int((resp.get("usage") or {}).get("completion_tokens", 0))
                ok = grade_q(q, ch.get("text", ""))
                row = {
                    "idx": idx,
                    "qid": q["qid"],
                    "suite": q["suite"],
                    "passed": bool(ok),
                    "tokens": ntoks,
                    "finish": ch.get("finish_reason", ""),
                    "seconds": round(el, 2),
                }
                print(
                    f"  [{arm_name}] ({idx+1:2d}/18) {q['qid']:26s} -> {'PASS' if ok else 'FAIL'} "
                    f"({ntoks:4d} tok, {el:5.1f}s, finish={row['finish']})",
                    flush=True,
                )
                return row

            t_start = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for fut in concurrent.futures.as_completed([ex.submit(_ev, x) for x in todo]):
                    row = fut.result()
                    done_map[int(row["idx"])] = row
                    with jsonl_f.open("a") as fh:
                        fh.write(json.dumps(row) + "\n")

            items = [done_map[i] for i in sorted(done_map)]
            wall = (time.perf_counter() - t_start) + (prev_sec / max(1, args.workers) if prev_sec and todo else 0.0)
            mem = get_macos_memory_gb(proc.pid)
            tot_pass = sum(r["passed"] for r in items)
            tot_tok = sum(r["tokens"] for r in items)
            payload = {
                "speed": {"single_stream_tok_per_s": sp_tps, **mem},
                "memory": mem,
                "wall_sec": round(wall, 2),
                "items": items,
            }
            res_f.write_text(json.dumps(payload, indent=2) + "\n")
            print(
                f"  [{arm_name} SUMMARY] {tot_pass}/18 ({100*tot_pass/18:.1f}%) | "
                f"mean_tok={tot_tok/18:.0f} | 1stream={sp_tps:.2f} t/s | "
                f"mean_1stream_s={tot_tok/18/max(1e-6, sp_tps):.1f}s | wall={wall/60:.1f}m | "
                f"peak_phys={mem['peak_phys_footprint_gb']:.2f}G",
                flush=True,
            )
        finally:
            proc.kill()
            proc.wait()

    for arm_name, pack_tag in (
        ("uniform_4bit_T1_stock", "u4_T1_mtp"),
        ("ref_8bit_T1_stock", "r8_T1_mtp"),
        ("uniform_4bit_T2_looped", "u4_T2_mtp"),
        ("ref_8bit_T3_loopcd", "r8_T3_mtp"),
    ):
        run_hard18_arm(arm_name, pack_tag)

    # ---------------- STEP 3: Unified Apples-to-Apples Scoreboard ----------------
    scoreboard_arms = [
        ("8-bit Non-Looped (T=1)", "ref_8bit_T1_stock", "r8_T1_mtp", None),
        ("8-bit Looped (T=3+CD)", "ref_8bit_T3_loopcd", "r8_T3_mtp", None),
        ("Mixed 4/6/8+Gauge Looped (T=3+CD)", "mixed468_gauged", "mx_T3_mtp", None),
        ("4-bit Non-Looped (T=1)", "uniform_4bit_T1_stock", "u4_T1_mtp", "u4_T1_nomtp"),
        ("4-bit Looped (T=2)", "uniform_4bit_T2_looped", "u4_T2_mtp", None),
        ("4-bit Looped (T=3+CD)", "uniform_4bit", "u4_T3_mtp", "u4_T3_nomtp"),
        ("Bonsai 1.76-bit Non-Looped (T=1)", "bonsai_T1_stock", "b2_T1_mtp", "b2_T1_nomtp"),
        ("Bonsai 1.76-bit Looped (T=2)", "bonsai_T2_looped", "b2_T2_mtp", "b2_T2_nomtp"),
        ("Bonsai 1.76-bit Looped (T=3+CD)", "bonsai_T3_loopcd", "b2_T3_mtp", "b2_T3_nomtp"),
    ]
    final_rows: list[dict] = []
    print("\n================ MASTER NON-LOOPED vs LOOPED SCOREBOARD (M2 MACBOOK) ================", flush=True)
    for title, arm_dir_name, mtag, nomtp_tag in scoreboard_arms:
        rf = out_dir / arm_dir_name / "results_18q.json"
        if not rf.is_file():
            continue
        d = json.loads(rf.read_text())
        items = d.get("items", [])
        if len(items) != 18:
            continue
        mrow = existing_rows.get(mtag, {})
        nrow = existing_rows.get(nomtp_tag, {}) if nomtp_tag else {}
        passes_n = sum(1 for x in items if x["passed"])
        mean_tok = sum(x["tokens"] for x in items) / 18.0
        mean_3w_sec = sum(float(x.get("seconds", 0.0)) for x in items) / 18.0
        wall_min = float(d.get("wall_sec", 0.0)) / 60.0
        tps_1s = float(mrow.get("think_decode_tok_per_s") or (d.get("speed") or {}).get("single_stream_tok_per_s") or 0.0)
        est_1s_sec = mean_tok / tps_1s if tps_1s > 0 else 0.0
        peak_gb = float(mrow.get("peak_phys_gb") or (d.get("memory") or {}).get("peak_phys_footprint_gb") or 0.0)
        nomtp_gb = float(nrow.get("peak_phys_gb") or 0.0)
        entry = {
            "title": title,
            "arm": arm_dir_name,
            "score": f"{passes_n}/18",
            "pct": round(100.0 * passes_n / 18.0, 1),
            "mean_tokens": round(mean_tok, 0),
            "think_1stream_tok_s": round(tps_1s, 2),
            "est_1stream_sec_per_q": round(est_1s_sec, 1),
            "mean_3worker_sec_per_q": round(mean_3w_sec, 1),
            "total_3worker_wall_min": round(wall_min, 1),
            "peak_unified_ram_mtp_gb": round(peak_gb, 2),
            "peak_unified_ram_nomtp_gb": round(nomtp_gb, 2) if nomtp_gb else None,
        }
        final_rows.append(entry)
        print(
            f"  {title:34s} | RAM={peak_gb:5.2f}G"
            + (f" ({nomtp_gb:5.2f}G no-MTP)" if nomtp_gb else "                 ")
            + f" | Score={passes_n:2d}/18 ({entry['pct']:4.1f}%) | "
            f"MeanTok={mean_tok:5.0f} | {tps_1s:5.2f} t/s | "
            f"1-stream={est_1s_sec:5.1f}s/q | 3w-wall={wall_min:4.1f}m",
            flush=True,
        )
    (out_dir / "master_scoreboard.json").write_text(json.dumps(final_rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
