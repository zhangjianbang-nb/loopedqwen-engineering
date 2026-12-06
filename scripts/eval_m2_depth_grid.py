"""Overnight M2 Depth x LoopCD Grid Filler (`T=2+LoopCD`, `T=4`, `T=4+LoopCD` across Bonsai, 4-bit, 8-bit).

Auto-waits at 0% CPU/GPU for `eval_lowbit_loop_post.py` (`task-4233`) to finish, then populates
all remaining cells of the complete 3-quant x 6-depth grid on identical M2 Max hardware (`Hard-18`,
`workers=3`, per-item JSONL checkpointing, exact macOS `ri_phys_footprint` Unified Memory & timing):
  * Bonsai 1.76-bit: `T=2+CD (w=0.25, first)`, `T=4 (w=0)`, `T=4+CD (w=0.15, prev)`
  * 4-bit:           `T=2+CD (w=0.25, first)`, `T=4 (w=0)`, `T=4+CD (w=0.15, prev)`
  * 8-bit:           `T=2 (w=0)`, `T=2+CD (w=0.25, first)`, `T=4 (w=0)`, `T=4+CD (w=0.15, prev)`

At completion, prints the entire 18-cell (`3 quants x 6 depths`) Master Grid Scoreboard with
Unified Memory, Accuracy, Mean Tokens, Single-Stream tok/s, Single-Stream Sec/Q, and 3-Worker Wall.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_LIBSYS = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


def get_macos_memory_gb(pid: int) -> dict[str, float]:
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--port", type=int, default=11234)
    args = ap.parse_args()
    root = Path(args.root).resolve()

    # Wait cleanly at 0% CPU/GPU while eval_lowbit_loop_post.py finishes
    waited = False
    while True:
        r = subprocess.run(["pgrep", "-f", "eval_lowbit_loop_post.py"], capture_output=True, text=True)
        if r.returncode != 0:
            break
        if not waited:
            print(f"[{time.strftime('%H:%M:%S')}] Waiting for eval_lowbit_loop_post.py to finish...", flush=True)
            waited = True
        time.sleep(15.0)
    if waited:
        time.sleep(4.0)
        print(f"[{time.strftime('%H:%M:%S')}] eval_lowbit_loop_post.py finished — starting T=2+CD / T=4 / T=4+CD grid!", flush=True)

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
    grid_packs = out_dir / "grid_packs"
    grid_packs.mkdir(parents=True, exist_ok=True)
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

    # (arm_name, base_dir, passes, omega, cd_ref)
    grid_specs = [
        ("bonsai_T2_loopcd", bonsai_base, 2, 0.25, "first"),
        ("bonsai_T4_looped", bonsai_base, 4, 0.0, "prev"),
        ("bonsai_T4_loopcd", bonsai_base, 4, 0.15, "prev"),
        ("uniform_4bit_T2_loopcd", u4_base, 2, 0.25, "first"),
        ("uniform_4bit_T4_looped", u4_base, 4, 0.0, "prev"),
        ("uniform_4bit_T4_loopcd", u4_base, 4, 0.15, "prev"),
        ("ref_8bit_T2_looped", ref8_base, 2, 0.0, "prev"),
        ("ref_8bit_T2_loopcd", ref8_base, 2, 0.25, "first"),
        ("ref_8bit_T4_looped", ref8_base, 4, 0.0, "prev"),
        ("ref_8bit_T4_loopcd", ref8_base, 4, 0.15, "prev"),
    ]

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

    think_probe = tok.apply_chat_template(
        [{"role": "user", "content": questions[6]["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        reasoning_effort="xhigh",
    )

    def grade_q(q: dict[str, Any], raw_text: str) -> bool:
        k = q["kind"]
        if k == "lcb":
            return grade_livecodebench(q["item"], extract_code(raw_text, True))
        if k == "he":
            return grade_humaneval_plus(q["item"], extract_code(raw_text, True))
        if k == "gpqa":
            return grade_gpqa(q["item"], raw_text)
        return grade_aime(q["item"], raw_text)

    def start_srv(pack_dir: Path, log_path: Path, max_conc: int) -> subprocess.Popen:
        subprocess.run(["pkill", "-9", "-f", f"mlx-serve.*{args.port}"], check=False)
        time.sleep(2.0)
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
        req = urllib.request.Request(
            f"{server_url}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

    for arm_name, base_p, passes, omega, cd_ref in grid_specs:
        if not base_p.is_dir():
            continue
        arm_dir = out_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        res_f = arm_dir / "results_18q.json"
        jsonl_f = arm_dir / "items.jsonl"
        if res_f.is_file():
            c = json.loads(res_f.read_text())
            if len(c.get("items", [])) == len(questions):
                print(f"\n[resume] {arm_name} already completed ({sum(r['passed'] for r in c['items'])}/18).", flush=True)
                continue

        pack_dst = grid_packs / f"pack_{arm_name}"
        subprocess.run(
            [
                sys.executable,
                str(exporter),
                "--base-model",
                str(base_p),
                "--checkpoint",
                str(ckpt),
                "--mtp",
                str(mtp),
                "--num-passes",
                str(passes),
                "--loop-cd-omega",
                str(omega),
                "--loop-cd-ref",
                cd_ref,
                "--out",
                str(pack_dst),
            ],
            check=True,
        )

        done_map: dict[int, dict] = {}
        prev_sec = 0.0
        if jsonl_f.is_file():
            for l in jsonl_f.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    done_map[int(r["idx"])] = r
                    prev_sec += float(r.get("seconds", 0.0))

        print(
            f"\n==================== [{time.strftime('%H:%M:%S')}] GRID ARM: {arm_name} "
            f"(T={passes}, omega={omega}, ref={cd_ref}, done={len(done_map)}/18) ====================",
            flush=True,
        )
        proc = start_srv(pack_dst, arm_dir / "server.log", max_conc=args.workers)
        try:
            mid = json.loads(urllib.request.urlopen(f"{server_url}/v1/models").read())["data"][0]["id"]
            # Warmup + 1-stream <think> speed probe
            post_json("/v1/completions", {"model": mid, "prompt": "Hello", "max_tokens": 8, "temperature": 0.0})
            t_sp = time.perf_counter()
            r_sp = post_json("/v1/completions", {"model": mid, "prompt": think_probe, "max_tokens": 256, "temperature": 0.0})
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

    # Print complete 3-quant x 6-depth Master Grid
    matrix_by_tag: dict[str, dict] = {}
    mf = out_dir / "speed_memory_matrix.json"
    if mf.is_file():
        for r in json.loads(mf.read_text()):
            matrix_by_tag[r["tag"]] = r

    full_grid_order = [
        ("8-bit T=1 (Non-Looped)", "ref_8bit_T1_stock", "r8_T1_mtp"),
        ("8-bit T=2 (Looped)", "ref_8bit_T2_looped", None),
        ("8-bit T=2 + LoopCD (w=0.25)", "ref_8bit_T2_loopcd", None),
        ("8-bit T=3 + LoopCD (w=0.15)", "ref_8bit_T3_loopcd", "r8_T3_mtp"),
        ("8-bit T=4 (Looped)", "ref_8bit_T4_looped", None),
        ("8-bit T=4 + LoopCD (w=0.15)", "ref_8bit_T4_loopcd", None),
        ("4-bit T=1 (Non-Looped)", "uniform_4bit_T1_stock", "u4_T1_mtp"),
        ("4-bit T=2 (Looped)", "uniform_4bit_T2_looped", "u4_T2_mtp"),
        ("4-bit T=2 + LoopCD (w=0.25)", "uniform_4bit_T2_loopcd", None),
        ("4-bit T=3 + LoopCD (w=0.15)", "uniform_4bit", "u4_T3_mtp"),
        ("4-bit T=4 (Looped)", "uniform_4bit_T4_looped", None),
        ("4-bit T=4 + LoopCD (w=0.15)", "uniform_4bit_T4_loopcd", None),
        ("Bonsai 1.76b T=1 (Non-Looped)", "bonsai_T1_stock", "b2_T1_mtp"),
        ("Bonsai 1.76b T=2 (Looped)", "bonsai_T2_looped", "b2_T2_mtp"),
        ("Bonsai 1.76b T=2 + LoopCD (w=0.25)", "bonsai_T2_loopcd", None),
        ("Bonsai 1.76b T=3 + LoopCD (w=0.15)", "bonsai_T3_loopcd", "b2_T3_mtp"),
        ("Bonsai 1.76b T=4 (Looped)", "bonsai_T4_looped", None),
        ("Bonsai 1.76b T=4 + LoopCD (w=0.15)", "bonsai_T4_loopcd", None),
    ]
    rows_out = []
    print("\n================ COMPLETE 18-CELL DEPTH x LOOPCD MASTER GRID (M2 MAX) ================", flush=True)
    for title, arm, mtag in full_grid_order:
        rf = out_dir / arm / "results_18q.json"
        if not rf.is_file():
            continue
        d = json.loads(rf.read_text())
        items = d.get("items", [])
        if len(items) != 18:
            continue
        p = sum(1 for x in items if x["passed"])
        mt = sum(x["tokens"] for x in items) / 18.0
        lcb = sum(1 for x in items if x["suite"].startswith("LiveCode") and x["passed"])
        he = sum(1 for x in items if x["suite"].startswith("HumanEval") and x["passed"])
        gpqa = sum(1 for x in items if x["suite"].startswith("GPQA") and x["passed"])
        aime = sum(1 for x in items if x["suite"].startswith("AIME") and x["passed"])
        mrow = matrix_by_tag.get(mtag, {}) if mtag else {}
        tps = float((d.get("speed") or {}).get("single_stream_tok_per_s") or mrow.get("think_decode_tok_per_s") or 0.0)
        s1 = mt / tps if tps > 0 else 0.0
        wall_m = float(d.get("wall_sec", 0.0)) / 60.0
        ram = float((d.get("memory") or {}).get("peak_phys_footprint_gb") or mrow.get("peak_phys_gb") or 0.0)
        row = {
            "title": title,
            "arm": arm,
            "score": f"{p}/18",
            "pct": round(100.0 * p / 18.0, 1),
            "lcb": f"{lcb}/6",
            "he": f"{he}/6",
            "gpqa": f"{gpqa}/4",
            "aime": f"{aime}/2",
            "mean_tok": round(mt, 0),
            "tok_s_1stream": round(tps, 2),
            "sec_per_q_1stream": round(s1, 1),
            "wall_3w_min": round(wall_m, 1),
            "peak_ram_gb": round(ram, 2),
        }
        rows_out.append(row)
        print(
            f"  {title:35s} | RAM={ram:5.2f}G | {p:2d}/18 ({row['pct']:4.1f}%) "
            f"[{lcb}/6 {he}/6 {gpqa}/4 {aime}/2] | tok={mt:4.0f} | "
            f"{tps:5.2f} t/s | 1s={s1:5.1f}s/q | 3w={wall_m:4.1f}m",
            flush=True,
        )
    (out_dir / "master_18cell_grid.json").write_text(json.dumps(rows_out, indent=2) + "\n")


if __name__ == "__main__":
    main()
