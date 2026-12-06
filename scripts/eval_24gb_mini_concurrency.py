"""24 GB M4 Pro Mac mini Concurrency & Unified Memory Sweep (Bonsai 0.3.5 vs 4-bit Looped).

Auto-waits for `eval_24gb_mini_bonsai.py` to finish, then sweeps `c = 1, 2, 3, 4, 6` concurrent
unique `<think>` streams on `0.3.5` (both MTP ON and `--no-mtp`) across:
  * Looped Bonsai 2.5 27B (`T=3 + LoopCD=0.15`, 1.76-bit)
  * Non-Looped Bonsai 2.5 27B (`T=1`, 1.76-bit)
  * Looped 4-bit (`T=3 + LoopCD=0.15`, `--no-mtp`)

Tracks per-stream tok/s, aggregate tok/s, MTP draft acceptance, and exact macOS Unified Memory
(`ri_phys_footprint` / `ri_lifetime_max_phys_footprint` GB) on real 24 GB hardware.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

_LIBSYS = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

PROMPTS = [
    "Prove that there are infinitely many primes of the form 4k + 3 and write a Python verifier for k <= 50.",
    "Design an O(n log n) algorithm to count inversions in an array and explain every edge case in Python.",
    "Solve the 2-worker scheduling problem for tasks A(1h), B(2h), C(3h), D(4h), E(5h) with B<D, C<E, C!=E worker.",
    "Derive the closed-form solution of the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} + 2^n with a_0=1, a_1=2.",
    "Implement a lock-free ring buffer design explanation and a thread-safe bounded queue in Python.",
    "Find all positive integers n such that n^2 + 19n + 89 is a perfect square, showing each algebraic step.",
]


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(Path.home() / "experiments" / "looped_mini_bench"))
    ap.add_argument("--port", type=int, default=11239)
    ap.add_argument("--max-tokens", type=int, default=320)
    args = ap.parse_args()

    # Wait cleanly at 0% CPU/GPU while eval_24gb_mini_bonsai.py finishes
    waited = False
    while True:
        r = subprocess.run(["pgrep", "-f", "eval_24gb_mini_bonsai.py"], capture_output=True, text=True)
        if r.returncode != 0:
            break
        if not waited:
            print(f"[{time.strftime('%H:%M:%S')}] Waiting for eval_24gb_mini_bonsai.py to finish...", flush=True)
            waited = True
        time.sleep(10.0)
    if waited:
        time.sleep(3.0)
        print(f"[{time.strftime('%H:%M:%S')}] eval_24gb_mini_bonsai.py finished — starting concurrency sweep!", flush=True)

    work = Path(args.work_dir).expanduser().resolve()
    mlx_bin = "/opt/homebrew/bin/mlx-serve"
    url = f"http://127.0.0.1:{args.port}"

    # Ensure 0.3.5 plugin is active
    dylib_035 = work / "liblooped_qwen38.dylib"
    if dylib_035.is_file():
        subprocess.run([mlx_bin, "plugin", "install", str(dylib_035), "--yes"], check=True)

    pack_b_t3 = work / "pack_bonsai_T3_mtp"
    pack_b_t1 = work / "pack_bonsai_T1_mtp"
    pack_4bit = work / "pack_4bit_T3_nomtp"

    sweep_plan = [
        # (label, pack, use_mtp, concurrency, ctx_size)
        ("Bonsai Looped T=3+CD (MTP ON)", pack_b_t3, True, 1, 16384),
        ("Bonsai Looped T=3+CD (MTP ON)", pack_b_t3, True, 2, 16384),
        ("Bonsai Looped T=3+CD (MTP ON)", pack_b_t3, True, 3, 16384),
        ("Bonsai Looped T=3+CD (no-MTP)", pack_b_t3, False, 1, 16384),
        ("Bonsai Looped T=3+CD (no-MTP)", pack_b_t3, False, 2, 16384),
        ("Bonsai Looped T=3+CD (no-MTP)", pack_b_t3, False, 4, 16384),
        ("Bonsai Looped T=3+CD (no-MTP)", pack_b_t3, False, 6, 16384),
        ("Bonsai Non-Looped T=1 (MTP ON)", pack_b_t1, True, 1, 16384),
        ("Bonsai Non-Looped T=1 (MTP ON)", pack_b_t1, True, 2, 16384),
        ("Bonsai Non-Looped T=1 (no-MTP)", pack_b_t1, False, 4, 16384),
    ]

    def post_chat(prompt: str, max_tokens: int) -> dict:
        payload = {
            "model": "local",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        req = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        return json.loads(urllib.request.urlopen(req, timeout=600).read())

    # Group by (pack, use_mtp, ctx_size)? No — restart per c so peak_phys_gb and --max-concurrent are exact!
    results: list[dict] = []
    out_json = work / "mini_concurrency_sweep.json"
    print("\n================ 24 GB M4 PRO MINI CONCURRENCY & MEMORY SWEEP ================", flush=True)
    for idx, (label, pack, use_mtp, conc, ctx_sz) in enumerate(sweep_plan):
        if not pack.is_dir():
            continue
        subprocess.run(["pkill", "-9", "-x", "mlx-serve"], check=False)
        time.sleep(2.5)
        log_f = work / f"srv_conc_{idx:02d}_c{conc}.log"
        cmd = [
            mlx_bin,
            "--model",
            str(pack),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--max-concurrent",
            str(conc),
            "--ctx-size",
            str(ctx_sz),
            "--kv-quant",
            "8",
        ]
        if not use_mtp:
            cmd.append("--no-mtp")
        fh = log_f.open("w")
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        try:
            ready = False
            for _ in range(150):
                if proc.poll() is not None:
                    raise RuntimeError(f"mlx-serve exited early:\n{log_f.read_text()[-1500:]}")
                try:
                    urllib.request.urlopen(f"{url}/v1/models", timeout=2).read()
                    ready = True
                    break
                except Exception:
                    time.sleep(1.0)
            if not ready:
                raise TimeoutError("mlx-serve start timeout")

            # Warmup 1 short call
            post_chat("Say 1.", 8)
            idle_mem = get_mem_gb(proc.pid)

            # Fire `conc` concurrent unique <think> prompts simultaneously
            batch_prompts = [PROMPTS[i % len(PROMPTS)] + f" [run {idx}-{i}]" for i in range(conc)]
            t_wall0 = time.perf_counter()

            def _one(p: str) -> tuple[int, float]:
                t0 = time.perf_counter()
                r = post_chat(p, args.max_tokens)
                return int(r["usage"]["completion_tokens"]), time.perf_counter() - t0

            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                outs = list(ex.map(_one, batch_prompts))
            wall = time.perf_counter() - t_wall0
            active_mem = get_mem_gb(proc.pid)

            tot_tok = sum(t for t, _ in outs)
            agg_tps = tot_tok / max(1e-6, wall)
            per_stream_tps = sum(t / max(1e-6, dt) for t, dt in outs) / len(outs)

            srv_txt = log_f.read_text()
            mtp_m = re.findall(r"avg_per_round=([0-9.]+)\s+per_draft_pct=([0-9.]+)%", srv_txt)
            avg_rnd = round(sum(float(x[0]) for x in mtp_m) / len(mtp_m), 2) if mtp_m else 0.0
            draft_pct = round(sum(float(x[1]) for x in mtp_m) / len(mtp_m), 1) if mtp_m else 0.0

            row = {
                "label": label,
                "mtp": use_mtp,
                "concurrency": conc,
                "ctx_size": ctx_sz,
                "total_tokens": tot_tok,
                "wall_sec": round(wall, 2),
                "per_stream_tok_s": round(per_stream_tps, 2),
                "aggregate_tok_s": round(agg_tps, 2),
                "idle_phys_gb": idle_mem["phys_gb"],
                "active_phys_gb": active_mem["phys_gb"],
                "peak_phys_gb": active_mem["peak_phys_gb"],
                "headroom_24gb_gb": round(24.0 - active_mem["peak_phys_gb"], 2),
                "mtp_avg_per_round": avg_rnd,
                "mtp_per_draft_pct": draft_pct,
            }
            results.append(row)
            out_json.write_text(json.dumps(results, indent=2) + "\n")
            print(
                f"  {label:32s} | c={conc} | ctx={ctx_sz:5d} | "
                f"per-stream={row['per_stream_tok_s']:5.2f} t/s | agg={row['aggregate_tok_s']:5.2f} t/s | "
                f"PeakRAM={row['peak_phys_gb']:5.2f}GB (free {row['headroom_24gb_gb']:4.1f}GB) | "
                f"MTP={row['mtp_per_draft_pct']:4.1f}% ({row['mtp_avg_per_round']:.2f}/rnd)",
                flush=True,
            )
        except Exception as exc:
            print(f"  [ERROR] {label} c={conc}: {exc}", flush=True)
        finally:
            proc.kill()
            proc.wait()

    print("\n================ CONCURRENCY SWEEP COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
