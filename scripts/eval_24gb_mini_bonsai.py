"""24 GB Mac mini (M4 Pro) Validation: Plugin 0.3.5 vs 0.3.4 Bonsai MTP & 24 GB Config Showdown.

Tests:
  1. `mlx-serve plugin check` on freshly built `0.3.5` (26.11.4 kit).
  2. Head-to-head `0.3.4` vs `0.3.5` on `Ternary-Bonsai-2.5-27B-mlx-2bit` (`T=3 + LoopCD=0.15 + MTP`):
     measures exact Unified Memory (`ri_phys_footprint` / `ri_lifetime_max_phys_footprint`),
     prefill/decode tok/s, and MTP draft acceptance (`avg_per_round`, `per_draft_pct`).
  3. Real 24 GB Mac config comparison (`0.3.5`):
       * `4-bit` Looped `T=3 + LoopCD` (`--no-mtp --ctx-size 16384 --kv-quant 8`)
       * `Bonsai 1.76-bit` Non-Looped `T=1` (`MTP ON --ctx-size 32768`)
       * `Bonsai 1.76-bit` Looped `T=3 + LoopCD` (`MTP ON --ctx-size 32768`)
     including auto-sized context ceiling (`--ctx-size 0`), Unified Memory headroom,
     prefill/direct/<think> decode tok/s, and 3x scheduling constraint problem verification.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

_LIBSYS = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

SCHED_PROMPT = (
    "I have 5 tasks: A (1h), B (2h), C (3h), D (4h), E (5h), and 2 workers "
    "(Worker 1 and Worker 2). Each worker can do only one task at a time, and tasks cannot be split.\n"
    "Constraints:\n"
    "1. B must finish before D starts.\n"
    "2. E must start after C finishes.\n"
    "3. C and E must be done by different workers.\n"
    "Find a valid schedule minimizing the total completion time (makespan). "
    "End your response with a JSON block in this exact format:\n"
    '```json\n{"makespan": 8, "tasks": {"A": {"worker": 2, "start": 0, "end": 1}, ...}}\n```'
)
DURATIONS = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}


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


def grade_schedule(text: str) -> str:
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text, flags=re.S)
    raw = blocks[-1] if blocks else None
    if not raw:
        m = re.findall(r'(\{"makespan".*?\}\s*\})', text, flags=re.S)
        raw = m[-1] if m else None
    if not raw:
        return "no_json"
    try:
        obj = json.loads(raw)
        tasks = obj["tasks"]
        claimed = float(obj["makespan"])
    except Exception:
        return "bad_json"
    if set(tasks.keys()) != set(DURATIONS.keys()):
        return "missing_tasks"
    by_w: dict[str, list[tuple[float, float, str]]] = {}
    max_end = 0.0
    for k, dur in DURATIONS.items():
        t = tasks[k]
        s, e, w = float(t["start"]), float(t["end"]), str(t["worker"])
        if s < -1e-6 or abs((e - s) - dur) > 1e-6:
            return f"bad_dur_{k}"
        max_end = max(max_end, e)
        by_w.setdefault(w, []).append((s, e, k))
    if len(by_w) > 2:
        return "too_many_workers"
    for w, segs in by_w.items():
        segs.sort()
        for i in range(1, len(segs)):
            if segs[i][0] < segs[i - 1][1] - 1e-6:
                return f"overlap_w{w}"
    if float(tasks["D"]["start"]) < float(tasks["B"]["end"]) - 1e-6:
        return "viol_BD"
    if float(tasks["E"]["start"]) < float(tasks["C"]["end"]) - 1e-6:
        return "viol_CE_order"
    if str(tasks["C"]["worker"]) == str(tasks["E"]["worker"]):
        return "viol_CE_same"
    if abs(claimed - max_end) > 1e-6:
        return f"bad_makespan_{claimed}_vs_{max_end}"
    return "optimal" if abs(max_end - 8.0) < 1e-6 else f"valid_{max_end:g}h"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(Path.home() / "experiments" / "looped_mini_bench"))
    ap.add_argument("--dylib-035", required=True)
    ap.add_argument("--exporter", required=True)
    ap.add_argument("--port", type=int, default=11239)
    args = ap.parse_args()

    work = Path(args.work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    mlx_bin = "/opt/homebrew/bin/mlx-serve"
    url = f"http://127.0.0.1:{args.port}"

    # 1. Verify 0.3.5 passes plugin conformance suite
    dylib_035 = Path(args.dylib_035).resolve()
    print(f"==> Checking 0.3.5 plugin conformance: {dylib_035}", flush=True)
    subprocess.run([mlx_bin, "plugin", "check", str(dylib_035)], check=True)

    # 2. Fetch 0.3.4 release dylib for exact head-to-head Bonsai MTP acceptance comparison
    dylib_034 = work / "liblooped_qwen38_0.3.4.dylib"
    if not dylib_034.is_file():
        print("==> Downloading v3.1.1 (0.3.4) dylib for baseline comparison...", flush=True)
        urllib.request.urlretrieve(
            "https://github.com/jasontitus/loopedqwen/releases/download/v3.1.1/liblooped_qwen38.dylib",
            dylib_034,
        )

    # 3. Ensure Bonsai 2.5 27B 2-bit trunk is downloaded (stdlib + curl, zero pip deps)
    bonsai_dir = work / "Ternary-Bonsai-2.5-27B-mlx-2bit"
    if not (bonsai_dir / "model.safetensors").is_file():
        print("==> Pulling prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit (~5.9 GB)...", flush=True)
        bonsai_dir.mkdir(parents=True, exist_ok=True)
        tree = json.loads(
            urllib.request.urlopen(
                "https://huggingface.co/api/models/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit/tree/main"
            ).read()
        )
        for item in tree:
            if item.get("type") != "file":
                continue
            rel = item["path"]
            if rel.startswith("mtp/"):
                continue
            dst = bonsai_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            expected = int(item.get("size", -1))
            if dst.is_file() and expected > 0 and dst.stat().st_size == expected:
                continue
            url_f = f"https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit/resolve/main/{rel}"
            print(f"    fetching {rel} ({expected / 1e6:.1f} MB)...", flush=True)
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(dst), url_f], check=True)

    # 4. Locate existing v3.1 adapter & calibrated MTP sidecar (or let exporter download)
    existing_pack = Path.home() / ".mlx-serve" / "models" / "Looped-Qwen3.8-27B"
    ckpt = (existing_pack / "loop_adapter.safetensors").resolve() if (existing_pack / "loop_adapter.safetensors").exists() else None
    mtp = (existing_pack / "model-mtp.safetensors").resolve() if (existing_pack / "model-mtp.safetensors").exists() else None
    if not mtp or not mtp.is_file():
        mtp = work / "model-mtp.safetensors"
        if not mtp.is_file():
            print("==> Downloading calibrated BF16 MTP drafter...", flush=True)
            urllib.request.urlretrieve(
                "https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/resolve/main/model-mtp.safetensors",
                mtp,
            )

    def export_pack(base: Path, out: Path, passes: int, omega: float, use_mtp: bool) -> None:
        cmd = [
            sys.executable,
            args.exporter,
            "--base-model",
            str(base),
            "--num-passes",
            str(passes),
            "--loop-cd-omega",
            str(omega),
            "--out",
            str(out),
        ]
        if ckpt and ckpt.is_file():
            cmd.extend(["--checkpoint", str(ckpt)])
        cmd.extend(["--mtp", str(mtp)] if use_mtp else ["--no-mtp"])
        subprocess.run(cmd, check=True)

    # Export clean test packs (never mutating base dirs!)
    pack_b_t3 = work / "pack_bonsai_T3_mtp"
    pack_b_t1 = work / "pack_bonsai_T1_mtp"
    export_pack(bonsai_dir, pack_b_t3, 3, 0.15, True)
    export_pack(bonsai_dir, pack_b_t1, 1, 0.0, True)

    # Locate 4-bit base model on the mini (if present) for safe PR #2 export
    base_4bit = None
    for cand in (
        Path.home() / ".mlx-serve/models/mlx-community/Qwen3.8-27B-mxfp4",
        Path.home() / ".mlx-serve/models/ddalcu/Qwen3.8-27B-MLX-Serve-4bit",
    ):
        if cand.is_dir() and (cand / "config.json").is_file():
            base_4bit = cand
            break
    pack_4bit = work / "pack_4bit_T3_nomtp"
    if base_4bit is not None:
        export_pack(base_4bit, pack_4bit, 3, 0.15, False)
    elif existing_pack.is_dir():
        pack_4bit = existing_pack

    def install_plugin(dylib: Path) -> None:
        subprocess.run([mlx_bin, "plugin", "install", str(dylib), "--yes"], check=True)

    def start_srv(pack_dir: Path, log_path: Path, extra_args: list[str]) -> subprocess.Popen:
        subprocess.run(["pkill", "-9", "-x", "mlx-serve"], check=False)
        time.sleep(2.5)
        fh = log_path.open("w")
        cmd = [mlx_bin, "--model", str(pack_dir), "--host", "127.0.0.1", "--port", str(args.port), *extra_args]
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        for _ in range(150):
            if proc.poll() is not None:
                raise RuntimeError(f"mlx-serve exited early on {pack_dir.name}:\n{log_path.read_text()[-2500:]}")
            try:
                urllib.request.urlopen(f"{url}/v1/models", timeout=2).read()
                return proc
            except Exception:
                time.sleep(1.0)
        raise TimeoutError(f"mlx-serve start timeout on {pack_dir.name}")

    def post_chat(messages: list[dict], *, max_tokens: int, temp: float = 0.0, enable_thinking: bool | None = None) -> dict:
        payload: dict = {"model": "local", "messages": messages, "max_tokens": max_tokens, "temperature": temp}
        if enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        req = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        return json.loads(urllib.request.urlopen(req, timeout=1200).read())

    long_ctx = "\n".join(
        f"def helper_{k}(xs: list[int]) -> int:\n    return sum((x * {k + 3}) ^ {k} for x in xs)"
        for k in range(85)
    ) + "\nSummarize total complexity in 2 sentences."

    def bench_config(tag: str, dylib: Path, pack: Path, extra_args: list[str], run_sched: int = 3, check_auto_ctx: bool = False) -> dict:
        print(f"\n==================== {tag} ====================", flush=True)
        install_plugin(dylib)

        auto_ctx_line = ""
        if check_auto_ctx:
            log_auto = work / f"srv_{tag}_autoctx.log"
            p0 = start_srv(pack, log_auto, ["--ctx-size", "0"])
            try:
                time.sleep(1.0)
            finally:
                p0.kill()
                p0.wait()
            for line in log_auto.read_text().splitlines():
                if "Context size:" in line or "hot-cache" in line.lower() or "MTP" in line:
                    auto_ctx_line += line.strip() + " | "
            print(f"  [auto-ctx probe] {auto_ctx_line}", flush=True)

        log_f = work / f"srv_{tag}.log"
        proc = start_srv(pack, log_f, extra_args)
        try:
            # Warmup
            post_chat([{"role": "user", "content": "Reply with 391 only."}], max_tokens=16, temp=0.0, enable_thinking=False)
            idle_mem = get_mem_gb(proc.pid)

            # Prefill probe
            post_chat([{"role": "user", "content": long_ctx}], max_tokens=16, temp=0.0, enable_thinking=False)

            # Direct decode (320 tok)
            t0 = time.perf_counter()
            r_dir = post_chat(
                [{"role": "user", "content": "Implement Dijkstra and Kruskal's MST in Python with type hints."}],
                max_tokens=320,
                temp=0.0,
                enable_thinking=False,
            )
            dt_dir = time.perf_counter() - t0
            dir_toks = int(r_dir["usage"]["completion_tokens"])

            # <think> decode (320 tok) — also checks default thinking=on when enable_thinking=None!
            t1 = time.perf_counter()
            r_thk = post_chat([{"role": "user", "content": SCHED_PROMPT}], max_tokens=320, temp=0.0, enable_thinking=None)
            dt_thk = time.perf_counter() - t1
            thk_toks = int(r_thk["usage"]["completion_tokens"])
            default_used_thinking = bool(r_thk["choices"][0]["message"].get("reasoning_content") or "<think>" in (r_thk["choices"][0]["message"].get("content") or ""))

            # Scheduling problem runs (temp=0.6, thinking=on, max_tokens=8192)
            sched_runs = []
            for i in range(run_sched):
                ts = time.perf_counter()
                rs = post_chat([{"role": "user", "content": SCHED_PROMPT}], max_tokens=8192, temp=0.6, enable_thinking=True)
                el = time.perf_counter() - ts
                msg = rs["choices"][0]["message"]
                content = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
                g = grade_schedule(msg.get("content") or content)
                ctoks = int(rs["usage"]["completion_tokens"])
                fin = rs["choices"][0].get("finish_reason", "")
                sched_runs.append({"trial": i, "grade": g, "tokens": ctoks, "sec": round(el, 1), "tok_s": round(ctoks / max(1e-6, el), 2), "finish": fin})
                print(f"  [{tag}] sched #{i+1}: {g} ({ctoks} tok, {el:.1f}s, {ctoks/max(1e-6, el):.2f} tok/s, finish={fin})", flush=True)

            active_mem = get_mem_gb(proc.pid)
            srv_txt = log_f.read_text()
            pre_m = re.findall(r"\[prefill:\s*([0-9.]+)\s*tok/s,\s*decode:\s*([0-9.]+)\s*tok/s\]", srv_txt)
            prefill_tps = float(pre_m[1][0]) if len(pre_m) >= 2 else 0.0
            mtp_m = re.findall(r"avg_per_round=([0-9.]+)\s+per_draft_pct=([0-9.]+)%", srv_txt)
            avg_per_round = round(sum(float(x[0]) for x in mtp_m) / len(mtp_m), 3) if mtp_m else 0.0
            per_draft_pct = round(sum(float(x[1]) for x in mtp_m) / len(mtp_m), 1) if mtp_m else 0.0
            ctx_line = next((l.strip() for l in srv_txt.splitlines() if "Context size:" in l), "")

            row = {
                "tag": tag,
                "ctx_line": ctx_line,
                "auto_ctx_probe": auto_ctx_line,
                "default_thinking_on": default_used_thinking,
                "idle_phys_gb": idle_mem["phys_gb"],
                "active_phys_gb": active_mem["phys_gb"],
                "peak_phys_gb": active_mem["peak_phys_gb"],
                "prefill_tok_s": round(prefill_tps, 1),
                "direct_decode_tok_s": round(dir_toks / max(1e-6, dt_dir), 2),
                "think_decode_tok_s": round(thk_toks / max(1e-6, dt_thk), 2),
                "mtp_samples": len(mtp_m),
                "mtp_avg_per_round": avg_per_round,
                "mtp_per_draft_pct": per_draft_pct,
                "sched_runs": sched_runs,
                "sched_optimal": sum(1 for r in sched_runs if r["grade"] == "optimal"),
            }
            print(
                f"  [SUMMARY {tag}] peak_RAM={row['peak_phys_gb']}GB | prefill={row['prefill_tok_s']} t/s | "
                f"decode(dir/thk)={row['direct_decode_tok_s']}/{row['think_decode_tok_s']} t/s | "
                f"MTP={row['mtp_per_draft_pct']}% ({row['mtp_avg_per_round']}/rnd, n={row['mtp_samples']}) | "
                f"sched={row['sched_optimal']}/{len(sched_runs)} | default_think={default_used_thinking}",
                flush=True,
            )
            return row
        finally:
            proc.kill()
            proc.wait()

    results = []
    # A. Head-to-head 0.3.4 vs 0.3.5 on Bonsai T=3+LoopCD+MTP (measures MTP acceptance & 1.3 GB RAM savings!)
    results.append(bench_config("bonsai_T3_mtp_v034", dylib_034, pack_b_t3, ["--ctx-size", "32768"], run_sched=0, check_auto_ctx=False))
    results.append(bench_config("bonsai_T3_mtp_v035", dylib_035, pack_b_t3, ["--ctx-size", "32768"], run_sched=3, check_auto_ctx=True))
    # B. Bonsai T=1 (Non-Looped) + MTP on 0.3.5
    results.append(bench_config("bonsai_T1_mtp_v035", dylib_035, pack_b_t1, ["--ctx-size", "32768"], run_sched=3, check_auto_ctx=False))
    # C. 4-bit Looped T=3 (--no-mtp --ctx-size 16384 --kv-quant 8) on 0.3.5
    if pack_4bit.is_dir():
        results.append(bench_config("4bit_T3_nomtp_16k_v035", dylib_035, pack_4bit, ["--no-mtp", "--ctx-size", "16384", "--kv-quant", "8"], run_sched=3, check_auto_ctx=False))

    out_json = work / "mini_24gb_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print("\n================ 24 GB M4 PRO MINI VALIDATION COMPLETE ================", flush=True)
    for r in results:
        print(
            f"  {r['tag']:24s} | PeakRAM={r['peak_phys_gb']:5.2f}GB | Prefill={r['prefill_tok_s']:5.1f} t/s | "
            f"Decode={r['direct_decode_tok_s']:5.2f}/{r['think_decode_tok_s']:5.2f} t/s | "
            f"MTP={r['mtp_per_draft_pct']:4.1f}% ({r['mtp_avg_per_round']:.2f}/rnd) | "
            f"Sched={r['sched_optimal']}/{len(r['sched_runs'])}",
            flush=True,
        )


if __name__ == "__main__":
    main()
