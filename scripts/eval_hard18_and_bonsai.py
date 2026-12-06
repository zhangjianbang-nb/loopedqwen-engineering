"""Hard 18-Question M2 Benchmark (~50% baseline) + Zero-Shot Ternary Bonsai 2.5 27B Loop Evaluation.

Selects 18 empirically calibrated boundary/hard items across 4 public reasoning & coding suites:
  * 6x LiveCodeBench v6 (3 medium + 3 hard, 0 easy; indices [23, 25, 33, 35, 38, 39])
  * 6x HumanEval+ Hard (<think>) (strict EvalPlus assertions; indices [76, 95, 97, 101, 113, 132])
  * 4x GPQA Diamond Boundary (graduate physics/chemistry; indices [1, 31, 64, 119])
  * 2x AIME 2025 Boundary (Olympiad math; indices [15, 20])

On BF16 reference traces, Stock T=1 scores ~44% and Looped v3.1 T=3+LoopCD scores ~56% (avoiding
ceiling saturation in either direction), with concise <think> traces (~1.4k-3.4k tokens).

Runs two complete phases with per-question JSONL checkpointing:
  * Phase 1: Uniform 4-bit vs. Loop-Aware Mixed 4/6/8-bit + G1/G2 Gauge (plus 8-bit KL/speed ref)
  * Phase 2: Ternary Bonsai 2.5 27B (1.76 bpw, 5.93 GB Hadamard) at T=1 (un-looped stock Bonsai)
             vs. T=2 (Looped v3.1) vs. T=3 + LoopCD=0.15 (Looped v3.1)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Repository root directory",
    )
    ap.add_argument("--workers", type=int, default=3, help="Concurrent evaluation workers (default: 3)")
    ap.add_argument("--port", type=int, default=11234, help="Local mlx-serve port (default: 11234)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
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

    # Install & conformance-check v0.3.3 plugin if staged dylib exists
    staged_dylib = root / "runs" / "mixed468_exp" / "liblooped_qwen38.dylib"
    mlx_bin = root / "mlx-serve-bin" / "mlx-serve"
    env = dict(os.environ)
    env["DYLD_LIBRARY_PATH"] = str(root / "mlx-serve-bin")
    if staged_dylib.is_file():
        subprocess.run([str(mlx_bin), "plugin", "install", str(staged_dylib), "--yes"], env=env, check=True)
        subprocess.run([str(mlx_bin), "plugin", "check", str(staged_dylib)], env=env, check=True)

    def build_hard_18() -> list[dict[str, Any]]:
        questions: list[dict[str, Any]] = []
        lcb_all = [
            json.loads(l)
            for l in (root / "data/public_benchmarks/test6.jsonl").read_text().splitlines()
            if l.strip()
        ]
        for idx in (23, 25, 33, 35, 38, 39):
            r = lcb_all[idx]
            questions.append({
                "qid": f"LCB:{r.get('question_id', '')}:{r.get('difficulty', '')}",
                "suite": "LiveCodeBench v6 (Med/Hard)",
                "prompt": build_lcb_prompt(r),
                "item": r,
                "kind": "lcb",
                "max_tokens": 5120,
            })

        he_all = pq.read_table(
            str(root / "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet")
        ).to_pylist()
        for idx in (76, 95, 97, 101, 113, 132):
            r = he_all[idx]
            questions.append({
                "qid": f"HE+:{r['task_id']}",
                "suite": "HumanEval+ Hard (Think)",
                "prompt": build_he_prompt(r),
                "item": r,
                "kind": "he",
                "max_tokens": 4096,
            })

        gpqa_all = [
            json.loads(l)
            for l in (root / "data/public_benchmarks/gpqa_diamond.jsonl").read_text().splitlines()
            if l.strip()
        ]
        for idx in (1, 31, 64, 119):
            r = gpqa_all[idx]
            questions.append({
                "qid": f"GPQA:{idx}",
                "suite": "GPQA Diamond (Boundary)",
                "prompt": build_gpqa_prompt(r),
                "item": r,
                "kind": "gpqa",
                "max_tokens": 5120,
            })

        aime_all = [
            json.loads(l)
            for l in (root / "data/public_benchmarks/aime_2025.jsonl").read_text().splitlines()
            if l.strip()
        ]
        for idx in (15, 20):
            r = aime_all[idx]
            questions.append({
                "qid": f"AIME25:{idx}",
                "suite": "AIME 2025",
                "prompt": build_aime_prompt(r),
                "item": r,
                "kind": "aime",
                "max_tokens": 6144,
            })
        return questions

    def grade_q(q: dict[str, Any], raw_text: str) -> bool:
        kind = q["kind"]
        if kind == "lcb":
            return grade_livecodebench(q["item"], extract_code(raw_text, True))
        if kind == "he":
            return grade_humaneval_plus(q["item"], extract_code(raw_text, True))
        if kind == "gpqa":
            return grade_gpqa(q["item"], raw_text)
        if kind == "aime":
            return grade_aime(q["item"], raw_text)
        raise ValueError(kind)

    def start_srv(pack_dir: Path, log_path: Path, max_conc: int) -> subprocess.Popen:
        subprocess.run(["pkill", "-9", "-f", f"mlx-serve.*{args.port}"], check=False)
        time.sleep(1.5)
        fh = log_path.open("a")
        proc = subprocess.Popen(
            [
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
            ],
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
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

    def measure_speed(proc: subprocess.Popen, model_id: str) -> dict:
        wresp = post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "What is 17 * 23? Answer with the integer only."}],
                "temperature": 0.0,
                "max_tokens": 24,
            },
        )
        sanity_txt = (wresp["choices"][0]["message"].get("content") or "").strip()
        t0 = time.perf_counter()
        resp = post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Implement Tarjan's strongly connected components algorithm and a Fenwick tree in Python with docstrings.",
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 384,
            },
        )
        dt = time.perf_counter() - t0
        nt = int(resp["usage"]["completion_tokens"])
        rss_out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(proc.pid)], text=True).strip()
        rss_gb = round(int(rss_out or "0") / 1048576.0, 2)
        return {
            "single_stream_tok_per_s": round(nt / max(1e-6, dt), 2),
            "probe_tokens": nt,
            "probe_seconds": round(dt, 2),
            "rss_gb": rss_gb,
            "sanity_reply": sanity_txt[:80],
        }

    def capture_lp72(tok, model_id: str, questions: list[dict[str, Any]]) -> list[dict]:
        stems = (
            "Let's analyze the constraints and edge cases carefully:\n",
            "To optimize the time complexity, notice that if we maintain ",
            "Wait — let's double-check small examples: when n = 2, the value is ",
            "Therefore, combining the recurrence and boundary condition gives ",
        )
        prompts = []
        for q in questions:
            base = tok.apply_chat_template(
                [{"role": "user", "content": q["prompt"][:1000]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
                reasoning_effort="xhigh",
            )
            for st in stems:
                prompts.append(base + st)

        def _one(pair):
            i, pr = pair
            resp = post_json(
                "/v1/completions",
                {"model": model_id, "prompt": pr, "max_tokens": 1, "temperature": 0.0, "logprobs": 10},
                timeout=120.0,
            )
            ch = resp["choices"][0]
            top_lp = ((ch.get("logprobs") or {}).get("top_logprobs") or [{}])[0] or {}
            return {"i": i, "tok": ch.get("text", ""), "top_logprobs": top_lp}

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            out = list(ex.map(_one, enumerate(prompts)))
        out.sort(key=lambda r: r["i"])
        return out

    def run_arm(arm_name: str, pack_dir: Path, tok, questions: list[dict[str, Any]], *, logprob_only: bool = False) -> dict:
        arm_dir = out_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        res_file = arm_dir / "results_18q.json"
        speed_file = arm_dir / "speed.json"
        lp_file = arm_dir / "logprobs_72.json"
        items_jsonl = arm_dir / "items.jsonl"

        if res_file.is_file():
            cached = json.loads(res_file.read_text())
            if logprob_only and lp_file.is_file():
                return cached
            if len(cached.get("items", [])) == len(questions):
                print(f"\n[resume] {arm_name} already completed ({sum(r['passed'] for r in cached['items'])}/18).", flush=True)
                return cached

        done_by_idx: dict[int, dict[str, Any]] = {}
        if items_jsonl.is_file():
            for line in items_jsonl.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    done_by_idx[int(r["idx"])] = r

        print(f"\n==================== [{time.strftime('%H:%M:%S')}] ARM: {arm_name} (done={len(done_by_idx)}/{len(questions)}) ====================", flush=True)
        proc = start_srv(pack_dir, arm_dir / "server.log", max_conc=args.workers)
        try:
            mid = json.loads(urllib.request.urlopen(f"{server_url}/v1/models").read())["data"][0]["id"]
            if speed_file.is_file():
                speed = json.loads(speed_file.read_text())
            else:
                speed = measure_speed(proc, mid)
                speed_file.write_text(json.dumps(speed, indent=2) + "\n")
            print(
                f"  [{arm_name}] single-stream = {speed['single_stream_tok_per_s']:.2f} tok/s | "
                f"RSS = {speed['rss_gb']:.2f} GB | sanity(17*23=391)={speed.get('sanity_reply', '')!r}",
                flush=True,
            )
            if not lp_file.is_file():
                lps = capture_lp72(tok, mid, questions)
                lp_file.write_text(json.dumps(lps) + "\n")
            if logprob_only:
                payload = {"speed": speed, "items": []}
                res_file.write_text(json.dumps(payload, indent=2) + "\n")
                return payload

            t_arm0 = time.perf_counter()
            todo = [(idx, q) for idx, q in enumerate(questions) if idx not in done_by_idx]

            def _eval_q(idx_q):
                idx, q = idx_q
                prompt_str = tok.apply_chat_template(
                    [{"role": "user", "content": q["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                    reasoning_effort="xhigh",
                )
                t0 = time.perf_counter()
                resp = post_json(
                    "/v1/completions",
                    {
                        "model": mid,
                        "prompt": prompt_str,
                        "max_tokens": q["max_tokens"],
                        "temperature": 0.0,
                    },
                    timeout=2400.0,
                )
                el = time.perf_counter() - t0
                ch = resp["choices"][0]
                text = ch.get("text", "")
                finish = ch.get("finish_reason", "")
                ntoks = int((resp.get("usage") or {}).get("completion_tokens", 0))
                passed = grade_q(q, text)
                row = {
                    "idx": idx,
                    "qid": q["qid"],
                    "suite": q["suite"],
                    "passed": bool(passed),
                    "tokens": ntoks,
                    "finish": finish,
                    "seconds": round(el, 2),
                }
                print(
                    f"  [{arm_name}] ({idx+1:2d}/18) {q['qid']:26s} -> {'PASS' if passed else 'FAIL'} "
                    f"({ntoks:4d} tok, {el:5.1f}s, finish={finish})",
                    flush=True,
                )
                return row

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_eval_q, item) for item in todo]
                for fut in concurrent.futures.as_completed(futs):
                    row = fut.result()
                    done_by_idx[int(row["idx"])] = row
                    with items_jsonl.open("a") as fh:
                        fh.write(json.dumps(row) + "\n")

            items = [done_by_idx[i] for i in sorted(done_by_idx)]
            wall = time.perf_counter() - t_arm0
            tot_pass = sum(r["passed"] for r in items)
            tot_tok = sum(r["tokens"] for r in items)
            print(
                f"  [{arm_name} SUMMARY] {tot_pass}/18 ({100*tot_pass/18:.1f}%) | "
                f"mean_tok={tot_tok/18:.0f} | agg_tps={tot_tok/max(1e-6, wall):.1f} tok/s | wall={wall:.1f}s",
                flush=True,
            )
            payload = {"speed": speed, "wall_sec": round(wall, 2), "items": items}
            res_file.write_text(json.dumps(payload, indent=2) + "\n")
            return payload
        finally:
            proc.kill()
            proc.wait()

    def kl_vs(ref_lp: list[dict], cand_lp: list[dict]) -> dict:
        t1 = sum(r["tok"] == c["tok"] for r, c in zip(ref_lp, cand_lp))
        kl_s = 0.0
        for r, c in zip(ref_lp, cand_lp):
            rp = {k: math.exp(float(v)) for k, v in r["top_logprobs"].items()}
            cp = {k: math.exp(float(v)) for k, v in c["top_logprobs"].items()}
            rn = sum(rp.values()) or 1.0
            for k, pv in rp.items():
                p = pv / rn
                q = max(cp.get(k, 1e-6), 1e-6)
                kl_s += p * math.log(max(p, 1e-9) / q)
        return {
            "top1_match": f"{t1}/{len(ref_lp)} ({100*t1/len(ref_lp):.1f}%)",
            "mean_kl": round(kl_s / len(ref_lp), 5),
        }

    def print_cmp(title: str, bname: str, bdata: dict, cname: str, cdata: dict) -> None:
        suites = [
            "LiveCodeBench v6 (Med/Hard)",
            "HumanEval+ Hard (Think)",
            "GPQA Diamond (Boundary)",
            "AIME 2025",
        ]
        bi, ci = bdata["items"], cdata["items"]
        print(f"\n================ {title} ================", flush=True)
        for sname in suites:
            bs = [r for r in bi if r["suite"] == sname]
            cs = [r for r in ci if r["suite"] == sname]
            bo, co = sum(r["passed"] for r in bs), sum(r["passed"] for r in cs)
            w = sum((not a["passed"]) and b["passed"] for a, b in zip(bs, cs))
            lo = sum(a["passed"] and (not b["passed"]) for a, b in zip(bs, cs))
            print(
                f"  {sname:28s} (n={len(bs):2d}): {bname}={bo}/{len(bs)} ({100*bo/len(bs):5.1f}%) -> "
                f"{cname}={co}/{len(cs)} ({100*co/len(cs):5.1f}%) | +{w}/-{lo}",
                flush=True,
            )
        bo_all, co_all = sum(r["passed"] for r in bi), sum(r["passed"] for r in ci)
        w_all = sum((not a["passed"]) and b["passed"] for a, b in zip(bi, ci))
        l_all = sum(a["passed"] and (not b["passed"]) for a, b in zip(bi, ci))
        bt = sum(r["tokens"] for r in bi) / len(bi)
        ct = sum(r["tokens"] for r in ci) / len(ci)
        print(
            f"  {'TOTAL (18 HARD QUESTIONS)':28s} (n=18): {bname}={bo_all}/18 ({100*bo_all/18:5.1f}%, {bt:.0f}t) -> "
            f"{cname}={co_all}/18 ({100*co_all/18:5.1f}%, {ct:.0f}t) | "
            f"delta={100*(co_all-bo_all)/18:+.1f} pp (+{w_all}/-{l_all})",
            flush=True,
        )

    tok = AutoTokenizer.from_pretrained(str(root / "models/Qwen3.8-27B-8bit"), local_files_only=True)
    questions = build_hard_18()
    print(f"Built Hard 18-Question Set: {[q['qid'] for q in questions]}", flush=True)

    # ---------------- PHASE 1 ----------------
    ref8 = run_arm("ref_8bit", root / "runs/mixed468_exp/pack_ref_8bit", tok, questions, logprob_only=True)
    u4 = run_arm("uniform_4bit", root / "runs/mixed468_exp/pack_uniform_4bit", tok, questions)
    mx = run_arm("mixed468_gauged", root / "runs/mixed468_exp/pack_mixed468_gauged", tok, questions)

    ref_lp = json.loads((out_dir / "ref_8bit" / "logprobs_72.json").read_text())
    kl_p1 = {
        arm: kl_vs(ref_lp, json.loads((out_dir / arm / "logprobs_72.json").read_text()))
        for arm in ("uniform_4bit", "mixed468_gauged")
    }
    print("\n[PHASE 1 SPEED & KL vs 8-BIT]", flush=True)
    print(f"  ref_8bit        : {ref8['speed']['single_stream_tok_per_s']:.2f} tok/s | RSS {ref8['speed']['rss_gb']:.2f} GB", flush=True)
    for arm, d in (("uniform_4bit", u4), ("mixed468_gauged", mx)):
        print(
            f"  {arm:15s} : {d['speed']['single_stream_tok_per_s']:.2f} tok/s | RSS {d['speed']['rss_gb']:.2f} GB | "
            f"Top-1={kl_p1[arm]['top1_match']}, KL={kl_p1[arm]['mean_kl']:.5f}",
            flush=True,
        )
    print_cmp("PHASE 1: UNIFORM 4-BIT vs MIXED 4/6/8 + GAUGE (T=3 + LoopCD)", "4bit", u4, "Mixed468+Gauge", mx)
    (out_dir / "summary_phase1.json").write_text(
        json.dumps({"ref_8bit": ref8, "uniform_4bit": u4, "mixed468_gauged": mx, "kl_vs_8bit": kl_p1}, indent=2) + "\n"
    )

    # ---------------- PHASE 2: Ternary Bonsai 2.5 27B ----------------
    bonsai_root = root / "runs" / "bonsai_exp"
    bonsai_base = bonsai_root / "Ternary-Bonsai-2.5-27B-mlx-2bit"
    if not (bonsai_base / "model.safetensors").is_file():
        print("\n[Bonsai] Pulling prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit (~5.9 GB trunk)...", flush=True)
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        snapshot_download(
            repo_id="prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit",
            local_dir=str(bonsai_base),
            ignore_patterns=["mtp/*"],
        )

    ckpt = root / "runs/v3_bugopt/v31_recovery/ckpt_200.safetensors"
    if not ckpt.is_file():
        ckpt = root / "runs/v31_recovery/ckpt_200.safetensors"
    mtp = root / "runs/v31_recovery/model-mtp-v3.safetensors"
    exporter = root / "scripts/export_mlx_serve_pack.py"

    b_packs = {}
    for name, passes, omega in (
        ("bonsai_T1_stock", 1, 0.0),
        ("bonsai_T2_looped", 2, 0.0),
        ("bonsai_T3_loopcd", 3, 0.15),
    ):
        out_p = bonsai_root / f"pack_{name}"
        subprocess.run(
            [
                sys.executable,
                str(exporter),
                "--base-model",
                str(bonsai_base),
                "--checkpoint",
                str(ckpt),
                "--mtp",
                str(mtp),
                "--num-passes",
                str(passes),
                "--loop-cd-omega",
                str(omega),
                "--out",
                str(out_p),
            ],
            check=True,
        )
        b_packs[name] = out_p

    b_t1 = run_arm("bonsai_T1_stock", b_packs["bonsai_T1_stock"], tok, questions)
    b_t2 = run_arm("bonsai_T2_looped", b_packs["bonsai_T2_looped"], tok, questions)
    b_t3 = run_arm("bonsai_T3_loopcd", b_packs["bonsai_T3_loopcd"], tok, questions)

    kl_b = {
        arm: kl_vs(ref_lp, json.loads((out_dir / arm / "logprobs_72.json").read_text()))
        for arm in ("bonsai_T1_stock", "bonsai_T2_looped", "bonsai_T3_loopcd")
    }
    print("\n[PHASE 2 BONSAI 2.5 27B (1.76 bpw TERNARY HADAMARD) SPEED & KL]", flush=True)
    for arm, d in (("bonsai_T1_stock", b_t1), ("bonsai_T2_looped", b_t2), ("bonsai_T3_loopcd", b_t3)):
        print(
            f"  {arm:17s} : {d['speed']['single_stream_tok_per_s']:.2f} tok/s | RSS {d['speed']['rss_gb']:.2f} GB | "
            f"vs Qwen8bit Top-1={kl_b[arm]['top1_match']}, KL={kl_b[arm]['mean_kl']:.5f}",
            flush=True,
        )
    print_cmp("PHASE 2A: BONSAI T=1 (STOCK) vs BONSAI T=2 (LOOPED v3.1)", "Bonsai-T1", b_t1, "Bonsai-T2", b_t2)
    print_cmp("PHASE 2B: BONSAI T=1 (STOCK) vs BONSAI T=3+LoopCD (LOOPED v3.1)", "Bonsai-T1", b_t1, "Bonsai-T3+CD", b_t3)
    (out_dir / "summary_all.json").write_text(
        json.dumps(
            {
                "ref_8bit": ref8,
                "uniform_4bit": u4,
                "mixed468_gauged": mx,
                "bonsai_T1_stock": b_t1,
                "bonsai_T2_looped": b_t2,
                "bonsai_T3_loopcd": b_t3,
                "kl_vs_8bit": {**kl_p1, **kl_b},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
