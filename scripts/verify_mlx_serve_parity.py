"""Verify greedy output parity + MTP acceptance + throughput between Python
`LoopedQwen38` and our custom `mlx-serve` build across T=1, 2, 3.

Mode 1 (`--dump-ref`): run Python `LoopedQwen38` (B=1 greedy, 64 tokens) on 3
prompts for T=1, 2, 3 and write reference outputs to JSON.
Mode 2 (`--check-server`): query a running `mlx-serve` for a given `--T` and
compare greedy text/prefix agreement + measure tok/s (single & concurrent).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROMPTS = [
    "Write a Python function `is_prime(n: int) -> bool` that returns True if n is prime and False otherwise. Return only a single ```python code block.",
    "Solve step by step: A train travels 120 km in 1.5 hours, then 180 km in 2.5 hours. What is its average speed in km/h? Put the final number in \\boxed{...}.",
    "Complete the following Python function. Return only a single ```python code block.\n\n```python\ndef has_close_elements(numbers: list[float], threshold: float) -> bool:\n    \"\"\"Check if in given list of numbers, are any two numbers closer to each other than given threshold.\"\"\"\n```",
]


def _post(url: str, model: str, prompt: str, max_tokens: int) -> tuple[str, int]:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = body["choices"][0]
    return choice.get("text") or "", int((body.get("usage") or {}).get("completion_tokens", 0))


def _detect_model(url: str) -> str:
    with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=30.0) as resp:
        return str(json.loads(resp.read().decode("utf-8"))["data"][0]["id"])


def dump_ref(args) -> None:
    import mlx.core as mx
    from mlx_lm import load
    from looped_qwen38 import LoopConfig, LoopedQwen38

    base, tok = load(args.model)
    base.eval()
    ckpt = Path(args.checkpoint)
    meta = json.loads(ckpt.with_suffix(".json").read_text())
    passes = [int(x) for x in args.passes.split(",")]
    model = LoopedQwen38(base, LoopConfig.from_metadata(meta, num_passes=max(passes)))
    model.load_adapters(str(ckpt), strict=True)
    model.eval()
    eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])

    rendered = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            reasoning_effort="medium",
        )
        for p in PROMPTS
    ]
    out: dict[str, list[dict]] = {}
    for T in passes:
        rows = []
        for idx, p_str in enumerate(rendered):
            ids = tok.encode(p_str, add_special_tokens=False)
            cache = model.make_loop_cache(T)
            t0 = time.perf_counter()
            lg = model(mx.array([ids]), cache=cache, num_passes=T)
            cur = lg[:, -1:]
            gen = []
            for _ in range(args.max_tokens):
                nxt = mx.argmax(cur, axis=-1)
                mx.eval(nxt)
                tid = int(nxt.item())
                if tid in eos:
                    break
                gen.append(tid)
                if len(gen) == args.max_tokens:
                    break
                cur = model(nxt, cache=cache, num_passes=T)[:, -1:]
            dt = time.perf_counter() - t0
            txt = tok.decode(gen)
            rows.append({"i": idx, "prompt": p_str, "tokens": gen, "text": txt, "tps": len(gen) / max(1e-6, dt)})
            print(f"[py ref] T={T} p={idx} n={len(gen)} {len(gen)/max(1e-6,dt):.1f} tok/s | {txt[:70]!r}", flush=True)
        out[str(T)] = rows
    Path(args.ref_file).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.ref_file}")


def check_server(args) -> None:
    ref = json.loads(Path(args.ref_file).read_text())
    rows = ref[str(args.T)]
    mid = _detect_model(args.server)
    print(f"[mlx-serve check] model={mid} T={args.T} max_tokens={args.max_tokens}", flush=True)
    exact = 0
    for r in rows:
        t0 = time.perf_counter()
        got, n_toks = _post(args.server, mid, r["prompt"], args.max_tokens)
        dt = time.perf_counter() - t0
        ref_txt = r["text"]
        # Common prefix length
        pref = 0
        for a, b in zip(ref_txt, got):
            if a != b:
                break
            pref += 1
        same = got == ref_txt
        exact += int(same)
        print(
            f"  p={r['i']}: exact={same} prefix={pref}/{len(ref_txt)} "
            f"({n_toks} tok in {dt:.2f}s = {n_toks/max(1e-6,dt):.1f} tok/s)",
            flush=True,
        )
        if not same:
            print(f"    REF: {ref_txt[max(0,pref-20):pref+60]!r}")
            print(f"    GOT: {got[max(0,pref-20):pref+60]!r}")

    # Quick concurrency=8 throughput benchmark
    if args.bench_conc > 1:
        t0 = time.perf_counter()
        prompts_batch = [rows[k % len(rows)]["prompt"] for k in range(args.bench_conc)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.bench_conc) as ex:
            res = list(ex.map(lambda p: _post(args.server, mid, p, args.max_tokens), prompts_batch))
        dt = time.perf_counter() - t0
        tot_toks = sum(n for _, n in res)
        print(
            f"  [conc={args.bench_conc}] {tot_toks} tok in {dt:.2f}s = {tot_toks/max(1e-6,dt):.1f} agg tok/s",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump-ref", action="store_true")
    ap.add_argument("--check-server", action="store_true")
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--checkpoint", default="runs/v2_coder/ckpt_600.safetensors")
    ap.add_argument("--passes", default="1,2,3")
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--server", default="http://127.0.0.1:11234")
    ap.add_argument("--ref-file", default="runs/v2_coder/mlx_serve_parity_ref.json")
    ap.add_argument("--bench-conc", type=int, default=8)
    args = ap.parse_args()
    if args.dump_ref:
        dump_ref(args)
    if args.check_server:
        check_server(args)


if __name__ == "__main__":
    main()
