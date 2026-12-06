"""Paired coding & invariant-preservation evaluation with sandboxed unit tests.

Compares stock Qwen3.8 vs Looped Qwen3.8 across depths ``T=1,2,3,4`` and
reasoning modes (``off``, ``low``, ``medium``, ``xhigh``), optionally measuring
MTP self-speculative throughput and acceptance rate on identical items.

Usage:
  python scripts/eval_coding.py --passes 1,2,3 --n 100 \
      --checkpoint runs/v2_coder/ckpt_2000.safetensors --thinking --effort medium
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from data.coding_tasks import build_coding_split, run_code_tests
from looped_qwen38 import LoopConfig, LoopedQwen38
from speculative import attach_mtp, mtp_speculative_generate, resolve_mtp_file

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_candidate_code(text: str, thinking: bool) -> str | None:
    if "</think>" in text:
        _, _, body = text.rpartition("</think>")
    elif thinking or "<think>" in text:
        return None
    else:
        body = text
    blocks = CODE_BLOCK_RE.findall(body)
    if blocks:
        return blocks[-1].strip()
    stripped = body.strip()
    return stripped if stripped.startswith("def ") else None


def decode_standard(model, tokens: mx.array, T: int, max_tokens: int, eos_ids: set[int]):
    cache = (
        model.make_loop_cache(T)
        if hasattr(model, "make_loop_cache")
        else model.make_cache()
    )
    kw = {"num_passes": T} if hasattr(model, "make_loop_cache") else {}
    logits = model(tokens, cache=cache, **kw)
    cur = logits[:, -1:]
    out_ids: list[int] = []
    finish = "length"
    for step in range(max_tokens):
        nxt = mx.argmax(cur, axis=-1)
        mx.eval(nxt)
        tid = int(nxt.item())
        if tid in eos_ids:
            finish = "stop"
            break
        out_ids.append(tid)
        if step + 1 < max_tokens:
            logits = model(nxt, cache=cache, **kw)
            cur = logits[:, -1:]
    return out_ids, finish, None


def run_batch_depth(
    model,
    T: int,
    work_items: list[tuple[int, list[int]]],
    *,
    max_tokens: int,
    eos_ids: list[int],
    think_end_seq: list[int] | None,
    think_cap: int | None,
    batch_size: int = 8,
):
    """Exact bit-identical continuous batching (prefill_batch_size=1 avoids DeltaNet padding leakage)."""
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler
    from scripts.distill_coding_traces import BatchThinkCapProcessor

    if not work_items:
        return {}
    model.cfg.num_passes = T
    bg = BatchGenerator(
        model,
        max_tokens=max_tokens,
        stop_tokens=[[t] for t in eos_ids],
        sampler=make_sampler(temp=0.0),
        completion_batch_size=min(batch_size, len(work_items)),
        prefill_batch_size=1,
    )
    p_list = [p for _, p in work_items]
    idx_list = [i for i, _ in work_items]
    procs = (
        [[BatchThinkCapProcessor(think_end_seq, think_cap)] for _ in p_list]
        if (think_end_seq and think_cap)
        else None
    )
    t0 = time.perf_counter()
    uids = bg.insert(p_list, [max_tokens] * len(p_list), logits_processors=procs)
    uid_to_idx = dict(zip(uids, idx_list))
    uid_toks: dict[int, list[int]] = {u: [] for u in uids}
    results: dict[int, tuple[list[int], str, float]] = {}
    try:
        while uid_to_idx:
            resps = bg.next_generated()
            if not resps:
                break
            for r in resps:
                if r.uid not in uid_toks:
                    continue
                if r.finish_reason != "stop":
                    uid_toks[r.uid].append(r.token)
                if r.finish_reason is not None:
                    i_idx = uid_to_idx.pop(r.uid)
                    toks = uid_toks.pop(r.uid)
                    results[i_idx] = (toks, r.finish_reason, time.perf_counter() - t0)
    finally:
        bg.close()
        mx.clear_cache()
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--passes", default="1,2")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--effort", choices=["low", "medium", "xhigh"], default="low")
    ap.add_argument("--engine", choices=["batch", "standard", "mtp"], default="batch",
                    help="batch (default, BatchGenerator continuous batching), standard (B=1), or mtp (B=1 speculative)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--interleave-block", type=int, default=16,
                    help="Interleave blocks of K items across all --passes for live paired scoreboards")
    ap.add_argument("--mtp", action="store_true", help="Decode using native MTP speculation (sets --engine mtp)")
    ap.add_argument("--mtp-weights", default=None)
    ap.add_argument("--think-cap", type=int, default=1024)
    ap.add_argument("--tag", default="coding_eval")
    ap.add_argument("--out", default=None, help="Explicit output directory (overrides --tag)")
    args = ap.parse_args()
    if args.mtp:
        args.engine = "mtp"

    from mlx_lm import load

    items = build_coding_split(args.split, args.n)
    base, tok = load(args.model)
    base.eval()
    eos_ids = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
    passes = [int(x) for x in args.passes.split(",")]

    if args.checkpoint:
        meta_file = Path(args.checkpoint).with_suffix(".json")
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text())
            cfg = LoopConfig.from_metadata(meta, num_passes=max(passes))
        else:
            cfg = LoopConfig(num_passes=max(passes))
        model = LoopedQwen38(base, cfg)
        model.load_adapters(args.checkpoint, strict=False)
    else:
        model = LoopedQwen38(base, LoopConfig(num_passes=max(passes)))

    if args.mtp:
        mtp_file = resolve_mtp_file(args.model, args.mtp_weights)
        if mtp_file is None:
            raise FileNotFoundError("MTP weights not found; pass --mtp-weights")
        attach_mtp(model, mtp_weights_path=mtp_file, freeze_pretrained=True)

    model.eval()
    think_end = (
        tok.encode("</think>\n\n", add_special_tokens=False)
        if args.thinking and args.think_cap
        else None
    )

    out_dir = Path(args.out) if args.out else (Path("runs") / args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "coding_results.jsonl"

    if args.engine == "batch":
        done: dict[tuple[int, int], dict] = {}
        wall_by_T = {T: 0.0 for T in passes}
        toks_by_T = {T: 0 for T in passes}
        with out_file.open("w", buffering=1) as fh:
            for b_start in range(0, len(items), args.interleave_block):
                b_end = min(len(items), b_start + args.interleave_block)
                for T in passes:
                    work = [
                        (
                            i,
                            list(
                                tok.apply_chat_template(
                                    [{"role": "user", "content": items[i]["prompt"]}],
                                    add_generation_prompt=True,
                                    enable_thinking=bool(args.thinking),
                                    reasoning_effort=args.effort,
                                )
                            ),
                        )
                        for i in range(b_start, b_end)
                    ]
                    t_blk = time.perf_counter()
                    res = run_batch_depth(
                        model,
                        T,
                        work,
                        max_tokens=args.max_tokens,
                        eos_ids=list(eos_ids),
                        think_end_seq=think_end,
                        think_cap=args.think_cap if args.thinking else None,
                        batch_size=args.batch_size,
                    )
                    dt_blk = time.perf_counter() - t_blk
                    blk_toks = sum(len(v[0]) for v in res.values())
                    wall_by_T[T] += dt_blk
                    toks_by_T[T] += blk_toks
                    agg_tps = blk_toks / max(1e-6, dt_blk)
                    for i in sorted(res):
                        out_ids, finish, elapsed = res[i]
                        text = tok.decode(out_ids)
                        code = extract_candidate_code(text, args.thinking)
                        passed = bool(code and run_code_tests(code, items[i]["tests"]))
                        row = {
                            "T": T,
                            "i": i,
                            "subtask": items[i]["subtask"],
                            "passed": passed,
                            "finish": finish,
                            "tokens": len(out_ids),
                            "seconds": elapsed,
                            "tok_per_s": agg_tps,
                            "mtp_accept": None,
                        }
                        done[(T, i)] = row
                        fh.write(json.dumps(row) + "\n")
                    t_done = [done[(T, j)] for j in range(b_end)]
                    n_ok = sum(r["passed"] for r in t_done)
                    print(
                        f"  T={T} block {b_start+1}..{b_end}/{len(items)} pass@1={n_ok/len(t_done):.3f} "
                        f"({agg_tps:.1f} tok/s)",
                        flush=True,
                    )
            for T in passes:
                rows_T = [done[(T, i)] for i in range(len(items))]
                n_pass = sum(r["passed"] for r in rows_T)
                caps = sum(r["finish"] == "length" for r in rows_T)
                tot_tokens = sum(r["tokens"] for r in rows_T)
                summary = {
                    "summary": True,
                    "T": T,
                    "pass_at_1": n_pass / len(items),
                    "passed": n_pass,
                    "n": len(items),
                    "cap_hits": caps,
                    "thinking": args.thinking,
                    "effort": args.effort if args.thinking else None,
                    "engine": "batch",
                    "batch_size": args.batch_size,
                    "mtp": False,
                    "mean_mtp_accept": None,
                    "tok_per_item": tot_tokens / len(items),
                    "sec_per_item": wall_by_T[T] / len(items),
                    "effective_tok_per_s": toks_by_T[T] / max(1e-6, wall_by_T[T]),
                }
                fh.write(json.dumps(summary) + "\n")
                print(json.dumps(summary), flush=True)
        return

    with out_file.open("w", buffering=1) as fh:
        for T in passes:
            n_pass = 0
            caps = 0
            tot_tokens = 0
            accept_rates = []
            t_arm = time.perf_counter()

            for i, it in enumerate(items):
                t0 = time.perf_counter()
                msgs = [{"role": "user", "content": it["prompt"]}]
                ids = tok.apply_chat_template(
                    msgs,
                    add_generation_prompt=True,
                    enable_thinking=bool(args.thinking),
                    reasoning_effort=args.effort,
                )
                if args.mtp:
                    out_ids, stats = mtp_speculative_generate(
                        model,
                        ids,
                        num_passes=T,
                        max_tokens=args.max_tokens,
                        eos_token_ids=list(eos_ids),
                        think_end_tokens=think_end,
                        think_cap=args.think_cap if args.thinking else None,
                    )
                    finish = stats.finish_reason
                    accept_rates.append(stats.acceptance_rate)
                else:
                    out_ids, finish, stats = decode_standard(
                        model, mx.array([ids]), T, args.max_tokens, eos_ids
                    )

                elapsed = time.perf_counter() - t0
                tot_tokens += len(out_ids)
                caps += int(finish == "length")
                text = tok.decode(out_ids)
                code = extract_candidate_code(text, args.thinking)
                passed = bool(code and run_code_tests(code, it["tests"]))
                n_pass += int(passed)

                row = {
                    "T": T,
                    "i": i,
                    "subtask": it["subtask"],
                    "passed": passed,
                    "finish": finish,
                    "tokens": len(out_ids),
                    "seconds": elapsed,
                    "tok_per_s": len(out_ids) / max(1e-6, elapsed),
                    "mtp_accept": stats.acceptance_rate if stats else None,
                }
                fh.write(json.dumps(row) + "\n")
                print(
                    f"  T={T} {i + 1}/{len(items)} pass@1={n_pass / (i + 1):.3f} "
                    f"{len(out_ids)} tok ({row['tok_per_s']:.1f} tok/s) {finish}",
                    flush=True,
                )

            arm_sec = time.perf_counter() - t_arm
            summary = {
                "summary": True,
                "T": T,
                "pass_at_1": n_pass / len(items),
                "passed": n_pass,
                "n": len(items),
                "cap_hits": caps,
                "thinking": args.thinking,
                "effort": args.effort if args.thinking else None,
                "mtp": args.mtp,
                "mean_mtp_accept": (
                    sum(accept_rates) / len(accept_rates) if accept_rates else None
                ),
                "tok_per_item": tot_tokens / len(items),
                "sec_per_item": arm_sec / len(items),
                "effective_tok_per_s": tot_tokens / max(1e-6, arm_sec),
            }
            fh.write(json.dumps(summary) + "\n")
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
