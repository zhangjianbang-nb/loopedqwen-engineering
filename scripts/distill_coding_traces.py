"""Generate on-policy verified coding + concise <think> traces from Qwen3.8-27B.

Supports three high-throughput engines via ``--engine {batch,api,mtp}``:
  1. ``batch`` (Default, 15x-30x faster on Apple Silicon, zero extra setup):
     Uses ``mlx_lm.generate.BatchGenerator`` continuous batching (default
     ``--batch-size 16``) so all 16 concurrent sequences share a single 29 GB
     weight read per token step (~180-260+ tok/s on M1 Ultra vs ~8 tok/s at B=1),
     streaming verified traces to disk as each sequence finishes and stopping
     immediately once ``--target-kept`` is reached.
  2. ``api`` (External server / cloud GPU / dflash-mlx / llama-server / vLLM):
     Fires ``--concurrency 16`` parallel requests against any OpenAI-compatible
     ``/v1/chat/completions`` endpoint (supporting both ``reasoning_content`` and
     ``<think>...</think>``), verifying unit tests locally before keeping traces.
  3. ``mtp`` (Single-stream lossless BF16 MTP speculative decoding):
     Uses ``speculative.mtp_speculative_stream`` with ``--think-cap``.

Resumes from existing ``--out`` JSONL by default so verified traces are never lost.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.coding_tasks import (
    build_coding_split,
    load_external_coding_dataset,
    run_code_tests,
)

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_python_code(text: str) -> str:
    matches = CODE_BLOCK_RE.findall(text)
    return matches[-1].strip() if matches else text.strip()


def split_think(text: str, thinking_enabled: bool = True) -> tuple[Optional[str], str]:
    if "</think>" in text:
        before, _, after = text.rpartition("</think>")
        reasoning = before.replace("<think>", "").strip()
        return reasoning, after.strip()
    if "<think>" in text or thinking_enabled:
        return text.replace("<think>", "").strip(), ""
    return None, text.strip()


def compact_reasoning(reasoning: Optional[str], max_chars: int = 1600) -> Optional[str]:
    """Trim redundant backtracking paragraphs while keeping core invariant checks."""
    if not reasoning:
        return None
    if len(reasoning) <= max_chars:
        return reasoning
    paras = [p.strip() for p in reasoning.split("\n\n") if p.strip()]
    if len(paras) <= 2:
        return reasoning[:max_chars].rsplit("\n", 1)[0].strip()
    kept = [paras[0]]
    tail_budget = max_chars - len(paras[0]) - 4
    tail: list[str] = []
    used = 0
    for p in reversed(paras[1:]):
        if used + len(p) + 2 > tail_budget and tail:
            break
        tail.append(p)
        used += len(p) + 2
    kept.extend(reversed(tail))
    return "\n\n".join(kept)


def verify_and_record(
    item: dict,
    reasoning: Optional[str],
    answer: str,
    max_think_chars: int,
) -> tuple[Optional[dict], str]:
    if not answer:
        return None, "no_answer"
    if item.get("tests"):
        code = extract_python_code(answer)
        if not run_code_tests(code, item["tests"]):
            return None, "test_fail"
    rec = {
        "task": "code_distilled",
        "prompt": item["prompt"],
        "reasoning": compact_reasoning(reasoning, max_think_chars),
        "answer": answer,
    }
    return rec, "ok"


def _decode_pipelined_fallback(
    model,
    prompt_ids: list[int],
    max_tokens: int,
    eos_ids: set[int],
    think_end_ids: Optional[list[int]] = None,
    think_cap: Optional[int] = None,
) -> list[int]:
    """Async-pipelined B=1 greedy decode fallback."""
    import mlx.core as mx

    cache = model.make_cache()
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
    nxt = mx.argmax(logits[:, -1:], axis=-1)
    mx.async_eval(nxt)

    out_ids: list[int] = []
    think_closed = not bool(think_end_ids)
    end_seq = list(think_end_ids) if think_end_ids else []

    while len(out_ids) < max_tokens:
        tid = int(nxt.item())
        if tid in eos_ids:
            break
        out_ids.append(tid)
        if not think_closed and end_seq and out_ids[-len(end_seq) :] == end_seq:
            think_closed = True
        if len(out_ids) >= max_tokens:
            break
        if (
            not think_closed
            and think_cap is not None
            and len(out_ids) >= think_cap
            and end_seq
            and len(out_ids) + len(end_seq) < max_tokens
        ):
            think_closed = True
            inj = mx.array([[tid, *end_seq]], dtype=mx.int32)
            logits = model(inj, cache=cache)
            out_ids.extend(end_seq)
            nxt = mx.argmax(logits[:, -1:], axis=-1)
            mx.async_eval(nxt)
            continue

        logits = model(nxt, cache=cache)
        nxt = mx.argmax(logits[:, -1:], axis=-1)
        mx.async_eval(nxt)

    return out_ids


class BatchThinkCapProcessor:
    """Zero-sync per-sequence logits processor for ``BatchGenerator``.

    Runs in pure lazy MLX (zero ``.item()`` host syncs): returns ``logits``
    untouched in O(1) Python for all steps outside ``[cap, cap + len(end_seq))``,
    and at ``cap`` force-emits ``</think>\\n\\n`` *only* if ``</think>`` has not
    already appeared in the prior generated tokens.
    """

    def __init__(self, end_seq: list[int], think_cap: int):
        self.end_seq = list(end_seq)
        self.end_think_id = int(end_seq[0])
        self.cap = int(think_cap)
        self.cap_end = self.cap + len(self.end_seq)
        self.gen_step = 0

    def __call__(self, tokens, logits):
        import mlx.core as mx

        step = self.gen_step
        self.gen_step += 1
        if step < self.cap or step >= self.cap_end:
            return logits
        k = step - self.cap
        n = tokens.shape[0]
        start = max(0, n - (self.cap + k))
        end = n - k if k > 0 else n
        prior_gen = tokens[start:end]
        already_closed = mx.any(prior_gen == self.end_think_id)
        forced = mx.full(logits.shape, -1e9, dtype=logits.dtype)
        forced = forced.at[:, self.end_seq[k]].add(2e9)
        return mx.where(already_closed, logits, forced)


def _run_batch_engine(
    args,
    pending_items: list[tuple[int, dict]],
    total_pool: int,
    fh,
    kept: int,
    target_goal: int,
    seen_prompts: set[str],
) -> int:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.sample_utils import make_sampler

    gen_mod = importlib.import_module("mlx_lm.generate")
    BatchGenerator = gen_mod.BatchGenerator

    mx.set_cache_limit(4 * 1024**3)
    model, tok = load(args.model)
    model.eval()
    eos_ids = list(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
    sampler = make_sampler(temp=args.temp)

    think_cap = getattr(args, "think_cap", 0) or 0
    think_end_seq = (
        tok.encode("</think>\n\n", add_special_tokens=False)
        if think_cap > 0 and hasattr(tok, "encode")
        else None
    )

    bg = BatchGenerator(
        model,
        max_tokens=args.max_tokens,
        stop_tokens=[[t] for t in eos_ids],
        sampler=sampler,
        completion_batch_size=args.batch_size,
        prefill_batch_size=min(4, args.batch_size),
    )

    print(
        f"[distill:batch] Running continuous batching (batch_size={args.batch_size}, "
        f"effort={args.effort}, think_cap={think_cap or 'none'}, max_tokens={args.max_tokens})",
        flush=True,
    )

    queue_pos = 0
    max_inflight = max(args.batch_size, args.batch_size + 2)
    uid_meta: dict[Any, tuple[int, dict]] = {}
    uid_tokens: dict[Any, list[int]] = {}
    emitted_total = 0
    t0 = time.time()

    def _enqueue_up_to_cap():
        nonlocal queue_pos
        to_prompts: list[list[int]] = []
        to_items: list[tuple[int, dict]] = []
        while (
            queue_pos < len(pending_items)
            and len(uid_meta) + len(to_prompts) < max_inflight
        ):
            orig_idx, item = pending_items[queue_pos]
            queue_pos += 1
            msgs = [{"role": "user", "content": item["prompt"]}]
            p_ids = tok.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                enable_thinking=True,
                reasoning_effort=args.effort,
            )
            to_prompts.append(p_ids)
            to_items.append((orig_idx, item))
        if to_prompts:
            procs = (
                [[BatchThinkCapProcessor(think_end_seq, think_cap)] for _ in to_prompts]
                if think_end_seq
                else None
            )
            uids = bg.insert(
                to_prompts,
                [args.max_tokens] * len(to_prompts),
                logits_processors=procs,
            )
            for uid, meta in zip(uids, to_items):
                uid_meta[uid] = meta
                uid_tokens[uid] = []

    try:
        _enqueue_up_to_cap()
        while uid_meta and kept < target_goal:
            responses = bg.next_generated()
            if not responses:
                break
            emitted_total += len(responses)
            for r in responses:
                if r.uid not in uid_tokens:
                    continue
                if r.finish_reason != "stop":
                    uid_tokens[r.uid].append(r.token)
                if r.finish_reason is not None:
                    orig_idx, item = uid_meta.pop(r.uid)
                    out_ids = uid_tokens.pop(r.uid)
                    raw_text = tok.decode(out_ids)
                    reasoning, answer = split_think(raw_text, thinking_enabled=True)
                    rec, status = verify_and_record(
                        item, reasoning, answer, args.max_think_chars
                    )
                    elapsed = max(1e-3, time.time() - t0)
                    agg_tps = emitted_total / elapsed
                    if rec is not None:
                        fh.write(json.dumps(rec) + "\n")
                        seen_prompts.add(item["prompt"])
                        kept += 1
                        print(
                            f"[{orig_idx + 1}/{total_pool}] KEPT kept={kept}/{target_goal} "
                            f"tokens={len(out_ids)} batch_tps={agg_tps:.1f} tok/s "
                            f"elapsed={elapsed:.1f}s",
                            flush=True,
                        )
                    else:
                        print(
                            f"[{orig_idx + 1}/{total_pool}] SKIP({status}) kept={kept}/{target_goal} "
                            f"tokens={len(out_ids)} batch_tps={agg_tps:.1f} tok/s "
                            f"elapsed={elapsed:.1f}s",
                            flush=True,
                        )
                    if kept >= target_goal:
                        break
            if kept < target_goal:
                _enqueue_up_to_cap()
    finally:
        bg.close()
        mx.clear_cache()

    return kept


def _call_chat_api(
    api_url: str,
    api_key: Optional[str],
    api_model: Optional[str],
    prompt: str,
    effort: str,
    max_tokens: int,
    temp: float,
    timeout: float,
) -> tuple[Optional[str], str, int]:
    endpoint = api_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        if not endpoint.endswith("/v1"):
            endpoint = endpoint + "/v1"
        endpoint = endpoint + "/chat/completions"

    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": effort,
        },
    }
    if api_model:
        payload["model"] = api_model

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    choice = data["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    comp_tokens = int(data.get("usage", {}).get("completion_tokens", 0))
    if reasoning is not None:
        return str(reasoning).strip(), str(content).strip(), comp_tokens
    if "</think>" in content or "<think>" in content:
        r, a = split_think(content, thinking_enabled=True)
        return r, a, comp_tokens
    return None, str(content).strip(), comp_tokens


def _run_api_engine(
    args,
    pending_items: list[tuple[int, dict]],
    total_pool: int,
    fh,
    kept: int,
    target_goal: int,
    seen_prompts: set[str],
) -> int:
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    workers = max(1, args.concurrency)
    print(
        f"[distill:api] Querying {args.api_url} with concurrency={workers} "
        f"(model={args.api_model or 'server-default'}, effort={args.effort})",
        flush=True,
    )
    t0 = time.time()
    comp_total = 0
    queue_iter = iter(pending_items)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        in_flight: dict[concurrent.futures.Future, tuple[int, dict]] = {}

        def _fill():
            while len(in_flight) < workers * 2:
                try:
                    orig_idx, item = next(queue_iter)
                except StopIteration:
                    break
                fut = pool.submit(
                    _call_chat_api,
                    args.api_url,
                    api_key,
                    args.api_model,
                    item["prompt"],
                    args.effort,
                    args.max_tokens,
                    args.temp,
                    args.api_timeout,
                )
                in_flight[fut] = (orig_idx, item)

        _fill()
        while in_flight and kept < target_goal:
            done, _ = concurrent.futures.wait(
                in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                orig_idx, item = in_flight.pop(fut)
                try:
                    reasoning, answer, comp_toks = fut.result()
                except Exception as exc:
                    print(
                        f"[{orig_idx + 1}/{total_pool}] SKIP(api_err: {exc}) kept={kept}/{target_goal}",
                        flush=True,
                    )
                    continue
                comp_total += comp_toks
                elapsed = max(1e-3, time.time() - t0)
                tps = comp_total / elapsed if comp_total else 0.0
                rec, status = verify_and_record(
                    item, reasoning, answer, args.max_think_chars
                )
                if rec is not None and kept < target_goal:
                    fh.write(json.dumps(rec) + "\n")
                    seen_prompts.add(item["prompt"])
                    kept += 1
                    print(
                        f"[{orig_idx + 1}/{total_pool}] KEPT kept={kept}/{target_goal} "
                        f"tokens={comp_toks} api_tps={tps:.1f} tok/s elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                else:
                    print(
                        f"[{orig_idx + 1}/{total_pool}] SKIP({status}) kept={kept}/{target_goal} "
                        f"tokens={comp_toks} api_tps={tps:.1f} tok/s elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                if kept >= target_goal:
                    for pending_fut in in_flight:
                        pending_fut.cancel()
                    break
            if kept < target_goal:
                _fill()

    return kept


def _run_mtp_engine(
    args,
    pending_items: list[tuple[int, dict]],
    total_pool: int,
    fh,
    kept: int,
    target_goal: int,
    seen_prompts: set[str],
) -> int:
    import mlx.core as mx
    from mlx_lm import load
    from looped_qwen38 import LoopConfig, LoopedQwen38
    from speculative import (
        SpecDecodeStats,
        attach_mtp,
        mtp_speculative_stream,
        resolve_mtp_file,
    )

    mx.set_cache_limit(2 * 1024**3)
    base, tok = load(args.model)
    base.eval()
    eos_ids = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
    eos_list = list(eos_ids)
    think_end_ids = (
        tok.encode("</think>\n\n", add_special_tokens=False)
        if args.think_cap and args.think_cap > 0
        else None
    )
    eff_think_cap = args.think_cap if (args.think_cap and args.think_cap > 0) else None

    mtp_model: Optional[LoopedQwen38] = None
    if not args.no_mtp:
        mtp_file = resolve_mtp_file(args.model, args.mtp_weights)
        if mtp_file is not None:
            mtp_model = LoopedQwen38(
                base,
                LoopConfig(
                    num_passes=1,
                    lora_rank=0,
                    coda_lora_rank=0,
                    per_pass_conditioning=False,
                ),
            )
            attach_mtp(mtp_model, mtp_weights_path=mtp_file, freeze_pretrained=True)
            mtp_model.eval()
            print(f"[distill:mtp] Loaded BF16 MTP head ({mtp_file})", flush=True)

    t0 = time.time()
    for orig_idx, item in pending_items:
        if kept >= target_goal:
            break
        item_t0 = time.time()
        msgs = [{"role": "user", "content": item["prompt"]}]
        ids = tok.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            enable_thinking=True,
            reasoning_effort=args.effort,
        )
        stats = SpecDecodeStats()
        if mtp_model is not None:
            out_ids = [
                s.token
                for s in mtp_speculative_stream(
                    mtp_model,
                    ids,
                    max_tokens=args.max_tokens,
                    num_draft=args.num_draft_tokens,
                    eos_token_ids=eos_list,
                    think_end_tokens=think_end_ids,
                    think_cap=eff_think_cap,
                    stats_out=stats,
                )
            ]
        else:
            out_ids = _decode_pipelined_fallback(
                base,
                ids,
                max_tokens=args.max_tokens,
                eos_ids=eos_ids,
                think_end_ids=think_end_ids,
                think_cap=eff_think_cap,
            )
        mx.clear_cache()

        dt = max(1e-3, time.time() - item_t0)
        tok_s = len(out_ids) / dt
        mtp_note = f" acc={stats.acceptance_rate:.0%}" if mtp_model is not None else ""
        raw_text = tok.decode(out_ids)
        reasoning, answer = split_think(raw_text, thinking_enabled=True)
        rec, status = verify_and_record(
            item, reasoning, answer, args.max_think_chars
        )
        if rec is not None:
            fh.write(json.dumps(rec) + "\n")
            seen_prompts.add(item["prompt"])
            kept += 1
            print(
                f"[{orig_idx + 1}/{total_pool}] KEPT kept={kept}/{target_goal} "
                f"tokens={len(out_ids)} ({tok_s:.1f} tok/s{mtp_note}) "
                f"item={dt:.1f}s total={time.time() - t0:.1f}s",
                flush=True,
            )
        else:
            print(
                f"[{orig_idx + 1}/{total_pool}] SKIP({status}) kept={kept}/{target_goal} "
                f"tokens={len(out_ids)} ({tok_s:.1f} tok/s{mtp_note}) item={dt:.1f}s",
                flush=True,
            )

    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--engine",
        choices=["batch", "api", "mtp"],
        default=None,
        help="Execution engine: 'batch' (MLX BatchGenerator, default), 'api' (OpenAI endpoint), or 'mtp' (B=1 MTP)",
    )
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--batch-size", type=int, default=8, help="Concurrent batch size for --engine batch (8 hits M1 Ultra DeltaNet sweet spot)")
    ap.add_argument("--api-url", default=None, help="OpenAI-compatible base URL (auto-selects --engine api)")
    ap.add_argument("--api-model", default=None, help="Model ID to send to --api-url")
    ap.add_argument("--api-key", default=None, help="Bearer token for --api-url (or set OPENAI_API_KEY)")
    ap.add_argument("--concurrency", type=int, default=16, help="Parallel HTTP workers for --engine api")
    ap.add_argument("--api-timeout", type=float, default=300.0)
    ap.add_argument("--mtp-weights", default=None, help="Optional explicit MTP safetensors path")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--num-draft-tokens", type=int, default=1)
    ap.add_argument("--prompts", default=None, help="Optional external prompt JSONL/Parquet")
    ap.add_argument("--n", type=int, default=300, help="Candidate prompt pool size")
    ap.add_argument(
        "--target-kept",
        type=int,
        default=100,
        help="Stop once this many verified traces are on disk (0 = run all --n prompts)",
    )
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--effort", choices=["low", "medium", "xhigh"], default="low")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--think-cap", type=int, default=256, help="Gracefully close </think> at N generated tokens in batch and mtp modes (0 disables)")
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--max-think-chars", type=int, default=1600)
    ap.add_argument("--no-resume", action="store_true", help="Overwrite --out instead of resuming")
    ap.add_argument("--out", default="data/distilled_coding.jsonl")
    args = ap.parse_args()

    engine = args.engine or ("api" if args.api_url else "batch")
    if engine == "api" and not args.api_url:
        ap.error("--engine api requires --api-url")

    if args.prompts:
        source_items = load_external_coding_dataset(args.prompts, limit=args.n)
    else:
        source_items = build_coding_split("train", args.n, seed=args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_prompts: set[str] = set()
    kept = 0
    file_mode = "w"
    if not args.no_resume and out_path.exists():
        with out_path.open("r") as existing_fh:
            for line in existing_fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if "prompt" in row:
                        seen_prompts.add(row["prompt"])
                        kept += 1
                except json.JSONDecodeError:
                    continue
        file_mode = "a"
        if kept:
            print(
                f"[distill] Resuming with {kept} existing verified traces in {out_path}",
                flush=True,
            )

    target_goal = args.target_kept if args.target_kept > 0 else len(source_items)
    if kept >= target_goal:
        print(
            f"[distill] Already have {kept} >= {target_goal} verified traces -> {out_path}",
            flush=True,
        )
        return

    pending_items = [
        (idx, item)
        for idx, item in enumerate(source_items)
        if item["prompt"] not in seen_prompts
    ]

    with out_path.open(file_mode, buffering=1) as fh:
        if engine == "batch":
            kept = _run_batch_engine(
                args,
                pending_items,
                len(source_items),
                fh,
                kept,
                target_goal,
                seen_prompts,
            )
        elif engine == "api":
            kept = _run_api_engine(
                args,
                pending_items,
                len(source_items),
                fh,
                kept,
                target_goal,
                seen_prompts,
            )
        else:
            kept = _run_mtp_engine(
                args,
                pending_items,
                len(source_items),
                fh,
                kept,
                target_goal,
                seen_prompts,
            )

    print(f"distilled {kept} verified coding traces -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
