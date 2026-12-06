#!/usr/bin/env python3
"""Stage 2 — vLLM-Accelerated Outcome-Verified RLVR (GSPO + T=1 KL + LoopMTP)
for Looped Qwen3.8-27B v3 (`v3_bugopt`).

Combines `vllm_looped_qwen38` (`1,200+ tok/s` batched CUDA rollout generation) with
`LoopedQwen38` MLX-CUDA training in two isolated phases so PyTorch/vLLM and MLX never
compete for GPU memory:

  * Phase 1 (`--phase rollouts`, run under `/opt/vllm/bin/python`):
    1. Loads `rlvr_pool.jsonl` (unit-tested KodCode / LeetCode / MBPP-train tasks,
       zero-contamination deduped against all 3,929 public benchmark prompts) PLUS
       subprocess-verified multi-condition bug-repair tasks (`_gen_multifile_bugfix`).
    2. Probes Stock `T=1` greedy on the sampled prompts (~2 min) to identify hard
       tasks where Stock `T=1` fails (`pass_t1 == False`).
    3. Generates `G=6` on-policy group rollouts per prompt across `T=2` (70%) and
       `T=3` (30%), covering both `<think>` (75%) and Direct `enable_thinking=False` (25%).
    4. Executes every candidate solution in an isolated Python subprocess (`timeout=3.5s`)
       and computes leave-one-out RLOO / GSPO advantages with:
         - `+1.00` unit-test pass reward
         - `+0.30` depth-contrastive bonus (`T=2/3` passes where `T=1` failed)
         - `+0.08` clean-stop bonus (`finish == "stop"` when `passed`)
         - `-0.25` premature-`<think>` compression penalty (`<350` chars & failed)

  * Phase 2 (`--phase update`, run under MLX-CUDA `python3`):
    1. Warm-starts `LoopedQwen38` from `stage1b_4k/ckpt_600.safetensors`.
    2. Pre-computes exact reference Stage 1B sequence NLL `old_ce` (`no_grad`, ~2.5 min).
    3. Optimizes Qwen's clipped Group Sequence Policy Optimization (GSPO) surrogate:
         `ratio = exp(clip(old_ce - ce_theta, -2, 2))`
         `L_GSPO = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) + 0.5 * beta * (old_ce - ce_theta)^2`
       jointly with `T=1` top-K sparse KL anchoring (`--lam-kl 0.20`), `LoopMTP`
       supervision (`--lam-mtp 0.12`), and 20% retention steps (`DFlash2` + `GSM8K`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "vllm_looped_qwen38"))


def _extract_last_boxed_int(text: str) -> Optional[int]:
    import re as _re

    boxes = _re.findall(r"\\boxed\{\s*([-+]?\d[\d,]*)\s*\}", text)
    if not boxes:
        boxes = _re.findall(r"(?:final answer|answer is)[:\s]+([-+]?\d[\d,]*)", text, flags=_re.I)
    if not boxes:
        return None
    try:
        return int(boxes[-1].replace(",", "").strip())
    except Exception:
        return None


def verify_rlvr_item(problem: dict, raw_text: str, thinking: bool, timeout_s: float = 3.5) -> Tuple[bool, str]:
    from distill_v3_direct import extract_python_code, verify_problem_solution

    if thinking:
        if "</think>" not in raw_text:
            return False, "unclosed_think"
        body = raw_text.rpartition("</think>")[2]
    else:
        body = raw_text.rpartition("</think>")[2] if "</think>" in raw_text else raw_text

    harness = problem.get("harness", "")
    if harness == "math_boxed":
        pred = _extract_last_boxed_int(body)
        if pred is None:
            return False, "no_boxed_int"
        ok = int(pred) == int(problem["answer"])
        return ok, ("ok" if ok else f"math_mismatch:{pred}!={problem['answer']}")

    if harness == "invoice_tools":
        ok = _grade_invoice_tool_plan(problem, body)
        return ok, ("ok" if ok else "invoice_tool_plan_invalid")

    code = extract_python_code(body)
    if not code or len(code) < 12:
        return False, "empty_code"

    if harness == "bugfix":
        script = f"{code}\n\n{problem['test_code']}\n"
        with tempfile.TemporaryDirectory(prefix="v3_bf_") as td:
            p = Path(td) / "run_bf.py"
            p.write_text(script)
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(p)],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                return (proc.returncode == 0), ("ok" if proc.returncode == 0 else "assert_fail")
            except Exception as exc:
                return False, str(exc)[:80]

    return verify_problem_solution(problem, code, timeout_s=timeout_s)


def _grade_worker(payload: Tuple[int, dict, str, bool]) -> Tuple[int, bool, str]:
    idx, prob, txt, thinking = payload
    ok, reason = verify_rlvr_item(prob, txt, thinking)
    return idx, ok, reason


def build_bugfix_rlvr_items(n_items: int, seed: int = 1234) -> List[dict]:
    from build_v3_dataset import _gen_multifile_bugfix, _verify_bugfix_worker

    rng = random.Random(seed)
    out: List[dict] = []
    attempts = 0
    while len(out) < n_items and attempts < n_items * 3:
        attempts += 1
        item, ver_payload = _gen_multifile_bugfix(rng)
        ok, _ = _verify_bugfix_worker(ver_payload)
        if not ok:
            continue
        _, _, tests = ver_payload
        out.append({
            "id": f"v3_bugfix_rlvr:{len(out)}",
            "source": "v3_verified_multifile_bugfix",
            "harness": "bugfix",
            "prompt": item["prompt"],
            "test_code": tests,
            "prefix_code": "",
            "entry_point": "",
            "force_thinking": True,
        })
    return out


def build_verified_math_rlvr_items(n_items: int, seed: int = 7777) -> List[dict]:
    """Generate exact-integer multi-step Olympiad-style number theory, combinatorics,
    and recurrence problems verified in Python (zero overlap with AIME 2024/2025).
    """
    rng = random.Random(seed)
    primes = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167]
    out: List[dict] = []
    for idx in range(n_items):
        kind = idx % 4
        if kind == 0:
            # Coupled Chinese Remainder + Legendre p-adic valuation + modular power
            p1, p2 = rng.sample([7, 11, 13, 17, 19, 23], 2)
            r1, r2 = rng.randint(1, p1 - 1), rng.randint(1, p2 - 1)
            mod_m = p1 * p2
            x0 = next(x for x in range(1, mod_m + 1) if x % p1 == r1 and x % p2 == r2)
            k_ord = rng.randint(2, 4)
            n_val = x0 + k_ord * mod_m
            q = rng.choice([3, 5, 7])
            v_q = 0
            cur = n_val
            while cur >= q:
                cur //= q
                v_q += cur
            big_p = rng.choice(primes)
            ans = (pow(x0, v_q, big_p) + 3 * v_q + n_val) % 1000
            prompt = (
                f"Let $N$ be the {k_ord + 1}-th smallest positive integer satisfying "
                f"$N \\equiv {r1} \\pmod{{{p1}}}$ and $N \\equiv {r2} \\pmod{{{p2}}}$, "
                f"and let $x_0$ be the smallest such positive integer. "
                f"Let $v$ be the largest integer such that ${q}^v$ divides $N!$. "
                f"Compute the remainder when $(x_0^v \\bmod {big_p}) + 3v + N$ is divided by $1000$. "
                f"Put your final integer answer inside \\boxed{{}}."
            )
        elif kind == 1:
            # 3-state constrained lattice / string DP mod 1000
            L = rng.randint(9, 14)
            forb_a, forb_b = rng.sample(["A", "B", "C", "D"], 2)
            dp = {c: 1 for c in ("A", "B", "C", "D")}
            counts_by_len = [4]
            for _ in range(2, L + 1):
                ndp = {c: 0 for c in ("A", "B", "C", "D")}
                for prev_c, cnt in dp.items():
                    for nxt_c in ("A", "B", "C", "D"):
                        if prev_c == forb_a and nxt_c == forb_b:
                            continue
                        if prev_c == nxt_c and nxt_c in (forb_a, "D"):
                            continue
                        ndp[nxt_c] += cnt
                dp = ndp
                counts_by_len.append(sum(dp.values()))
            ans = (counts_by_len[-1] + counts_by_len[-3]) % 1000
            prompt = (
                f"Consider strings over the 4-letter alphabet $\\{{A, B, C, D\\}}$ with TWO forbidden adjacent "
                f"two-letter substrings: `{forb_a}{forb_b}`, `{forb_a}{forb_a}`, and "
                + (f"`DD`." if forb_a != "D" else "no other forbidden pairs.")
                + f" Let $S(n)$ denote the number of valid strings of length $n$. "
                f"Find $(S({L}) + S({L - 2})) \\bmod 1000$. "
                f"Put your final integer answer inside \\boxed{{}}."
            )
        elif kind == 2:
            # Second-order non-homogeneous linear recurrence + divisor sum
            c1 = rng.randint(2, 5)
            c2 = rng.randint(1, 4)
            d0 = rng.randint(1, 7)
            a = [rng.randint(1, 4), rng.randint(2, 6)]
            n_t = rng.randint(10, 15)
            mod_p = rng.choice([997, 991, 983, 977])
            for k in range(2, n_t + 1):
                a.append((c1 * a[-1] - c2 * a[-2] + k * d0) % mod_p)
            ans = (a[n_t] + a[n_t - 2]) % 1000
            prompt = (
                f"A sequence $(a_n)_{{n \\ge 0}}$ is defined by $a_0 = {a[0]}$, $a_1 = {a[1]}$, and for all $n \\ge 2$,\n"
                f"$$a_n \\equiv {c1} a_{{n-1}} - {c2} a_{{n-2}} + {d0}n \\pmod{{{mod_p}}},$$\n"
                f"where each $a_n \\in \\{{0, 1, \\dots, {mod_p - 1}\\}}$. "
                f"Compute $(a_{{{n_t}}} + a_{{{n_t - 2}}}) \\bmod 1000$. "
                f"Put your final integer answer inside \\boxed{{}}."
            )
        else:
            # Diophantine / GCD-LCM ordered pair count + weighted sum
            pA, pB, pC = rng.sample([2, 3, 5, 7, 11, 13], 3)
            eA, eB, eC = rng.randint(2, 5), rng.randint(2, 5), rng.randint(1, 4)
            N_val = (pA ** eA) * (pB ** eB) * (pC ** eC)
            # Number of ordered pairs (x, y) of positive integers with lcm(x, y) = N_val is (2*eA+1)*(2*eB+1)*(2*eC+1)
            n_lcm = (2 * eA + 1) * (2 * eB + 1) * (2 * eC + 1)
            n_coprime = (2 ** 3)  # ordered pairs with lcm=N and gcd=1
            ans = (n_lcm + 17 * n_coprime + (eA * eB * eC)) % 1000
            prompt = (
                f"Let $M = {N_val}$. Let $L$ be the number of ordered pairs $(x, y)$ of positive integers such that "
                f"$\\operatorname{{lcm}}(x, y) = M$, and let $C$ be the number of ordered pairs $(x, y)$ of positive integers "
                f"such that $\\operatorname{{lcm}}(x, y) = M$ and $\\gcd(x, y) = 1$. "
                f"Let $\\Omega_\\pi$ be the product of the prime exponents in the prime factorization of $M$. "
                f"Compute $(L + 17C + \\Omega_\\pi) \\bmod 1000$. "
                f"Put your final integer answer inside \\boxed{{}}."
            )
        out.append({
            "id": f"v41_math_rlvr:{idx}",
            "source": "v41_verified_olympiad_math",
            "harness": "math_boxed",
            "prompt": prompt,
            "answer": int(ans),
            "force_thinking": True,
        })
    return out


def _grade_invoice_tool_plan(problem: dict, body: str) -> bool:
    import re as _re

    m = _re.findall(r"```(?:json)?\s*(\[.*?\])\s*```", body, flags=_re.S)
    cand = m[-1] if m else body.strip()
    if not m:
        b0, b1 = cand.find("["), cand.rfind("]")
        if b0 >= 0 and b1 > b0:
            cand = cand[b0 : b1 + 1]
    try:
        calls = json.loads(cand)
    except Exception:
        return False
    expected = problem["expected_calls"]
    if not isinstance(calls, list) or len(calls) != len(expected):
        return False
    for got, exp in zip(calls, expected):
        if not isinstance(got, dict):
            return False
        if str(got.get("action", "")).strip() != exp["action"]:
            return False
        args = got.get("params", {})
        if not isinstance(args, dict) or set(args.keys()) != set(exp["params"].keys()):
            return False
        for k, v in exp["params"].items():
            if args[k] != v:
                return False
    return True


def build_verified_agent_rlvr_items(n_items: int, seed: int = 9999) -> List[dict]:
    """Generate multi-step integer invoice & treasury batch-settlement tool tasks.

    100% disjoint in domain, tool vocabulary, JSON schema, and 8-grams from both
    `agentic_state_planner` (microservice upgrades) and `bfcl_tool_calling`.
    """
    rng = random.Random(seed)
    currencies = [("EUR", 108), ("GBP", 127), ("JPY", 1), ("CAD", 74), ("CHF", 113)]
    vendors = ["acme_optics", "boreal_labs", "cobalt_freight", "delta_foundry", "ember_cloud", "fjord_silicon"]
    items: List[dict] = []
    for idx in range(n_items):
        k_inv = rng.choice([3, 4, 5])
        chosen_vendors = rng.sample(vendors, k_inv)
        fx_subset = rng.sample(currencies, 3)
        fx_table = {c: rate_cents for c, rate_cents in fx_subset}
        budget_cents = rng.randint(28_000, 62_000)
        rebate_bps = rng.choice([200, 300, 500])  # 2%, 3%, or 5%

        invoices = []
        for v in chosen_vendors:
            cur = rng.choice(list(fx_table.keys()))
            units = rng.randint(40, 190) if cur != "JPY" else rng.randint(4000, 15000)
            priority = rng.randint(1, 9)
            gross_cents = units * fx_table[cur]
            net_cents = gross_cents - ((gross_cents * rebate_bps) // 10_000)
            invoices.append({
                "vendor": v,
                "currency": cur,
                "amount_units": units,
                "priority": priority,
                "_net_usd_cents": net_cents,
            })

        # Deterministic settlement policy: sort by (-priority, vendor), settle each invoice that fits remaining budget
        ordered = sorted(invoices, key=lambda x: (-x["priority"], x["vendor"]))
        rem = budget_cents
        expected_calls = []
        settled_sum = 0
        settled_cnt = 0
        for inv in ordered:
            nc = inv["_net_usd_cents"]
            if nc <= rem:
                rem -= nc
                settled_sum += nc
                settled_cnt += 1
                expected_calls.append({
                    "action": "settle_vendor_invoice",
                    "params": {"vendor": inv["vendor"], "usd_cents": nc},
                })
            else:
                expected_calls.append({
                    "action": "defer_vendor_invoice",
                    "params": {"vendor": inv["vendor"], "shortfall_cents": nc - rem},
                })
        expected_calls.append({
            "action": "seal_treasury_ledger",
            "params": {
                "settled_count": settled_cnt,
                "total_disbursed_cents": settled_sum,
                "remaining_budget_cents": rem,
            },
        })

        public_invoices = [{k: v for k, v in inv.items() if not k.startswith("_")} for inv in invoices]
        payload_doc = {
            "fx_rate_usd_cents_per_unit": fx_table,
            "rebate_basis_points": rebate_bps,
            "starting_budget_usd_cents": budget_cents,
            "invoices": public_invoices,
        }
        prompt = (
            "You are a deterministic treasury settlement engine. Process the batch below and output ONLY a JSON "
            "array inside ```json ... ``` where each item has `{\"action\": \"<name>\", \"params\": {...}}`.\n\n"
            "### Settlement Specification\n"
            "1. For each invoice, compute `gross_cents = amount_units * fx_rate_usd_cents_per_unit[currency]`, then "
            "`net_cents = gross_cents - ((gross_cents * rebate_basis_points) // 10000)` (integer floor division).\n"
            "2. Process invoices strictly in descending `priority` order (tie-break alphabetically by `vendor`).\n"
            "3. Maintain `remaining_budget` initialized to `starting_budget_usd_cents`:\n"
            "   - If `net_cents <= remaining_budget`, deduct `net_cents` and emit "
            "`{\"action\": \"settle_vendor_invoice\", \"params\": {\"vendor\": <str>, \"usd_cents\": <int>}}`.\n"
            "   - Otherwise leave `remaining_budget` unchanged and emit "
            "`{\"action\": \"defer_vendor_invoice\", \"params\": {\"vendor\": <str>, \"shortfall_cents\": net_cents - remaining_budget}}`.\n"
            "4. Finally emit exactly one closing call: "
            "`{\"action\": \"seal_treasury_ledger\", \"params\": {\"settled_count\": <int>, \"total_disbursed_cents\": <int>, \"remaining_budget_cents\": <int>}}`.\n\n"
            f"### Batch Input\n```json\n{json.dumps(payload_doc, indent=2)}\n```"
        )
        items.append({
            "id": f"v41_treasury_rlvr:{idx}",
            "source": "v41_verified_treasury_tools",
            "harness": "invoice_tools",
            "expected_calls": expected_calls,
            "prompt": prompt,
            "force_thinking": True,
        })
    return items


def _vllm_subproc_generate(
    *,
    model_id: str,
    ckpt: str,
    T: int,
    prompts: List[str],
    sampling_dicts: List[dict],
    tmp_dir: Path,
    tag: str,
    control_t1: bool = False,
) -> List[dict]:
    in_p = tmp_dir / f"vllm_in_{tag}_T{T}.json"
    out_p = tmp_dir / f"vllm_out_{tag}_T{T}.json"
    in_p.write_text(json.dumps({"model": model_id, "prompts": prompts, "sp": sampling_dicts}))

    worker_code = """
import json, os, sys, torch
from vllm import LLM, ModelRegistry, SamplingParams
from vllm.plugins import load_general_plugins
from qwen4_chat_utils import decode_tokens_keep_think, load_tokenizer_safe

in_path, out_path, T_str, use_override = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1"
load_general_plugins()
data = json.loads(open(in_path).read())
m_low = data["model"].lower()
is_q4 = ("qwen4" in m_low) or ("flash" in m_low)
loop_arch = (
    "LoopedQwen4MoeForCausalLM"
    if ("qwen4" in m_low and "flash" not in m_low)
    else ("LoopedQwen4ExpForCausalLM" if "flash" in m_low else "LoopedQwen3_5ForCausalLM")
)
assert loop_arch in ModelRegistry.get_supported_archs()
tok = load_tokenizer_safe(data["model"])
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
max_num_seqs = 64 if vram_gb >= 110 else (32 if vram_gb >= 90 else 20)
kw = dict(
    model=data["model"],
    trust_remote_code=True,
    dtype="auto" if "fp8" in m_low else "bfloat16",
    max_model_len=6144,
    gpu_memory_utilization=0.90 if is_q4 else 0.93,
    max_num_seqs=max_num_seqs,
    enable_prefix_caching=True,
    compilation_config={
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cache_dir": os.environ["VLLM_TORCH_COMPILE_CACHE_DIR"],
    },
    additional_config={"gdn_prefill_backend": "triton"},
)
if use_override:
    kw["hf_overrides"] = {"architectures": [loop_arch]}
if is_q4:
    try:
        llm = LLM(**kw, attention_config={"indexer_kv_dtype": "fp8"})
    except TypeError:
        llm = LLM(**kw)
else:
    llm = LLM(**kw)
sps = [SamplingParams(**{**d, "skip_special_tokens": False}) for d in data["sp"]]
outs = llm.generate(data["prompts"], sps)
res = []
for o in outs:
    g = o.outputs[0]
    res.append({
        "prompt_token_ids": list(o.prompt_token_ids),
        "token_ids": list(g.token_ids),
        "text": decode_tokens_keep_think(tok, g.token_ids, g.text),
        "finish": str(g.finish_reason or "stop"),
    })
open(out_path, "w").write(json.dumps(res))
"""
    env = os.environ.copy()
    env["VLLM_LOOPED_NUM_PASSES"] = "1" if control_t1 else str(T)
    if control_t1:
        env["VLLM_LOOPED_CONTROL_T1"] = "1"
        env["VLLM_LOOPED_CKPT"] = str(Path(ckpt).resolve())
    elif T > 1:
        env.pop("VLLM_LOOPED_CONTROL_T1", None)
        env["VLLM_LOOPED_CKPT"] = str(Path(ckpt).resolve())
    else:
        env.pop("VLLM_LOOPED_CONTROL_T1", None)
        env.pop("VLLM_LOOPED_CKPT", None)

    root_dir = Path(__file__).resolve().parents[1]
    py_path = f"{root_dir / 'vllm_looped_qwen38'}:{root_dir}"
    if env.get("PYTHONPATH"):
        py_path = f"{py_path}:{env['PYTHONPATH']}"
    env["PYTHONPATH"] = py_path

    topo_key = f"T{1 if control_t1 else T}_ctrl{int(control_t1)}_ov{int(T > 1 or control_t1)}"
    env["VLLM_CACHE_ROOT"] = f"/tmp/vllm_cache_{topo_key}"
    env["VLLM_TORCH_COMPILE_CACHE_DIR"] = f"/tmp/vllm_compile_{topo_key}"

    use_ov = "1" if (T > 1 or control_t1) else "0"
    cmd = [sys.executable, "-u", "-c", worker_code, str(in_p.resolve()), str(out_p.resolve()), str(T), use_ov]
    rc = subprocess.call(cmd, env=env, cwd="/tmp")
    if rc != 0:
        raise RuntimeError(f"vLLM subprocess {tag} T={T} failed with rc={rc}")
    return json.loads(out_p.read_text())


def run_rollout_phase(args: argparse.Namespace) -> Path:
    from transformers import AutoTokenizer

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollout_file = out_dir / "rollouts_verified.jsonl"
    if rollout_file.exists() and rollout_file.stat().st_size > 4096 and not args.overwrite_rollouts:
        print(f"[rlvr-rollouts] Reusing existing {rollout_file}", flush=True)
        return rollout_file

    rng = random.Random(args.seed)
    pool_rows = [json.loads(l) for l in Path(args.rlvr_pool).read_text().split("\n") if l.strip()]
    rng.shuffle(pool_rows)
    if getattr(args, "multi_domain", False):
        n_bugfix = max(32, int(args.num_prompts * 0.22))
        n_math = max(48, int(args.num_prompts * 0.25))
        n_agent = max(32, int(args.num_prompts * 0.15))
        bugfix_rows = build_bugfix_rlvr_items(n_bugfix, seed=args.seed)
        math_rows = build_verified_math_rlvr_items(n_math, seed=args.seed + 7735)
        agent_rows = build_verified_agent_rlvr_items(n_agent, seed=args.seed + 9957)
        n_code = max(1, args.num_prompts - len(bugfix_rows) - len(math_rows) - len(agent_rows))
        selected_probs = bugfix_rows + math_rows + agent_rows + pool_rows[:n_code]
        rng.shuffle(selected_probs)
        print(
            f"[rlvr-rollouts] Assembled {len(selected_probs)} multi-domain verified tasks "
            f"({n_code} KodCode/LeetCode/MBPP + {len(bugfix_rows)} bug-repair + "
            f"{len(math_rows)} Olympiad math + {len(agent_rows)} stateful agentic)",
            flush=True,
        )
    else:
        n_bugfix = max(40, int(args.num_prompts * 0.25))
        bugfix_rows = build_bugfix_rlvr_items(n_bugfix, seed=args.seed)
        selected_probs = bugfix_rows + pool_rows[: max(1, args.num_prompts - len(bugfix_rows))]
        rng.shuffle(selected_probs)
        print(
            f"[rlvr-rollouts] Assembled {len(selected_probs)} unit-tested tasks "
            f"({len(bugfix_rows)} bug-repair + {len(selected_probs) - len(bugfix_rows)} KodCode/LeetCode/MBPP)",
            flush=True,
        )

    from qwen4_chat_utils import load_tokenizer_safe, make_vllm_prompt

    tok = load_tokenizer_safe(args.model)
    meta_list: List[dict] = []
    t1_prompts: List[Any] = []
    t1_sps: List[dict] = []

    for i, prob in enumerate(selected_probs):
        thinking = True if prob.get("force_thinking") else (rng.random() < args.thinking_mix)
        effort = rng.choice(("high", "xhigh")) if thinking else None
        T_target = 2 if rng.random() < args.t2_prob else 3
        p_obj, _ = make_vllm_prompt(
            tok,
            prob["prompt"],
            enable_thinking=thinking,
            reasoning_effort=effort,
        )

        max_tok = 3584 if thinking else 1280
        meta_list.append({
            "idx": i,
            "prob": prob,
            "thinking": thinking,
            "effort": effort,
            "T": T_target,
            "prompt_str": p_obj,
            "max_tok": max_tok,
        })
        t1_prompts.append(p_obj)
        t1_sps.append({"temperature": 0.0, "top_p": 1.0, "max_tokens": max_tok})

    tmp_dir = out_dir / "_tmp_vllm"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"[rlvr-rollouts] Probing Stock T=1 greedy baseline across {len(t1_prompts)} prompts ...", flush=True)
    t0 = time.time()
    t1_outs = _vllm_subproc_generate(
        model_id=args.model,
        ckpt=args.resume,
        T=1,
        prompts=t1_prompts,
        sampling_dicts=t1_sps,
        tmp_dir=tmp_dir,
        tag="probe_t1",
    )
    t1_pass: Dict[int, bool] = {}
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        futs = []
        for m, o in zip(meta_list, t1_outs):
            txt = f"<think>\n{o['text']}" if (m["thinking"] and not o["text"].lstrip().startswith("<think>")) else o["text"]
            futs.append(ex.submit(_grade_worker, (m["idx"], m["prob"], txt, m["thinking"])))
        for f in as_completed(futs):
            idx, ok, _ = f.result()
            t1_pass[idx] = ok
    print(
        f"[rlvr-rollouts] Stock T=1 baseline pass rate: {sum(t1_pass.values())}/{len(t1_pass)} "
        f"({100*sum(t1_pass.values())/max(1,len(t1_pass)):.1f}%) in {time.time()-t0:.1f}s",
        flush=True,
    )

    ctrl_t1_pass: Dict[int, bool] = dict(t1_pass)
    ctrl_t1_toks: Dict[int, int] = {m["idx"]: len(o["token_ids"]) for m, o in zip(meta_list, t1_outs)}
    if getattr(args, "contrast_control_t1", False):
        print(f"[rlvr-rollouts] Probing 1-Pass Same-LoRA (control_t1) greedy baseline across {len(t1_prompts)} prompts ...", flush=True)
        tc = time.time()
        ctrl_outs = _vllm_subproc_generate(
            model_id=args.model,
            ckpt=args.resume,
            T=1,
            prompts=t1_prompts,
            sampling_dicts=t1_sps,
            tmp_dir=tmp_dir,
            tag="probe_control_t1",
            control_t1=True,
        )
        ctrl_t1_pass = {}
        ctrl_t1_toks = {m["idx"]: len(o["token_ids"]) for m, o in zip(meta_list, ctrl_outs)}
        with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
            futs = []
            for m, o in zip(meta_list, ctrl_outs):
                txt = f"<think>\n{o['text']}" if (m["thinking"] and not o["text"].lstrip().startswith("<think>")) else o["text"]
                futs.append(ex.submit(_grade_worker, (m["idx"], m["prob"], txt, m["thinking"])))
            for f in as_completed(futs):
                idx, ok, _ = f.result()
                ctrl_t1_pass[idx] = ok
        print(
            f"[rlvr-rollouts] 1-Pass Same-LoRA (control_t1) pass rate: {sum(ctrl_t1_pass.values())}/{len(ctrl_t1_pass)} "
            f"({100*sum(ctrl_t1_pass.values())/max(1,len(ctrl_t1_pass)):.1f}%) in {time.time()-tc:.1f}s",
            flush=True,
        )

    t2_probe_pass: Dict[int, bool] = {}
    if getattr(args, "contrast_t2", False):
        t3_metas = [m for m in meta_list if m["T"] == 3]
        if t3_metas:
            print(f"[rlvr-rollouts] Probing T=2 greedy baseline across {len(t3_metas)} T=3 prompts ...", flush=True)
            tt2 = time.time()
            t2_outs = _vllm_subproc_generate(
                model_id=args.model,
                ckpt=args.resume,
                T=2,
                prompts=[m["prompt_str"] for m in t3_metas],
                sampling_dicts=[{"temperature": 0.0, "top_p": 1.0, "max_tokens": m["max_tok"]} for m in t3_metas],
                tmp_dir=tmp_dir,
                tag="probe_t2_for_t3",
            )
            with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
                futs = []
                for m, o in zip(t3_metas, t2_outs):
                    txt = f"<think>\n{o['text']}" if (m["thinking"] and not o["text"].lstrip().startswith("<think>")) else o["text"]
                    futs.append(ex.submit(_grade_worker, (m["idx"], m["prob"], txt, m["thinking"])))
                for f in as_completed(futs):
                    idx, ok, _ = f.result()
                    t2_probe_pass[idx] = ok
            print(
                f"[rlvr-rollouts] T=2 greedy pass rate on T=3 prompts: {sum(t2_probe_pass.values())}/{len(t2_probe_pass)} "
                f"({100*sum(t2_probe_pass.values())/max(1,len(t2_probe_pass)):.1f}%) in {time.time()-tt2:.1f}s",
                flush=True,
            )

    # Generate G group rollouts at T=2 and T=3
    group_rollouts: Dict[int, List[dict]] = {m["idx"]: [] for m in meta_list}
    for T_cur in (2, 3):
        sub_metas = [m for m in meta_list if m["T"] == T_cur]
        if not sub_metas:
            continue
        g_prompts: List[str] = []
        g_sps: List[dict] = []
        g_map: List[Tuple[int, int]] = []
        for m in sub_metas:
            for g in range(args.group_size):
                g_prompts.append(m["prompt_str"])
                g_sps.append({
                    "temperature": 0.85,
                    "top_p": 0.95,
                    "top_k": 20,
                    "max_tokens": m["max_tok"],
                    "seed": 1000 * m["idx"] + g + 17,
                })
                g_map.append((m["idx"], g))

        print(f"[rlvr-rollouts] Generating {len(g_prompts)} group rollouts at T={T_cur} (G={args.group_size}) ...", flush=True)
        tg = time.time()
        g_outs = _vllm_subproc_generate(
            model_id=args.model,
            ckpt=args.resume,
            T=T_cur,
            prompts=g_prompts,
            sampling_dicts=g_sps,
            tmp_dir=tmp_dir,
            tag=f"group_T{T_cur}",
        )
        print(f"[rlvr-rollouts] Generated {len(g_outs)} T={T_cur} rollouts in {time.time()-tg:.1f}s; grading ...", flush=True)

        grade_jobs = []
        meta_by_id = {m["idx"]: m for m in sub_metas}
        for k, ((midx, _), o) in enumerate(zip(g_map, g_outs)):
            m = meta_by_id[midx]
            txt = f"<think>\n{o['text']}" if (m["thinking"] and not o["text"].lstrip().startswith("<think>")) else o["text"]
            grade_jobs.append((k, m["prob"], txt, m["thinking"]))

        graded_k: Dict[int, Tuple[bool, str]] = {}
        with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
            for f in as_completed([ex.submit(_grade_worker, jb) for jb in grade_jobs]):
                k, ok, rsn = f.result()
                graded_k[k] = (ok, rsn)

        for k, ((midx, g), o) in enumerate(zip(g_map, g_outs)):
            m = meta_by_id[midx]
            ok, rsn = graded_k[k]
            raw_t = o["text"]
            think_part = raw_t.partition("</think>")[0] if "</think>" in raw_t else (raw_t if m["thinking"] else "")
            rew = 1.0 if ok else 0.0
            if (
                ok
                and m["T"] == 3
                and getattr(args, "contrast_t2", False)
                and (not t2_probe_pass.get(midx, True))
                and (not ctrl_t1_pass.get(midx, False))
            ):
                rew += 0.55  # Progressive T=3 > T=2 > d=1 breakthrough win!
            elif ok and m["T"] == 3 and getattr(args, "contrast_t2", False) and (not t2_probe_pass.get(midx, True)):
                rew += 0.35  # Progressive T=3 > T=2 win!
            elif ok and not ctrl_t1_pass.get(midx, False):
                rew += 0.40  # Channel-contrastive bonus: Looped T=2/3 solved what 1-Pass Same-LoRA failed!
            elif ok and not t1_pass.get(midx, False):
                rew += 0.20  # Depth-contrastive bonus over Stock T=1
            if ok and o["finish"] == "stop":
                rew += 0.08  # Clean-stop bonus
                c_toks = ctrl_t1_toks.get(midx, 0)
                if c_toks > 64:
                    saved_frac = (c_toks - len(o["token_ids"])) / float(c_toks)
                    if saved_frac > 0.05:
                        rew += 0.22 * min(1.0, saved_frac / 0.40)  # Verified token-compression bonus vs d=1!
            if m["thinking"] and (not ok) and len(think_part.strip()) < 350:
                rew -= 0.25  # Penalize premature </think> truncation

            group_rollouts[midx].append({
                "g": g,
                "passed": ok,
                "reason": rsn,
                "reward": rew,
                "finish": o["finish"],
                "prompt_ids": o["prompt_token_ids"],
                "gen_ids": o["token_ids"],
            })

    # Build balanced training dataset of positive & contrastive negative trajectories
    selected_trajs: List[dict] = []
    n_depth_wins = 0
    n_mixed_groups = 0
    for m in meta_list:
        midx = m["idx"]
        grp = group_rollouts[midx]
        if len(grp) < 2:
            continue
        rews = [x["reward"] for x in grp]
        n_pass = sum(1 for x in grp if x["passed"])
        pt1 = ctrl_t1_pass.get(midx, t1_pass.get(midx, False))

        if 0 < n_pass < len(grp):
            n_mixed_groups += 1
            mean_r = sum(rews) / len(rews)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rews) / len(rews)) + 0.10
            for x in grp:
                # Leave-one-out RLOO baseline
                loo = (sum(rews) - x["reward"]) / (len(rews) - 1)
                x["adv"] = (x["reward"] - loo) / std_r

            # Pick shortest clean passing trajectory + highest-token/cleanest failing contrast
            pos_cands = [x for x in grp if x["passed"] and len(x["prompt_ids"]) + len(x["gen_ids"]) <= args.seq_len]
            neg_cands = [x for x in grp if (not x["passed"]) and o_len_ok(x, args.seq_len)]
            if pos_cands:
                best_pos = min(pos_cands, key=lambda z: len(z["gen_ids"]))
                selected_trajs.append(_pack_traj(m, best_pos, pt1, min(1.5, max(0.25, best_pos["adv"]))))
                if not pt1:
                    n_depth_wins += 1
            if pos_cands and neg_cands:
                best_neg = neg_cands[0]
                selected_trajs.append(_pack_traj(m, best_neg, pt1, max(-0.35, min(-0.10, best_neg["adv"]))))
        elif n_pass == len(grp) and (not pt1 or (m["T"] == 3 and getattr(args, "contrast_t2", False) and not t2_probe_pass.get(midx, True))):
            # All G T=2/3 rollouts solved a problem that d=1 or T=2 failed! Pure gold depth win!
            pos_cands = [x for x in grp if len(x["prompt_ids"]) + len(x["gen_ids"]) <= args.seq_len]
            if pos_cands:
                best_pos = min(pos_cands, key=lambda z: len(z["gen_ids"]))
                selected_trajs.append(_pack_traj(m, best_pos, pt1, 1.20))
                n_depth_wins += 1
        elif n_pass == len(grp) and pt1 and ctrl_t1_toks.get(midx, 0) > 256:
            # All G rollouts passed AND shortest looped trace compressed tokens >=28% vs d=1!
            pos_cands = [x for x in grp if x["finish"] == "stop" and len(x["prompt_ids"]) + len(x["gen_ids"]) <= args.seq_len]
            if pos_cands:
                best_pos = min(pos_cands, key=lambda z: len(z["gen_ids"]))
                if len(best_pos["gen_ids"]) <= 0.72 * ctrl_t1_toks[midx]:
                    selected_trajs.append(_pack_traj(m, best_pos, pt1, 0.55))

    rng.shuffle(selected_trajs)
    with rollout_file.open("w") as f:
        for tr in selected_trajs:
            f.write(json.dumps(tr) + "\n")

    n_pos = sum(1 for t in selected_trajs if t["adv"] > 0)
    n_neg = len(selected_trajs) - n_pos
    print(
        f"[rlvr-rollouts] Saved {len(selected_trajs)} verified GSPO trajectories "
        f"({n_pos} positive, {n_neg} negative, {n_mixed_groups} mixed groups, "
        f"{n_depth_wins} T>T1 depth-contrastive wins) -> {rollout_file}",
        flush=True,
    )
    return rollout_file


def o_len_ok(x: dict, seq_len: int) -> bool:
    tot = len(x["prompt_ids"]) + len(x["gen_ids"])
    return len(x["gen_ids"]) >= 16 and tot <= seq_len


def _pack_traj(m: dict, x: dict, pass_t1: bool, adv: float) -> dict:
    p_ids = x["prompt_ids"]
    full_ids = (p_ids + x["gen_ids"])
    return {
        "T": int(m["T"]),
        "thinking": bool(m["thinking"]),
        "passed": bool(x["passed"]),
        "pass_t1": bool(pass_t1),
        "adv": round(float(adv), 4),
        "prompt_len": len(p_ids),
        "ids": full_ids,
    }


def run_update_phase(args: argparse.Namespace, rollout_file: Path) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load

    from data.coding_tasks import CODING_RETENTION_ITEMS
    from data.latent_tasks import build_train
    from looped_qwen38 import (
        LoopedQwen38,
        LoopConfig,
        install_chunked_gated_delta_training,
    )
    from speculative import attach_mtp, resolve_mtp_file
    from train_loop import (
        _valid_dflash_taps,
        chunked_sparse_kl_loss,
        encode_retention,
        extract_topk_teacher,
        load_cot_ret,
        lr_at,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    if args.delta_chunk_size > 0:
        install_chunked_gated_delta_training(args.delta_chunk_size)

    trajs = [json.loads(l) for l in rollout_file.read_text().split("\n") if l.strip()]
    trajs = [t for t in trajs if t["prompt_len"] < len(t["ids"]) - 4 and len(t["ids"]) <= args.seq_len]
    if not trajs:
        raise RuntimeError(f"No valid trajectories in {rollout_file}")

    mlx_model_target = args.mlx_model or args.model
    is_qwen4 = ("qwen4" in mlx_model_target.lower()) or ("qwen4" in args.model.lower()) or ("flash" in args.model.lower())
    resume_meta_p = Path(args.resume).with_suffix(".json")
    if is_qwen4:
        from looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash
        from qwen4_exp_mlx import load_qwen4_exp_model

        base, tok = load_qwen4_exp_model(mlx_model_target)
        n_l = len(base.language_model.model.layers)
        if resume_meta_p.exists():
            cfg = FlashLoopConfig.from_metadata(
                json.loads(resume_meta_p.read_text()),
                num_passes=4,
                deep_supervision=True,
                grad_checkpoint=True,
                max_passes=8,
                control_t1=False,
            )
        else:
            cfg = FlashLoopConfig.for_num_layers(
                n_l,
                num_passes=4,
                mode="gated_workspace",
                mixer_rank=128,
                entry_rank=128,
                lora_rank=16,
                lora_targets="routing_and_out",
                deep_supervision=True,
                grad_checkpoint=True,
                max_passes=8,
                delta_rms_match=True,
            )
        model = LoopedQwen38Flash(base, cfg)
        no_wd_fn = LoopedQwen38Flash.is_no_weight_decay_key
    else:
        base, tok = load(mlx_model_target)
        if resume_meta_p.exists():
            cfg = LoopConfig.from_metadata(
                json.loads(resume_meta_p.read_text()),
                num_passes=4,
                deep_supervision=True,
                grad_checkpoint=True,
                max_passes=8,
                control_t1=False,
            )
        else:
            cfg = LoopConfig(
                num_passes=4,
                mode="gated_workspace",
                mixer_rank=128,
                entry_rank=128,
                lora_rank=16,
                lora_targets="routing_and_out",
                coda_lora_rank=16,
                coda_lora_layers=12,
                deep_supervision=True,
                grad_checkpoint=True,
                max_passes=8,
            )
        model = LoopedQwen38(base, cfg)
        no_wd_fn = LoopedQwen38.is_no_weight_decay_key
    assert args.resume and Path(args.resume).exists(), f"Missing Stage 1B --resume: {args.resume}"
    model.load_adapters(args.resume, strict=False)
    print(f"[rlvr-update] Warm-started from {args.resume} (is_qwen4={is_qwen4})", flush=True)

    mtp_file = resolve_mtp_file(mlx_model_target, args.mtp_weights)
    if mtp_file is not None and args.lam_mtp > 0.0:
        attach_mtp(model, mtp_weights_path=mtp_file, freeze_pretrained=True)

    mx.set_cache_limit(2 * 1024**3)
    if args.memory_limit_gb > 0:
        try:
            mx.set_memory_limit(int(args.memory_limit_gb * (1024**3)))
        except Exception:
            pass

    # Cap trajectories needed for single-epoch / 2-epoch training and precompute exact Stage 1B old_ce!
    max_needed = min(len(trajs), max(64, args.steps * args.grad_accum))
    trajs = trajs[:max_needed]
    print(f"[rlvr-update] Pre-computing reference Stage 1B sequence NLL across {len(trajs)} rollouts ...", flush=True)
    model.eval()
    t_ref = time.time()
    for idx_t, tr in enumerate(trajs):
        ids_mx = mx.array([tr["ids"][: args.seq_len]], dtype=mx.int32)
        plen = int(tr["prompt_len"])
        T_tr = int(tr["T"])
        anchor, s0, _ = model.compute_stem(ids_mx)
        h_last = model.forward_from_stem(
            anchor,
            s0,
            num_passes=T_tr,
            deep_supervision=False,
            logit_slice=slice(plen - 1, -1),
            skip_lm_head=True,
        )
        ce_ref = model.chunked_lm_ce_loss(h_last, ids_mx[:, plen:], chunk_size=64)
        mx.eval(ce_ref)
        tr["old_ce"] = float(ce_ref.item())
        del anchor, s0, h_last, ce_ref, ids_mx
        if (idx_t + 1) % 50 == 0:
            mx.clear_cache()
            print(f"  [ref-nll] {idx_t + 1}/{len(trajs)} ({time.time() - t_ref:.1f}s)", flush=True)
    mx.clear_cache()

    model.train()
    latent_all = build_train(100, seed=args.seed, difficulty="mixed")
    ret_bank = [x for x in latent_all if x["task"] == "ret"] + list(CODING_RETENTION_ITEMS)
    cot_items = load_cot_ret(args.cot_ret, 200) if Path(args.cot_ret).exists() else []

    params = model.trainable_state()
    def _is_lora(k: str) -> bool:
        return ("lora_" in k) or ("pass_delta" in k) or ("rem_delta" in k)

    gate_state_keys = [k for k in params if not _is_lora(k) and k.endswith("g_state_base")]
    gate_gamma_keys = [k for k in params if not _is_lora(k) and k.endswith(".gamma")]
    gate_wd_keys = [k for k in params if not _is_lora(k) and not no_wd_fn(k)]
    lora_wd_keys = [k for k in params if _is_lora(k) and not no_wd_fn(k)]
    lora_nowd_keys = [k for k in params if _is_lora(k) and no_wd_fn(k)]
    assigned = set(gate_state_keys) | set(gate_gamma_keys) | set(gate_wd_keys) | set(lora_wd_keys) | set(lora_nowd_keys)
    gate_slow_keys = [k for k in params if k not in assigned]

    eff_gate_lr = float(args.gate_lr) if args.gate_lr is not None else float(args.lr)
    gamma_lr = eff_gate_lr / math.sqrt(float(max(1, len(gate_gamma_keys))))
    slow_lr = eff_gate_lr * 0.25
    opt_groups = [
        ("gate_state_nowd", gate_state_keys, optim.AdamW(learning_rate=eff_gate_lr, weight_decay=0.0), eff_gate_lr),
        ("gate_gamma_nowd", gate_gamma_keys, optim.AdamW(learning_rate=gamma_lr, weight_decay=0.0), gamma_lr),
        ("gate_slow_nowd", gate_slow_keys, optim.AdamW(learning_rate=slow_lr, weight_decay=0.0), slow_lr),
        ("gate_wd", gate_wd_keys, optim.AdamW(learning_rate=args.lr, weight_decay=0.01), args.lr),
        ("lora_wd", lora_wd_keys, optim.AdamW(learning_rate=args.lora_lr, weight_decay=0.01), args.lora_lr),
        ("lora_nowd", lora_nowd_keys, optim.AdamW(learning_rate=args.lora_lr, weight_decay=0.0), args.lora_lr),
    ]
    for _, keys, opt, _ in opt_groups:
        if keys:
            opt.init({k: params[k] for k in keys})

    eps_clip = float(args.eps_clip)
    beta_ref = float(args.beta_ref)
    lam_kl = float(args.lam_kl)
    lam_mtp = float(args.lam_mtp)
    use_mtp = model.mtp is not None and lam_mtp > 0.0

    def gspo_loss_fn(
        anchor: mx.array,
        s0: mx.array,
        ids: mx.array,
        prompt_len: int,
        T: int,
        old_ce: float,
        adv: float,
        is_ret: bool,
        kl_window: int,
        ref_idx: Optional[mx.array],
        ref_top_lp: Optional[mx.array],
    ):
        if is_ret:
            L = ids.shape[1]
            l_slice = slice(max(0, L - kl_window), L)
            got_normed = model.forward_from_stem(
                anchor, s0, num_passes=T, deep_supervision=False, logit_slice=l_slice, skip_lm_head=True
            )
            kl = chunked_sparse_kl_loss(model, got_normed, ref_idx, ref_top_lp, chunk_size=64)
            return lam_kl * kl, (mx.array(0.0), kl, mx.array(0.0), mx.array(1.0))

        ce_slice = slice(prompt_len - 1, -1)
        need_mtp = bool(use_mtp and (ids.shape[1] - prompt_len) >= 2 and adv > 0.0)
        out_f = model.forward_from_stem(
            anchor,
            s0,
            num_passes=T,
            deep_supervision=False,
            logit_slice=ce_slice,
            skip_lm_head=True,
            return_hidden=need_mtp,
        )
        h_last, hid_full = out_f if need_mtp else (out_f, None)
        tgt = ids[:, prompt_len:]
        ce_theta = model.chunked_lm_ce_loss(h_last, tgt, chunk_size=64)

        # Clipped Group Sequence Policy Optimization (GSPO) surrogate
        log_r = mx.clip(mx.array(old_ce, dtype=mx.float32) - ce_theta, -1.5, 1.5)
        ratio = mx.exp(log_r)
        adv_arr = mx.array(adv, dtype=mx.float32)
        surr1 = ratio * adv_arr
        surr2 = mx.clip(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv_arr
        pg_loss = -mx.minimum(surr1, surr2)

        # Guard against entropy collapse on negative advantages when NLL is already high
        if adv < 0.0:
            pg_loss = mx.where(ce_theta < 1.8, pg_loss, mx.array(0.0, dtype=mx.float32))
        else:
            # Light SFT stabilization on 100%-unit-test-verified positive winners
            pg_loss = pg_loss + 0.08 * ce_theta

        ref_drift = 0.5 * beta_ref * ((mx.array(old_ce, dtype=mx.float32) - ce_theta) ** 2)
        total = pg_loss + ref_drift

        kl = mx.array(0.0)
        if ref_idx is not None and ref_top_lp is not None and lam_kl > 0.0:
            kl_w = int(ref_idx.shape[1])
            kl = chunked_sparse_kl_loss(model, h_last[:, -kl_w:, :], ref_idx, ref_top_lp, chunk_size=64)
            total = total + (0.5 * lam_kl) * kl

        mtp_loss = mx.array(0.0)
        if need_mtp and hid_full is not None:
            if is_qwen4:
                mtp_normed = model.mtp_forward(
                    hid_full[:, :-1, :],
                    ids[:, 1:],
                    pos_offset=1,
                    logit_slice=slice(prompt_len - 1, -1),
                    return_normed=True,
                )
            else:
                mtp_normed = model.mtp_forward(
                    hid_full[:, prompt_len - 1 : -2, :],
                    ids[:, prompt_len:-1],
                    return_normed=True,
                )
            mtp_loss = model.chunked_lm_ce_loss(mtp_normed, ids[:, prompt_len + 1 :], chunk_size=64)
            total = total + lam_mtp * mtp_loss

        return total, (ce_theta, kl, mtp_loss, ratio)

    loss_and_grad = nn.value_and_grad(model, gspo_loss_fn)
    log_path = out / "rlvr_train.jsonl"
    cursor = 0

    with log_path.open("w") as logf:
        for step in range(args.steps):
            t0 = time.time()
            accum_grads = {k: mx.zeros_like(v) for k, v in model.trainable_state().items()}
            losses, ratios, kls = [], [], []

            for _ in range(args.grad_accum):
                is_ret = (rng.random() < args.ret_frac) and bool(ret_bank or cot_items)
                if is_ret:
                    it = rng.choice(cot_items if (cot_items and rng.random() < 0.4) else ret_bank)
                    ids = encode_retention(tok, it, args.seq_len, enable_thinking=(rng.random() < 0.6))
                    plen, T_cur, old_ce, adv = 0, (2 if rng.random() < 0.7 else 3), 0.0, 0.0
                else:
                    tr = trajs[cursor % len(trajs)]
                    cursor += 1
                    ids = mx.array([tr["ids"][: args.seq_len]], dtype=mx.int32)
                    plen, T_cur, old_ce, adv = int(tr["prompt_len"]), int(tr["T"]), float(tr["old_ce"]), float(tr["adv"])

                anchor, s0, _ = model.compute_stem(ids)
                mx.eval(anchor, s0)

                ref_idx = ref_top_lp = None
                L = ids.shape[1]
                if is_ret:
                    l_slice = slice(max(0, L - args.kl_window), L)
                    ref_logits = model.head_from_core(s0, ablate_coda_lora=True, ckpt=False, logit_slice=l_slice)
                    ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=128)
                    del ref_logits
                    mx.eval(ref_idx, ref_top_lp)
                elif lam_kl > 0.0:
                    ce_len = max(0, (L - 1) - (plen - 1))
                    if ce_len > 0:
                        w = min(ce_len, args.kl_window)
                        ref_logits = model.head_from_core(
                            s0, ablate_coda_lora=True, ckpt=False, logit_slice=slice((L - 1) - w, L - 1)
                        )
                        ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=128)
                        del ref_logits
                        mx.eval(ref_idx, ref_top_lp)

                (loss, aux), grads = loss_and_grad(
                    anchor, s0, ids, plen, T_cur, old_ce, adv, is_ret, args.kl_window, ref_idx, ref_top_lp
                )
                flat_g = dict(tree_flatten(grads))
                ce_v, kl_v, mtp_v, ratio_v = aux
                mx.eval(loss, ce_v, kl_v, mtp_v, ratio_v, *flat_g.values())

                inv_acc = 1.0 / float(args.grad_accum)
                for k in accum_grads:
                    if k in flat_g:
                        accum_grads[k] = accum_grads[k] + flat_g[k] * inv_acc
                mx.eval(*accum_grads.values())
                losses.append(float(loss.item()))
                ratios.append(float(ratio_v.item()))
                kls.append(float(kl_v.item()))
                del anchor, s0, grads, flat_g, ref_idx, ref_top_lp
                mx.clear_cache()

            sq_sum = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for g in accum_grads.values())
            gnorm = mx.sqrt(sq_sum)
            group_norms = {}
            for gname, keys, _, _ in opt_groups:
                if keys:
                    gsq = sum(
                        mx.sum(accum_grads[k].astype(mx.float32) * accum_grads[k].astype(mx.float32))
                        for k in keys
                        if k in accum_grads
                    )
                    group_norms[gname] = mx.sqrt(gsq)
            mx.eval(gnorm, *group_norms.values())
            gnorm_val = float(gnorm.item())
            clipped = {}
            for gname, keys, _, _ in opt_groups:
                if not keys:
                    continue
                g_clip = mx.minimum(1.0, 1.0 / (group_norms[gname] + 1e-6))
                for k in keys:
                    if k in accum_grads:
                        clipped[k] = accum_grads[k] * g_clip

            scale = lr_at(step, args.steps)
            cur_params = model.trainable_state()
            upd = {}
            for _, keys, opt, base_lr in opt_groups:
                if not keys:
                    continue
                opt.learning_rate = base_lr * scale
                upd.update(opt.apply_gradients({k: clipped[k] for k in keys}, {k: cur_params[k] for k in keys}))
            model.load_weights(list(upd.items()), strict=False)
            mx.eval(model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys])
            mx.clear_cache()

            gdiag = model.gate_diagnostics() if ((step + 1) % 10 == 0 or step == 0 or step + 1 == args.steps) else {}
            rec = {
                "step": step,
                "loss": round(sum(losses) / len(losses), 4),
                "ratio": round(sum(ratios) / len(ratios), 4),
                "kl": round(sum(kls) / len(kls), 4),
                "grad_norm": round(gnorm_val, 4),
                "sec": round(time.time() - t0, 2),
                "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
                **gdiag,
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            gs_str = f" |gs|={gdiag['mean_abs_tanh_gs']:.4f}" if "mean_abs_tanh_gs" in gdiag else ""
            print(
                f"[rlvr step {step:3d}/{args.steps}] loss={rec['loss']:.4f} ratio={rec['ratio']:.3f} "
                f"kl={rec['kl']:.4f} gnorm={rec['grad_norm']:.3f}{gs_str} {rec['sec']:.1f}s peak={rec['peak_gb']:.2f}GB",
                flush=True,
            )

            if (step + 1) % args.ckpt_every == 0 or (step + 1) == args.steps:
                ck_p = out / f"ckpt_{step + 1}.safetensors"
                model.save_adapters(str(ck_p), extra={"step": step + 1, "stage": "v3_stage2_rlvr"})
                if (step + 1) == args.steps:
                    final_p = out / "ckpt_final.safetensors"
                    model.save_adapters(str(final_p), extra={"step": step + 1, "stage": "v3_stage2_rlvr"})
                if args.post_ckpt_cmd:
                    subprocess.call(args.post_ckpt_cmd.replace("{ckpt}", str(ck_p)), shell=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["rollouts", "update", "all"], default="all")
    ap.add_argument("--vllm-python", default="/opt/vllm/bin/python")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--mlx-model", default="", help="Optional local 4-bit MLX directory for update phase when --model is HF FP8")
    ap.add_argument("--resume", required=True, help="Stage 1B adapter safetensors")
    ap.add_argument("--mtp-weights", default="runs/v2_coder/model-mtp.safetensors")
    ap.add_argument("--rlvr-pool", default="data/v3_bugopt/rlvr_pool.jsonl")
    ap.add_argument("--cot-ret", default="data/gsm8k_train.parquet")
    ap.add_argument("--num-prompts", type=int, default=480)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--thinking-mix", type=float, default=0.75)
    ap.add_argument("--t2-prob", type=float, default=0.70)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--delta-chunk-size", type=int, default=128)
    ap.add_argument("--kl-window", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--gate-lr", type=float, default=None)
    ap.add_argument("--lora-lr", type=float, default=4e-6)
    ap.add_argument("--contrast-control-t1", action="store_true", help="Contrastive RLVR baseline against 1-Pass Same-LoRA (VLLM_LOOPED_CONTROL_T1=1)")
    ap.add_argument("--contrast-t2", action="store_true", help="Progressive RLVR baseline contrasting T=3 rollouts against T=2 greedy")
    ap.add_argument("--multi-domain", action="store_true", help="Include verified Olympiad math + stateful agentic planning alongside Python code & bugfix")
    ap.add_argument("--eps-clip", type=float, default=0.20)
    ap.add_argument("--beta-ref", type=float, default=0.04)
    ap.add_argument("--lam-kl", type=float, default=0.20)
    ap.add_argument("--lam-mtp", type=float, default=0.12)
    ap.add_argument("--ret-frac", type=float, default=0.20)
    ap.add_argument("--memory-limit-gb", type=float, default=75.0)
    ap.add_argument("--ckpt-every", type=int, default=125)
    ap.add_argument("--post-ckpt-cmd", default=None)
    ap.add_argument("--overwrite-rollouts", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/v3_bugopt/stage2_rlvr")
    args = ap.parse_args()

    out_dir = Path(args.out)
    rollout_file = out_dir / "rollouts_verified.jsonl"

    if args.phase == "rollouts":
        run_rollout_phase(args)
    elif args.phase == "update":
        run_update_phase(args, rollout_file)
    else:
        # Delegate rollout phase to --vllm-python subprocess, then run MLX update in-process!
        cmd = [
            args.vllm_python, "-u", str(Path(__file__).resolve()),
            "--phase", "rollouts",
            "--model", args.model,
            "--resume", args.resume,
            "--rlvr-pool", args.rlvr_pool,
            "--num-prompts", str(args.num_prompts),
            "--group-size", str(args.group_size),
            "--thinking-mix", str(args.thinking_mix),
            "--t2-prob", str(args.t2_prob),
            "--seq-len", str(args.seq_len),
            "--seed", str(args.seed),
            "--out", str(out_dir),
        ]
        if args.overwrite_rollouts:
            cmd.append("--overwrite-rollouts")
        if args.contrast_control_t1:
            cmd.append("--contrast-control-t1")
        if args.contrast_t2:
            cmd.append("--contrast-t2")
        if args.multi_domain:
            cmd.append("--multi-domain")
        rc = subprocess.call(cmd)
        if rc != 0:
            raise SystemExit(f"Rollout phase failed with rc={rc}")
        run_update_phase(args, rollout_file)


if __name__ == "__main__":
    main()
