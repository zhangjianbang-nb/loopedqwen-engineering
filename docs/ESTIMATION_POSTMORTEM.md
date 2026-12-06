# Compute & Cost Estimation Postmortem (`v3_bugopt`) — Playbook for Future Runs

> **Purpose:** Honest root-cause audit of why our post-Stage-1A RunPod training and `64k`/`80k` external evaluation spend landed at **`~\$75–\$80` vs. our `\$28–\$35` estimate (`~2.3×` overrun)**, along with empirical throughput/token benchmarks and mandatory formulas so future `v4+` estimates stay within `±15%`.

---

## 1. Estimated vs. Actual Spend Ledger (Post-Stage-1A)

| Phase | Planned Time | Planned Cost ([V3_PLAN.md](V3_PLAN.md)) | Actual Time | Actual Cost | Overrun | Primary Root Cause |
|---|---:|---:|---:|---:|---:|---|
| **Stage 1B (`4k` Curated SFT, `600` steps + MTP)** | `~2.4 hrs` | `\$7–\$10` | `~3.1 hrs` | `~\$13.60` | `1.5×` | Priced at Community H100 (`\$2.69/hr`); ran on Secure H100 (`\$4.39/hr`) + `4k` `T=2..4` VJP time |
| **Stage 2 (`vLLM` Rollouts + `250` GSPO RLVR steps)** | `~1.3 hrs` | `\$5–\$6` | `~2.9 hrs` | `~\$12.80` | `2.3×` | `420` `T=1` probes + `2,520` `T=2/3` rollouts + unit-test sandboxing + Secure H100 rate (`\$4.39/hr`) |
| **Stage 3 (Final BF16 MTP Drafter, `400` steps)** | `~0.5 hr` | `\$2.00` | `~2.5 hrs` | `~\$11.00` | `5.5×` | `400 × grad_accum=4 = 1,600` full `27B` `T=2` forwards (`21s/step`, not `4.5s/step`) + step-64 OOM retry |
| **Uncapped `80k` Stage 1A Completion + Stock `T=1` Full External (`10` suites)** | `~0.8 hr` | `\$4–\$5` | `~4.5 hrs` | `~\$23.80` | `4.8×` | Official `xhigh` generated `18.7k–31.6k` avg tok (`3×` `24k` grid) + `50%` attention KV slowdown at `30k–80k` ctx + Secure H200 (`\$5.29/hr`) |
| **Final `v3` `T=2` & `T=3` Full External + `Gate 0 (T=4..6)`** | `~1.4 hrs` | `\$10–\$12` | `~4.2 hrs` *(incl. GDDR7 pods)* | `~\$18.50` *(proj.)* | `1.7×` | Parallel fallback to `RTX PRO 6000` GDDR7 (`215–285 tok/s` = `\$3.10/1M tok`) cost `2.5×` more/token than `H200` (`\$1.10/1M tok`) |
| **Aborted / Timed-Out Runs Before `.stream.jsonl` Caching** | `0 hr` | `\$0` | `~1.3 hrs` | `~\$5.80` | — | `\u2028` `.splitlines()` crash, non-resumable `timeout` kills, CUDA `13.0` wheel on `570.x` driver, Wi-Fi IPv6 drop |
| **Total (Post-Stage-1A)** | **`~6.4 hrs`** | **`\$28–\$35`** | **`~18.5 GPU-hrs`** | **`~\$78–\$85`** | **`~2.3×`** | **Compounding of token volume × KV slowdown × Secure Cloud pricing × GDDR7 fallback** |

---

## 2. The Five Estimation Traps (Where the Math Went Wrong)

### Trap 1: Extrapolating `24k` Eval Speed to `80k` `effort="xhigh"` CoT (`~3.0×` Error)
- **What we assumed:** On our `24k` representative grid, `GPQA` averaged `9,931` tok and `LiveCodeBench v6` averaged `14,467` tok at `600–1,650 tok/s`. We assumed raising `max_tokens` to `81,920` (`80k`) under `effort="xhigh"` would only extend a handful of capped items.
- **What actually happened:**
  1. **Token volume doubled/tripled:** Un-subsampled Stock `T=1` generated **`31,566` mean tokens** across `175` `LiveCodeBench v6` items (`39` still hitting `81,920`!) and **`18,655` mean tokens** across `198` `GPQA Diamond` items (`~11.5M` total tokens for `T=1` alone).
  2. **Long-context KV bandwidth halves `tok/s`:** At `<4k` tokens, `Qwen3.8-27B` decode is weight-bandwidth-bound (`54 GB` weights). At `30k–80k` context across `28–34` concurrent sequences (`~80 GB` active BF16 KV cache), reading the KV cache every step doubles memory traffic per token, cutting `H200` throughput from `~1,500 tok/s` down to `~750–850 tok/s`.
  3. **Long-tail stragglers:** Even with Longest-Job-First (`LJF`) queueing, `15–25` `81,920`-token competitive-programming stragglers dominate wall-clock for `60–90` minutes.

### Trap 2: Budgeting at Community Cloud Floors Instead of Secure Cloud Reality (`1.50×–1.63×` Error)
- **What we assumed:** RunPod Community Cloud rates (`\$2.69/hr` `H100`, `\$3.59/hr` `H200`) and multi-pod `H200` availability.
- **What actually happened:** Community Hopper inventory frequently returned `SUPPLY_CONSTRAINT`, and RunPod enforced `CONCURRENCY_EXCEEDED = 1` on `H200`. Falling back to Secure Cloud raised hourly burn by **`+63%` on `H100` (`\$4.39/hr`)** and **`+47%` on `H200` (`\$5.29/hr`)**.

### Trap 3: Optimizing `$/hr` Instead of `$/1M Tokens` on Memory-Bandwidth-Bound Decode (`2.5×` Error)
- **What we assumed:** When our single `H200` slot was busy, `96 GB` `RTX PRO 6000 Blackwell` at `\$2.69/hr` looked `50%` cheaper than Secure `H200` (`\$5.29/hr`) while still holding the full `81,920` BF16 KV cache (`35.2 GiB`).
- **What actually happened:** Autoregressive BF16 decode (`54 GB` weights + `35 GB` KV) is **purely memory-bandwidth-bound**. Measured `Qwen3.8-27B` `80k` CoT efficiency by GPU tier:

| GPU | VRAM | Memory BW | Hourly Rate | Measured `80k`-Wave Speed | **Actual Cost per `1M` Tokens** |
|---|---:|---:|---:|---:|---:|
| **H200 SXM (Community)** | `141 GB` | `4.8 TB/s` HBM3e | `\$3.59/hr` | `~950–1,300 tok/s` | **`\$0.77 – \$1.05 / 1M tok` ★** |
| **H200 SXM (Secure)** | `141 GB` | `4.8 TB/s` HBM3e | `\$5.29/hr` | `~950–1,300 tok/s` | **`\$1.13 – \$1.55 / 1M tok`** |
| **RTX PRO 6000 Server (Secure)** | `96 GB` | `1.8 TB/s` GDDR7 | `\$2.69/hr` | `~215–285 tok/s` | **`\$2.62 – \$3.48 / 1M tok` (2.5× worse)** |
| **H100 SXM (`80 GB` fallback)** | `80 GB` | `3.35 TB/s` HBM3 | `\$4.39/hr` | `max_num_seqs=6` (`~160 tok/s`, clamped to `64k`) | **`~\$7.60 / 1M tok` (7× worse)** |

Waiting 10 minutes for a `141 GB` `H200` slot to free up is **both faster in wall-clock AND `2.5×` cheaper in dollars** than running in parallel on GDDR7 GPUs.

### Trap 4: Counting Optimizer Steps Instead of Micro-Batches & Frozen Backbone Passes (`2.3×–5.5×` Error)
- **Stage 3 MTP Drafter:** We wrote "`400` steps, `~0.5 hr` (`\$2`)" by mentally thinking of a tiny `1`-layer MTP head. In reality, `train_drafter.py` runs **`grad_accum = 4` full frozen `27B` `T=2` backbone forward passes (`64 + 16 = 80` layers) per optimizer step** (`1,600` forwards total × `~5.2s` = `21s/step` = **`2.3 hours`**).
- **Stage 2 RLVR:** Online/batched RLVR has three distinct phases that must be budgeted separately: (1) Stock `T=1` baseline probing (`13 min`), (2) `G × N` multi-depth `T=2/3` rollout generation + Python subprocess unit-test grading (`75 min`), and (3) `steps × grad_accum` looped `T=2/3` MLX-CUDA backward steps (`85 min`).

### Trap 5: Infrastructure & Restart Tax (`~10%` Waste)
- Before we added `llm.llm_engine.step()` per-rollout `.stream.jsonl` flushing, any `timeout` kill discarded in-memory rollouts.
- `uv pip install vllm==0.34.0` without `--torch-backend=auto` installed `CUDA 13.0` (`cu130`) PyTorch wheels onto a RunPod node with `570.x` (`CUDA 12.8`) host drivers (`~\$0.35` wasted boot).
- Python's `str.splitlines()` splits on Unicode `\u2028` (`LINE SEPARATOR`) inside LeetCode problem strings; always use `.split("\n")` for JSONL.

---

## 3. Mandatory Estimation Rules & Checklist for Future Runs (`v4+`)

### Rule 1: Never Estimate Without a 10-Step / 30-Prompt Empirical Micro-Benchmark
Before quoting time or cost for any new stage or eval cap:
1. **Training:** Time **10 real steps** at exact `(seq_len, grad_accum, max_train_passes)` and compute:
   $$\text{Training Cost} = \left(\frac{N_{\text{steps}} \times t_{\text{step, p90}}}{3600} + 0.15\text{ hr boot/sync}\right) \times R_{\text{Secure}} \times 1.15$$
2. **Long-CoT Evaluation:** Split suites by cap tier (`2k` Direct, `32k` Think, `80k` Uncapped) and compute:
   $$\text{Eval Cost} = \left(\sum_{s} \frac{N_s \times \mu_{\text{tok}, s}}{\text{tok/s}_{\text{tier}}(s)} \cdot \frac{1}{3600} + \tau_{\text{straggler}} + 0.15\text{ hr boot}\right) \times R_{\text{Secure}} \times 1.15$$
   - Use **Secure Cloud rates (`R_Secure`)** for all budget quotes; treat Community Cloud (`-32%`) as upside savings.
   - Apply a **`0.55×` throughput derating** to `64k–80k` CoT suites relative to `4k–16k` benchmarks to account for KV-cache read bandwidth + tail straggler drain.

### Rule 2: Hardware Selection Invariants
- **For `64k–80k` `27B` BF16 Evals:** Use **`141–143 GB` `H200` / `H200 NVL` (`4.8 TB/s` HBM3e) exclusively**. Never fall back to `80 GB` GPUs (starves KV concurrency to `6` and clamps `80k → 64k`) or GDDR7 GPUs (`2.5×` higher `$/token`).
- **Share Base-Model Downloads:** Chain multiple depths/adapters (`--passes 2,3` or in-place `reload_loop_adapters`) on a single warm `H200` rather than paying a `7–10 min` (`54 GB` download + CUDA Graph capture) cold-start tax per depth.

### Rule 3: Crash-Safe Zero-Waste Execution Guards
- [x] **Per-rollout `.stream.jsonl` flush** (`llm_engine.step()`) + periodic HF background sync every 8 minutes so interrupted pods lose `0` completed rollouts.
- [x] **Host driver `>= 580` (`CUDA 13.0`) preflight check** in `runpod_vllm_uncapped.py` *before* `uv pip install` or `54 GB` model downloads (`vllm==0.34.0` PyPI binary links `libcudart.so.13` and requires driver `>= 580`).
- [x] **`.split("\n")` instead of `.splitlines()`** on all JSONL readers.
- [x] **IPv4-pinned (`-4`) SSH/SCP/GraphQL** + transient-network retry in `pod_is_alive` + dual pod/client `podTerminate` kill-switches.


---

## 4. Addendum (`v3.1` Tournament Overrun — `~\$6` Quoted vs. `~\$11.50` Actual)

### Trap 6: Dividing Small-`N` Batches by Aggregate `tok/s` Instead of the Single-Stream `max_tokens` Latency Floor (`3.5×` Error)
- **What went wrong on the `v3.1` checkpoint gate:** We quoted `~\$4.00` (`~11 min / ckpt × 3`) by dividing `~800k` total tokens per checkpoint by `~1,200 tok/s` batch throughput, plus `~\$2.00` for the `LoopCD` pass (`~\$6.00` total).
- **What actually happened:** `250 / 284` (`88%`) of items finished in **`6.6 minutes`**, **but just `9` items hitting the `65,536`-token (`64k`) cap sat at `B = 9` (`~32 tok/s/seq` single-sequence decode speed) for `33 minutes` per checkpoint (`65,536 / 32 ≈ 2,048s = 34 min`)**! Running `ckpt_200` and `ckpt_300` sequentially paid that `34`-minute straggler floor **twice back-to-back (`~80 min` + `\$1.35` boot retries = `~\$8.30` before Phase 2 even started)**.
- **Mandatory Formula Update (Rule 4 — Sequential Batch Straggler Floor):**
  Any synchronous batch of `N` prompts with cap $C_{\max}$ (`max_tokens`) has a **hard physical wall-clock floor** dictated by a single cap-hitting sequence ($v_{\text{1-seq}} \approx 32\text{ tok/s}$ at `64k` on `H200` for `27B` `T=2`, `~24 tok/s` at `T=3`):
  $$t_{\text{batch}} = \max\!\left(\frac{\sum_i \text{tokens}_i}{\text{tok/s}_{\text{batch}}},\; \frac{C_{\max}}{v_{\text{1-seq}}}\right)$$
  - At $C_{\max} = 65,536$ (`64k`), **every sequential checkpoint batch costs at least `34–38 minutes`**, even for `30` prompts!
  - At $C_{\max} = 24,576$ (`24k`), the single-sequence floor drops `3×` to **`~10–12 minutes`**.
  - **Consequence:** Never run multi-checkpoint screening gates at `64k`/`80k` sequentially (screen at `24k` first, or overlap checkpoints, and always multiply $K_{\text{batches}} \times (C_{\max} / v_{\text{1-seq}})$ when quoting sequential `64k+` runs, plus `+\$1.50` boot/network retry reserve).
