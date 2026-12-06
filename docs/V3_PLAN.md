# Looped Qwen3.8-27B v3 (`v3_bugopt`) — Training Plan & Parallel Session Handoff

> **Purpose:** Self-contained blueprint for a parallel agent/human session to train **Looped Qwen3.8-27B v3** (long-horizon bug-finding, execution tracing, and performance optimization) warm-started from `v2_coder` (`ckpt_600.safetensors`) on a RunPod NVIDIA GPU (`mlx[cuda]`), while v2 public evaluations continue uninterrupted on the local 3-Mac cluster.

---

## 0. Strict Isolation Rules (Parallel Session Safety)

Our local 3-Mac cluster (`M1 Ultra`, `M5 Max`, `M2 Max`) is actively running v2 public benchmark evaluations and preparing the v2 public launch. Follow these rules strictly:

- **READ-ONLY on v2 assets:** Never modify or overwrite `runs/v2_coder/`, `archive/local_v2_coder_600/`, `archive/local_gate4_winner/`, `README.md`, `runs/V2_SCORECARD.md`, `assets/charts/`, or `release/`.
- **Do NOT kill or restart** any running `mlx-serve` or `eval_public_mlx_serve.py` processes on `M1 Ultra`, `M5 Max`, or `M2 Max`.
- **Write ALL v3 outputs into isolated directories:**
  - Dataset artifacts: `data/v3_bugopt/`
  - Checkpoints & logs: `runs/v3_bugopt/`
  - New scripts: `scripts/build_v3_dataset.py`, `scripts/train_v3_rlvr.py`, `scripts/runpod_v3_setup.sh`
- **Git branch:** Create and work on `git checkout -b feat/v3-bugopt` so `main` stays clean for v2 launch updates.

---

## 1. Why v3? (Diagnosed From v2 Public Eval Data)

`v2_coder` (`ckpt_600.safetensors`, `62.85M` params, `0.23%` of 27B) achieved strong public gains where reasoning depth fits inside `~1.5k` tokens:
- **HumanEval+ (`80×`, `<think>`):** `91.5% → 93.3%` (`+1.8 pp`, `-21%` errors, `-18.5%` tokens, `18%` faster wall-clock, beats Base `Inkling-2-Mini` `90.2%`).
- **AIME 2024 (`4k` cap, zero AIME training data):** `53.3% (T=1) → 60.0% (T=2) → 63.3% (T=3, +10.0 pp)`.
- **AIME 2022–24 (`n=90`, `4k`):** `51.1% → 55.6%` (`+4.4 pp`, `-19%` cap hits at `T=3`).
- **Single-stream speed (`mlx-serve` + calibrated BF16 MTP):** `36.7 tok/s` at `T=2` vs `37.1 tok/s` at `T=1` (`99%` parity).

However, v2 exposed **five specific coding bottlenecks** that v3 directly fixes:
1. **Short training traces (`p50 = 650 tok`, `max = 1,650 tok`, `--seq-len 768`):** `data/distilled_coding.jsonl` (`1,941` rows) was far shorter than real multi-function debugging or hard competitive coding (`2k–12k` tokens).
2. **No-think Direct style overwrite (`HumanEval+ Direct: 93.9% → 86.6% (-7.3 pp)`, `MBPP+ Direct: 77.5% → 75.1% (-2.4 pp)`):** Stock `Qwen3.8-27B` (`T=1`) scores `93.9%` on `HumanEval+ Direct` by writing `~250` tokens of brief inline comments/docstrings before returning. Training `v2` on `1,200` terse synthetic `data/coding_tasks.py` bare-code stubs (`40%` no-think, without KL anchoring on Direct coding steps) taught `T=2` to strip all inline reasoning (`858 → 61` tok, `416 → 86` tok) and miss subtle edge cases.
3. **SFT churn without execution feedback (`MBPP+ Think: +10 / -9`, net `+0.3 pp`):** Pure next-token CE cannot distinguish a 1-character bug from a passing fix, causing symmetric churn (`10` fixed, `9` broken, `3` new cap hits) instead of clean asymmetric gains.
4. **Over-weighted synthetic stubs:** `1,200` narrow synthetic `coding_tasks.py` examples biased the adapter away from diverse real-world Python prompts.
5. **Under-trained budget:** `600` steps (`~1,200` examples, `<1` epoch) was still actively converging (`loss: 1.07 → 0.21`).

---

## 2. Starting Checkpoint & Compatibility

Warm-start directly from `v2_coder` (`ckpt_600`):
- **Adapter weights:** `runs/v2_coder/ckpt_600.safetensors` (`240 MB`, `682` plain `FP32` tensors, `62,853,632` params)
  - SHA-256: `b870386115f94c0f685728471795d84ccf9be4fd1880c9de385bdebcabfeec8f`
- **Config metadata:** `runs/v2_coder/ckpt_600.json` (`mode="gated_workspace"`, `core_start=24`, `core_end=40`, `mixer_rank=128`, `entry_rank=128`, `lora_rank=16`, `lora_targets="routing_and_out"`, `coda_lora_rank=16`, `coda_lora_layers=12`, `per_pass_conditioning=true`)
- **Calibrated MTP head (for `LoopMTP` supervision):** `runs/v2_coder/model-mtp.safetensors` (`~790 MB`, 15-tensor BF16)
- **Zero-conversion MLX-on-CUDA portability:**
  - `looped_qwen38.py` has **zero hardcoded Metal dependencies** — our `12.2×` log-space WY GatedDeltaNet scan is pure MLX array ops and line 244 already guards `if use_kernel and mx.default_device() == mx.gpu and mx.metal.is_available():`.
  - `train_loop.py --resume runs/v2_coder/ckpt_600.safetensors` loads the adapter with a fresh LR schedule starting from step 0 (`model.load_adapters(args.resume, strict=False)`).
  - The final v3 `ckpt_*.safetensors` + `model-mtp.safetensors` (`~1 GB` total) drop straight back into `scripts/export_mlx_serve_pack.py` with **zero Zig `mlx-serve` changes**.

---

## 3. Target v3 Dataset Mix (`data/v3_bugopt/sft_train.jsonl`, `8k–12k` Verified Items)

Target sequence lengths: **`1,500–6,000` tokens** (specifically addressing v2's `650`-token ceiling). Format matches `load_external_coding_dataset()` in `data/coding_tasks.py` (`{"task", "prompt", "reasoning", "answer", "source"}`).

| Bucket | Share | Concrete Sources & Construction | Why It Plays to Recurrent Depth |
|---|---:|---|---|
| **1. Bug Localization & Multi-File Repair** | `35%` | SWE-Gym, SWE-smith, DebugBench, + mutation-injected real repos (Python/TS/Rust/C++) with 100–400 line context + failing traceback + verified minimal patch | Multi-pass serial state propagation across call sites & invariants |
| **2. Algorithmic & Performance Optimization** | `25%` | PIE (Performance-Improving Edits), CodeNet / AtCoder `TLE → AC` slow-to-fast verified rewrites with asymptotic complexity analysis | Hold naive $O(N^2)$ logic in workspace while refining to $O(N \log N)$ / $O(N)$ |
| **3. Direct Execution Tracing & Edge-Case Verification** | `20%` | Stateful loops/bitmasks/DP/recursion snippets asking for exact variable state, counterexample input, or bug line — **50% Direct (no `<think>`) / 50% `<think>`** | Removes `<think>` crutch so `L24–39` passes actually simulate execution; fixes `MBPP+ Direct` `-2.4 pp` |
| **4. Hard Algorithms + Math/General Retention** | `20%` | Verified `2k–6k` competitive programming traces (OpenCodeReasoning / CodeContests) + OpenR1-Math / NuminaMath / general instruction retention | Preserves & extends zero-shot AIME (`+10 pp`), HumanEval+ (`93.3%`), and GPQA Diamond |

**Mandatory data quality gates before training:**
- Execute unit tests / verifier scripts on all synthetic/bug-fix/optimization items (buggy code must fail; gold patch must pass 100%; optimization gold must beat naive runtime by `≥2×`).
- Include explicit **edge-case self-check** lines inside `<think>` traces so `T=2` learns to verify boundary cases instead of stopping prematurely.
- Deduplicate against HumanEval+, MBPP+, LiveCodeBench v6, AIME 2022–2025, and GPQA Diamond (zero benchmark contamination!).

### 3.1 Overnight Data Generation on 24 GB Macs (Zero Eval Disruption)

You do **not** need to pause any running v2 evaluations on `M1 Ultra`, `M5 Max`, or `M2 Max` to build the v3 dataset or launch RunPod training:
- **Public pools (`~80%` of v3 SFT — zero LLM inference):** Download, deduplicate, and unit-test-verify SWE-smith, DebugBench, PIE, OpenCodeReasoning, and OpenR1-Math on a **24 GB M4 Mac mini** (pure CPU + Python subprocesses, ~20–30 min).
- **On-policy `Qwen3.8-27B` self-distillation on `2× M5 Pro 24 GB` + `1× M4 24 GB` (`4-bit` rejection sampling):**
  - `Qwen3.8-27B-4bit` (`~15.5 GB`) fits comfortably in `24 GB` unified memory (`~8.5 GB` headroom for macOS + KV cache at `conc=2–4`, `2k–4k` ctx; 8-bit `~29 GB` will not fit).
  - Shard the Direct (no-`<think>`) coding, execution-tracing, and bug-fix prompt pools into 3 slices across the 3 Macs (`~80–110 tok/s` combined) and **keep only solutions that pass 100% of real unit tests & runtime checks** (rejection sampling eliminates 4-bit teacher noise).
- **Zero-disruption RunPod handoff:** `runs/v2_coder/ckpt_600.safetensors` (`240 MB`) and `runs/v2_coder/model-mtp.safetensors` (`790 MB`) are read-only; upload them alongside `data/v3_bugopt/sft_train.jsonl` to RunPod while the 3 eval Macs keep running uninterrupted.

---

## 4. Three-Stage v3 Training Recipe

### Stage 1 — Long-Context SFT (`1,800` steps, warm-start from `ckpt_600`)
Two curriculum phases using `train_loop.py` directly — **tuned from the latest `HumanEval+ Direct` & `MBPP+ Think` findings**:
- **Shrink synthetic stubs (`--n-coding 200 --n-per-latent-task 200`):** Prevents template drift so `≥85%` of SFT comes from diverse real-world bug-fix, optimization, and on-policy Qwen3.8 traces.
- **Protect Direct (no-`<think>`) accuracy (`--thinking-mix 0.80`, `--lam-kl 0.15`):** For the `20%` Direct steps, use **on-policy Stock `Qwen3.8-27B` (`T=1`) unit-test-verified completions** (preserving its `93.9%` docstring/inline-comment style) + Direct execution tracing — **never bare terse stubs** — and apply KL anchoring (`--lam-kl 0.15`, optionally enabled on all Direct steps inside `train_loop.py`) so `T=2` inherits Stock `T=1`'s `93.9%` Direct baseline.
- **Gentler warm-start LR (`3e-5` / `1e-5` → `2e-5` / `7e-6`):** Reduces `+10 / -9` SFT churn while preserving `ckpt_600`'s zero-shot AIME scaling.

**Phase 1A (`seq_len=2048`, `600` steps):**
```bash
python -u train_loop.py \
  --model Qwen/Qwen3.8-27B \
  --resume runs/v2_coder/ckpt_600.safetensors \
  --mtp-weights runs/v2_coder/model-mtp.safetensors \
  --code-data data/v3_bugopt/sft_train.jsonl \
  --n-coding 200 --n-per-latent-task 200 \
  --steps 600 --grad-accum 2 --seq-len 2048 --delta-chunk-size 64 \
  --lr 3e-5 --lora-lr 1e-5 \
  --lam-kl 0.15 --lam-mtp 0.15 --lam-dflash 0.02 \
  --thinking-mix 0.80 --ret-frac 0.25 --max-train-passes 4 \
  --memory-limit-gb 75 --ckpt-every 150 --auto-resume \
  --out runs/v3_bugopt/stage1a_2k
```

**Phase 1B (`seq_len=4096`, `1,200` steps, warm-start from Phase 1A `ckpt_600`):**
```bash
python -u train_loop.py \
  --model Qwen/Qwen3.8-27B \
  --resume runs/v3_bugopt/stage1a_2k/ckpt_600.safetensors \
  --mtp-weights runs/v2_coder/model-mtp.safetensors \
  --code-data data/v3_bugopt/sft_train.jsonl \
  --n-coding 200 --n-per-latent-task 200 \
  --steps 1200 --grad-accum 2 --seq-len 4096 --delta-chunk-size 128 \
  --lr 2e-5 --lora-lr 7e-6 \
  --lam-kl 0.15 --lam-mtp 0.15 --lam-dflash 0.02 \
  --thinking-mix 0.80 --ret-frac 0.25 --max-train-passes 4 \
  --memory-limit-gb 75 --ckpt-every 200 --auto-resume \
  --out runs/v3_bugopt/stage1b_4k
```
*(Note: On 48 GB L40S or if 8-bit VJP is faster on H100, replace `--model Qwen/Qwen3.8-27B` with a local/HF 8-bit `Qwen3.8-27B-8bit` path after passing the 2-minute smoke test in Section 5.)*

### Stage 2 — Execution-Verified RLVR (`GRPO / RLOO`, `200–400` steps) — **MANDATORY FOR v3**
`MBPP+ Think` (`+10 / -9`) confirmed that pure SFT hits a variance ceiling on general coding. Stage 2 RLVR is what converts symmetric `+10 / -9` churn into asymmetric `+N / -0` accuracy gains:
- Implement `scripts/train_v3_rlvr.py` on top of `LoopedQwen38` starting from `runs/v3_bugopt/stage1b_4k/ckpt_1200.safetensors`.
- **Problem pool:** `1,000–2,000` unit-tested bug-fix, optimization (`TLE → AC`), and medium/hard algorithmic problems (with strict subprocess CPU/RAM/timeout sandboxing) — **include `25%` Direct (thinking OFF) prompts alongside `75%` `<think>` prompts** so GRPO explicitly recovers and surpasses Stock `T=1`'s `93.9%` Direct coding score!
- **Group rollouts:** `G = 8` samples per prompt (`temp = 0.7`, `max_tokens = 4096`), alternating `T=2` (`70%`) and `T=3` (`30%`).
  - *Cost-saving option:* Pre-generate offline/iterated rollouts at **\$0** on the local 3-Mac cluster once v2 evals finish, or generate online on H100/H200.
- **Reward function $R(y, T)$:**
  - `+1.00` if 100% of public + hidden unit tests pass (`0.0` otherwise).
  - `+0.25` speedup bonus (optimization bucket) if runtime is `≥2×` faster than naive baseline *and* all tests pass.
  - `+0.30` **depth-contrastive bonus** on problems where greedy `T=1` (stock) fails or hits `TLE`, and `T=2/3` succeeds.
  - `+0.05` conditional brevity bonus **only when `r_pass == 1.0`** (prevents premature stopping while preserving `T=2` latency edge!).
- **Regularization:** KL penalty `β = 0.04` against Stage 1 policy + `T=1` exact-identity preserved structurally (zero `T=1` updates).

### Stage 3 — BF16 MTP Drafter Re-Calibration (`400` steps, `~15 min` on H100)
```bash
python -u train_drafter.py \
  --model Qwen/Qwen3.8-27B \
  --checkpoint runs/v3_bugopt/stage2_rlvr/ckpt_final.safetensors \
  --mode mtp --depth 2 --steps 400 \
  --out runs/v3_bugopt/drafter
```
Verify `draft_top1_agree ≥ 85%` so `T=2` retains `~36–37 tok/s` (`~3.5+` accepts/round) in `mlx-serve`.

---

## 5. RunPod Setup, GPU Sizing & Exact Cost Budget

### Why NOT 24 GB CUDA
- `Qwen3.8-27B` 8-bit (`~29 GB`) and BF16 (`54 GB`) do not fit in 24 GB VRAM.
- 4-bit NF4 (`~18.5 GB` weights + `1 GB` adapter/AdamW + `6–8 GB` looped `T=2..4` activations at `2k–4k`) hits `25.5–27.5 GB` (OOM or trapped at `seq_len ≤ 512`) and introduces quantization drift against 8-bit-trained `ckpt_600.safetensors`.

### Recommended RunPod GPU Tiers (Per-Second Billing)

| RunPod GPU | VRAM | Hourly Rate *(Comm / Secure)* | Stage 1 SFT + MTP | Full v3 *(SFT + RLVR + MTP)* | Notes |
|---|---:|---:|---:|---:|---|
| **1× H100 80 GB ★** | `80 GB` | `~$1.99–$2.69` / `$2.89–$3.99` | `~4–5 hrs` (**\$10–\$14**) | `~6–8 hrs` (**\$15–\$22**) | **Recommended:** fits full BF16 (`54 GB`) + `4k` seq len cleanly |
| **1× H200 141 GB** | `141 GB` | `~$3.59` / `$5.29` | `~3–4 hrs` (**\$11–\$15**) | `~4.5–6 hrs` (**\$16–\$22**) | Same total cost, unlocks `8k` seq len & bigger batch |
| **1× A100 80 GB** | `80 GB` | `~$1.19–$1.39` / `$1.79–$2.19` | `~8–11 hrs` (**\$10–\$15**) | `~12–16 hrs` (**\$15–\$22**) | Cheapest 80 GB option; fits full BF16 |
| **1× L40S 48 GB** | `48 GB` | `~$0.99–$1.09` | `~10–14 hrs` (**\$10–\$15**) | `~15–20 hrs` (**\$16–\$22**) | Requires 8-bit MLX VJP on CUDA (BF16 won't fit) |

### Mandatory 5-Minute Pre-Flight Smoke Test (`~$0.20` on RunPod)
Before running a multi-hour job, run this exact verification on a fresh **RunPod `1× H100 80 GB` (PyTorch/CUDA 12.x image, `150 GB` volume disk)**:

```bash
# 1. Install MLX with CUDA 12 (or cuda13 on CUDA 13 images)
pip install -U "mlx[cuda12]" mlx-lm huggingface_hub safetensors pyarrow

# 2. Verify MLX sees NVIDIA GPU
python -c 'import mlx.core as mx; print("device:", mx.default_device(), "cuda:", mx.cuda.is_available() if hasattr(mx, "cuda") else "ok")'

# 3. Clone repo on v3 branch & copy ckpt_600.safetensors + model-mtp.safetensors
git clone https://github.com/jasontitus/loopedqwen.git && cd loopedqwen
git checkout -b feat/v3-bugopt
# (scp runs/v2_coder/ckpt_600.{safetensors,json} and runs/v2_coder/model-mtp.safetensors to Pod)

# 4. 2-step smoke test (BF16 first — guaranteed cuBLAS kernels; optionally test 8-bit too)
python -u train_loop.py \
  --model Qwen/Qwen3.8-27B \
  --resume runs/v2_coder/ckpt_600.safetensors \
  --mtp-weights runs/v2_coder/model-mtp.safetensors \
  --steps 2 --grad-accum 1 --seq-len 2048 --delta-chunk-size 64 \
  --memory-limit-gb 75 --out runs/v3_bugopt/smoke_test
```

**Check on smoke test:**
1. Peak VRAM `< 72 GB` at `seq_len=2048` and `< 76 GB` at `seq_len=4096`.
2. `loss` starts low (`~0.2–0.5`, confirming `ckpt_600` loaded cleanly without key mismatch!).
3. Step time is `≤ 8–12s/step` on H100 (confirming Tensor Core acceleration, not CPU fallback).
4. **Remember to terminate the pod AND delete the network volume** after downloading `ckpt_final.safetensors` + `model-mtp.safetensors` (`~1 GB` total) back to your Mac!

---

## 6. Success Criteria (When v3 Promotes Over v2)

Drop the trained `runs/v3_bugopt/` checkpoint + calibrated BF16 MTP into `scripts/export_mlx_serve_pack.py` on M5 Max and verify:
1. **100% bit-exact `T=1` parity** vs. stock `Qwen3.8-27B` (`scripts/verify_mlx_serve_parity.py`).
2. **`T=2` MTP speed preserved:** `≥ 34 tok/s` single-stream on M5 Max (`≥ 3.2` accepts/round).
3. **Clear coding & debugging win over v2 `ckpt_600`:**
   - **HumanEval+ Direct (`n=164`, thinking off):** Eliminate the `-7.3 pp` style-overwrite regression → match or beat stock `93.9%` (`≥ 94%`).
   - **MBPP+ Direct (`n=378`, thinking off):** Recover the `-2.4 pp` dip → beat stock `77.5%` (`≥ 79%`) while keeping token savings.
   - **MBPP+ Think (`n=378`):** Turn `+10 / -9` (`+0.3 pp`) SFT churn into a clean `+2–3 pp` win (`≥ 85%` vs stock `82.5%`).
   - **HumanEval+ Think (`n=164`):** Maintain or beat `93.3%` (`≥ 93.3%`).
   - **LiveCodeBench v6 (`n=175`, `16k`):** Meaningful `+3–5 pp` gain over stock `T=1` and v2 `T=2`.
   - **Bug-fix / Optimization eval (DebugBench / PIE / SWE-bench Lite subset):** Clear `+5–10 pp` win over stock `T=1` at `T=2` and monotonic gain at `T=3`.
---

## 7. Live Execution Log, vLLM Acceleration & Adjusted Schedule (2026-11-26)

### Completed Milestones
1. **Verified Zero-Contamination v3 Dataset (`sliderforthewin/loopedqwen-v3-staging/v3_data/`):**
   - `9,040` SFT items (`5,488` `≤2k`, `7,392` `≤4k`, `p90=4,867`, `max=6,000` tokens), `735` unit-test-verified Qwen3.8 Direct coding completions (`84.1%` pass rate), and `2,273` unit-tested Python RLVR tasks (`rlvr_pool.jsonl`), deduped against `3,929` public benchmark prompts (`100,632` 8-grams).
2. **Stage 1A (`seq_len=2048`, `600/600` steps — COMPLETE):**
   - Saved at `runs/v3_bugopt/stage1a_2k/ckpt_600.safetensors` (`62.73 GB` peak on H100).
   - **Representative vLLM Eval Findings (`runs/v3_bugopt/V3_SCORECARD.md`):**
     - Eliminated `>83%` of v2's Direct style-overwrite drop (`HumanEval+ Direct`: `-7.3 pp` in v2 → `-1.2 pp` in Stage 1A).
     - Clear `<think>` reasoning & competitive coding gains at `T=2`: **`LiveCodeBench v6 +10.0 pp`** (`70.0%` vs `60.0%`, `+10/-4`, `-56.5%` cap hits, `-39.4%` tokens), **`AIME 2024 +6.7 pp`** (`53.3%` vs `46.7%`), **`MMLU-Pro +2.1 pp`** (`80.0%` vs `77.9%`), **`HumanEval+ Think +0.6 pp`** (`-38%` cap hits, `-15.5%` tokens), `GPQA Diamond 86.7%` (`0` caps), `AIME 2025 70.0%`.
     - Exposed `<think>` length compression (`665 → 281` tok) on `HumanEvalFix` caused by short `≤2k` synthetic mutation traces without `<think>` KL anchoring.
3. **Native vLLM `0.34.0` CUDA Port (`vllm_looped_qwen38/` — COMPLETE, `25–46×` Speedup):**
   - `LoopedQwen3_5ForCausalLM` shares base weights by reference (`0 GB` duplication), allocates independent per-pass FlashLinearAttention GDN + FlashAttention caches across `80` (`T=2`) and `96` (`T=3`) layers, and runs at **`593–1,655.5 tok/s`** on H200 (`100%` exact score parity with MLX).

### Adjusted vLLM-Accelerated Training & Eval Plan
1. **Stage 1B — Eval-Tuned Curated `4k` SFT (`600` steps, `~2.4 hrs`, `~$7–$10` on H100 — ACTIVE):**
   - Warm-starts from `stage1a_2k/ckpt_600.safetensors` (`--skip-1a`).
   - Folds in all 4 Stage 1A eval fixes: `--kl-on-all` (`--lam-kl 0.20`), `--match-effort-to-len`, `--t2-prob 0.65`, and `sft_train_4k_curated.jsonl` (drops `<550`-char synthetic `<think>` templates; `2×` upsamples verified Qwen3.8 Direct coding traces; `--ext-coding-frac 0.95`).
2. **Stage 2 — vLLM-Accelerated Outcome-Verified RLVR (`250` steps, `~1.3 hrs`, `~$5–$6`):**
   - Generates group rollouts (`G=8`) on `rlvr_pool.jsonl` + multi-condition bug-repair tasks at `1,200+ tok/s` via `vllm_looped_qwen38` (~18 min rollout generation vs. ~8 hrs in MLX-CUDA), then updates `LoopedQwen38` on unit-test-verified `T=2 > T=1` wins (`75%` `<think>` + `25%` Direct).
3. **Stage 3 — BF16 MTP Drafter Alignment (`400` steps, `~0.5 hrs`, `~$2`) + Final Full External-Settings `64k`/`80k` Scorecard (`~1.8–2.2 hrs`, `~$14–$18`):**
   - Re-calibrates `model-mtp.safetensors` for `mlx-serve` local deployment.
   - Runs **`scripts/vllm_eval_uncapped.py --mode full-external --passes 1,2,3`** comparing **unmodified Stock `Qwen/Qwen3.8-27B` (`T=1`)** vs **Final v3 Adapter at `T=2` AND `T=3`** across **100% un-subsampled external benchmarks** under Qwen's official sampling & high output caps (`temp=1.0, top_p=0.95, top_k=20, effort=xhigh`, `max_tokens=81,920` reporting both `64k` and `80k` caps): `AIME 2024` (`n=30`), `AIME 2025` (`n=30`), `LiveCodeBench v6` (`n=175`), `GPQA Diamond` (`n=198`), `MMLU-Pro` (`n=500`), `HumanEval+` (`n=164` Think & Direct), `MBPP+` (`n=378` Think & Direct), and `HumanEvalFix` (`n=164`).
   - **Total Remaining ETA & Cost:** **~5.5–6.0 hours end-to-end**, **~$28–$35 total** (within existing RunPod balance).
4. **No math regression:** Preserve and extend zero-shot AIME 2024/2025 scaling at both `T=2` and `T=3` (`90+%` uncapped regime) and GPQA Diamond accuracy (`~87–90%`).
5. **Post-v3 Gate 0 Deep-Recurrence Probe (`T = 1..6`, `docs/V4_DEEP_PLAN.md`, `~20 min`, `~$1.80` on H200):** Immediately after the full v3 external comparison completes, run the zero-training `T = 1, 2, 3, 4, 5, 6` scaling sweep (`VLLM_LOOPED_CLAMP_PASS_IDX=2` vs. unclamped) on `v3/ckpt_final` across `AIME 2025`, `AIME 2024`, and multi-file bug repair to evaluate `v4_deep` viability.
