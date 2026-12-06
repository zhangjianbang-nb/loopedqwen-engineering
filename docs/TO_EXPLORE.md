# Open Directions & Optimizations to Explore

This document captures concrete, high-ROI engineering and research experiments ready to test on top of **Looped Qwen3.8-27B** (`v3.1 + LoopCD`) — along with exact implementation notes and architectural gotchas so contributors can prototype them quickly.

---

## 1. Loop-Aware Mixed-Precision ("Cliff + Core Protection") & Offline Gauge Folding (`24–32 GB` Macs)

**Goal:** Close nearly all of the `4-bit → 8-bit` coding/math accuracy gap on `24–32 GB` Apple Silicon Macs for only **`+1.5–2.0 GB`** (`~4.6 bpw` total vs. `15.2 GB` uniform 4-bit), with **zero engine forks, zero Zig plugin recompilation, and zero adapter retraining**.

### Part A — Loop-Aware `4 / 6 / 8-bit` Allocation (~30-line script, ~10 min to build)
In a looped model, PTQ quantization noise is **not** uniform across layers:
- **Recurrent core (`L24..39`, 16 layers):** Executed **`T = 3` times per token**, so 4-bit rounding errors compound across passes (`1 + ρ + ρ²`).
- **Boundary / seam cliffs (`L0`, `L23`, `L63`, `lm_head`):** `L0` absorbs the embedding residual cliff, `L23` produces the frozen `WorkspaceEntry` anchor `a` reused on every pass, and `L63` feeds both `lm_head` and the pre-norm BF16 MTP drafter.

**Drop-in compatibility:** `Reader.solveQuant` in [`plugins/looped_qwen38/plugin.zig`](../plugins/looped_qwen38/plugin.zig) and `mlx-lm` **already** infer `bits` (`4`, `6`, or `8`) and `group_size` dynamically per tensor from `(weight.shape[-1] * 32) / in_dim` and `in_dim / scales.shape[-1]`. Keeping whole layers uniform (`4-bit`, `6-bit`, or `8-bit` at `group_size=64`) also preserves `joinRows` fused `qkv` and `gate_up` kernels in `mlx-serve`:

| Layer Group | Count | Executed per Token | Precision (`gs=64`) | Approx. Footprint |
|---|---:|---:|---|---:|
| Entry/Anchor/Exit Cliffs (`L0`, `L23`, `L63`, `lm_head`) | `3` layers + head | `1×` | **`8-bit` affine** | `~2.1 GB` |
| Recurrent Core (`L24..39`) | `16` layers | **`3×`** | **`6-bit` affine** | `~5.3 GB` |
| Remaining Prelude & Coda (`L1..22`, `L40..62`) | `45` layers | `1×` | **`4-bit` affine** | `~9.8 GB` |
| **Total Trunk Pack** | `64` layers | — | **`~4.65 bpw` mixed** | **`~17.2 GB`** *(fits 24–32 GB Macs)* |

### Part B — Offline Diagonal Gauge Equilibration (`G1–G3`) + Adapter Conjugation
Inspired by [`Moissanite-Labs/siliqwen`](https://github.com/Moissanite-Labs/siliqwen) (`gauges.py`): before quantizing `BF16 → 4/6-bit`, exact diagonal similarity transforms can balance outlier channels across `RMSNorm ↔ Linear` boundaries with **zero runtime ops**:
- **`G1` (`input_layernorm ↔ in_proj_qkv/a/b/z` or `q/k/v`):** Scale `input_layernorm.weight` by $s^{-1}$ and column-scale downstream projection inputs by $s$. Works across all `48` GatedDeltaNet and `16` Gated Attention layers.
- **`G2` (`post_attention_layernorm ↔ gate_proj, up_proj`):** Scale `post_attention_layernorm.weight` by $s^{-1}$ and column-scale `gate_proj` / `up_proj` by $s$.
- **`G3` (`RoPE q_norm ↔ k_norm` 2D rotation-pair balancing):** Apply matching scalar factors `(c_p, c_p)` across each 2D RoPE frequency pair `(k, k + d_rot/2)` on `q` and inverse `(1/c_p, 1/c_p)` on `k` (`16` Full Attention layers).
- **LoRA Adapter Conjugation (Zero Retraining):** Whenever a projection wrapped by our `v3.1` LoRA (`L24..39` core + `L40..51` coda) has its input columns scaled by $S = \mathrm{diag}(s)$, multiply the corresponding `lora_a` columns in `ckpt_200.safetensors` by $S$ (`lora_a' = lora_a @ S`) so $(W S + \frac{\alpha}{r} B (A S))(S^{-1} x) \equiv (W + \frac{\alpha}{r} B A) x$ holds identically.
- **Architectural Gotcha — Skip `G4` (`v ↔ o` Walsh-Hadamard) on `Qwen3.8`:** Unlike `Qwen2.5`, `Qwen3.8-27B` uses **Gated Attention**: `o_proj(SDPA(q, k, v) ⊙ sigmoid(gate))`. Because elementwise `⊙ sigmoid(gate)` sits between `SDPA` and `o_proj`, an orthogonal Hadamard matrix $H$ applied to `v_proj` does **not** commute past the sigmoid gate (`(u H) ⊙ σ(g) ≠ (u ⊙ σ(g)) H`). Stick to `G1–G3`!

**Fastest A/B Test Protocol:**
1. Run an offline conversion script over `Qwen/Qwen3.8-27B` (BF16) producing `Looped-Qwen3.8-27B-Mixed468` (with and without `G1–G3` gauge folding).
2. Benchmark on `LiveCodeBench v6` (`n=60` stratified @ `64k`) and `AIME 2025` (`n=30` @ `24k`) against uniform `4-bit` (`ddalcu/Qwen3.8-27B-MLX-Serve-4bit`) and uniform `8-bit`.

---

## 2. CUDA-Graph `LoopedQwen3_5MTP` Speculator for Single-User `vLLM` (`2×+` Low-Batch `tok/s`)

**Goal:** Bring Mac's **`3.57` accepted drafts/round** speculative speedup to single-user (`BS = 1..4`) CUDA deployments (e.g. Cursor / Claude Code pointed at a single L40S or H100).

- Today [`modeling_looped_qwen3_5.py`](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py) strips stock uncalibrated `mtp.*` weights (`"mtp.": None`) and relies on `vLLM` continuous batching (`BS = 32..64`).
- Adding a registered `LoopedQwen3_5MTP` proposer in `vllm_looped_qwen38` that auto-downloads our calibrated `model-mtp.safetensors`, feeds `LoopedQwen3_5Model`'s **pre-norm** `L63` hidden state, and uses `num_speculative_tokens_per_batch_size` (`K=3` for `BS=1..4`, `K=0` for `BS >= 8`) stays 100% inside `vLLM` V1 CUDA Graphs with zero CPU sync overhead.

---

## 3. Per-Token Adaptive Halting (`T=2` on Boilerplate, `T=3 + LoopCD` on Hard Steps)

**Goal:** Save ~`20%–30%` core FLOPs and cache bandwidth during decode without losing `T=3 + LoopCD` reasoning accuracy.

- During generation, syntax/boilerplate tokens (`import`, indentation, closing braces) already converge after Pass 1 (`m_1`), whereas algorithmic branching tokens exhibit large late-pass updates `||m_1 - m_0|| / ||m_1||`.
- Gating Pass 2 (`p = 2`) on the per-token relative step ratio (or learning a lightweight scalar halting head on `m_1`) lets trivial tokens exit early while preserving `T=3 + LoopCD` where extra latent depth flips answers.
- *(Note for hybrid GatedDeltaNet + KV caches:* When skipping Pass 2 on token $t$, Pass-2 KV/GDN state either needs a cheap state-carry/no-op update or token-routing mask so future `T=3` tokens see consistent sequence positions — making sequence-level or chunk-level adaptive depth an especially clean first step.)*

---

## 4. Stage 1 & Stage 2 Training on `Qwen3.8-Flash-Next` (`qwen4_exp` 125B-A6B MoE)

**Goal:** Validate whether looping middle MoE + QSA + 4-stream Hyper-Connection blocks yields the same `-50%+` `<think>` compression on a `6B`-active sparse model (`140+ tok/s` on M5 Max).

- Complete MLX training + MTP/DFlash2 code ([`qwen4_exp_mlx.py`](../qwen4_exp_mlx.py), [`looped_qwen38_flash.py`](../looped_qwen38_flash.py), [`scripts/train_flash_loop.py`](../scripts/train_flash_loop.py)) and zero-fork `vLLM` serving ([`modeling_looped_qwen4_exp.py`](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py)) are already implemented and invariant-tested (`tests/test_flash_loop_invariants.py`, `tests/test_vllm_flash_plugin.py`) — see [`docs/QWEN38_FLASH_LOOP_DESIGN.md`](QWEN38_FLASH_LOOP_DESIGN.md).

---

## 5. Problem-Selective Deep Recurrence (`T=4..8`)

**Goal:** Establish whether training for six to eight core passes provides additional reasoning capability on difficult, genuinely sequential problems, rather than increasing depth for every request. Keep the existing fast `T=2/3` adapters as the default until a deeper specialist demonstrates a quality/cost advantage.

**Evidence:** The [completed v3 Gate 0 depth sweep](V4_DEEP_PLAN.md) on BF16 Qwen3.8-27B (30 AIME 2025 problems, 24k token cap) reported:

| Total core passes (`T`) | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| AIME 2025 correct | 22/30 | 23/30 | 24/30 | 26/30 | 26/30 |
| Accuracy | 73.3% | 76.7% | 80.0% | 86.7% | 86.7% |

At `T=4`, mean generated tokens fell from 19,567 to 9,605 (~51% fewer than stock). `T=5` retained the accuracy with a clamped adapter slot beyond the trained `T=4` horizon. This is promising but small-sample evidence, not proof of statistical significance, monotonic scaling to `T=6/8`, or a wall-clock speedup. AIME 2024 was near saturation, and HumanEvalFix at `T=4/5` still trailed stock despite recovering from the `T=2` regression. The deeper-training roadmap already exists in [`V4_DEEP_PLAN.md`](V4_DEEP_PLAN.md); this is a targeted evaluation and deployment extension of it.

**Experiment design:**

- First sweep the existing checkpoint at `T=1,2,3,4,5,6,8` (where runtime/cache support and repeated-slot semantics are validated). Record failures or instability rather than treating extrapolation as trained capability. Then train a separate depth-conditioned `T=4..8` specialist with explicit six- and eight-pass supervision; compare to a matched `T=2/3` training control and the current adapter. Preserve the shallow operating point via retention or separate adapter selection.
- Prioritize held-out hard competition mathematics (AIME and HMMT), difficult algorithmic coding (hard LiveCodeBench and held-out kernel optimization), multi-file bug localization/repair, and controlled state-tracking, pointer-chasing and execution simulation with increasing chain lengths. Include a latent-only version with a verified answer-only protocol so textual chain-of-thought cannot conceal a ceiling effect. Do not use scored evaluation items as training data.
- Compare identical problems, checkpoints, precision, sampling policies and token caps; report paired per-problem wins/losses and uncertainty over independent tasks and repeated samples. Run both fixed output-token-budget and matched total-compute/wall-clock comparisons against shallower models allowed longer textual reasoning. Record cap hits, total generated tokens, effective layer visits, latency and memory. Keep LoopCD off for the initial depth comparison; tune it separately on validation data.
- Test difficulty-aware escalation only if deeper passes yield repeatable held-out gains: start with request-level selection of `T=2/3` vs `T=4/6/8`, using a held-out routing policy or calibrated uncertainty signal. Compare against fixed-depth and random-routing baselines at equal mean compute. Token-level escalation requires correct pass-specific KV/GDN state handling.
- Evaluate low-depth drafting/high-depth verification (e.g. [Floodgates](https://www.alphaxiv.org/abs/2611.33896)) as an independent performance experiment, including acceptance rates and end-to-end latency against existing MTP. Do not trade verifier correctness for speed.

**Go/no-go:** Promote deeper recurrence only for task families with reproducible gains over both the current shallow adapter and equal-budget textual reasoning; otherwise retain it as an experimental mode. Six- and eight-pass accuracy gains remain unverified.

---

## 6. Can Looped Qwen improve its own recurrent adapter?

**Proposed study.** Can Looped Qwen3.8-27B use its graded coding failures and pass-boundary activations to choose an adapter edit that beats both its original checkpoint and a cheap parameter sweep? Start with Qwen so the budget covers repeated sessions and fresh problems. Fan et al. found that Qwen3.5-27B could improve held-out math accuracy. Each session began from the base checkpoint, and five of eight sessions withdrew their edits. Our experiment changes the checkpoint, task and editable weights. [Paper, Appendix E.9](https://arxiv.org/html/2611.21885#A5.SS9)

### Test plan

1. **Fix the serving configuration.** Use the dense 27B v3.1 adapter, two passes (`T=2`), thinking enabled and LoopCD off (`ω=0`). Pin the base and adapter revisions, engine, precision, prompt template, sampler and grader. Start at a 24,576-token output cap and provision context for the prompt as well. At this depth the entry module mixes the layer-23 anchor and first core-pass result before repeating layers 24–39. This gives us one intervention point. [Dense Qwen forward path](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
2. **Freeze the splits before running the editor.** Suggested pilot sizes are 32 practice, 32 validation and 128 final coding problems with executable tests. Stratify by difficulty and problem source, group duplicates and variants, and exclude known training, checkpoint-selection and previous benchmark items from the final set. Save problem IDs, source revisions and split hashes. Use the published LiveCodeBench results to check the harness. Draw the final set from fresh tasks. [Existing coding grader](../scripts/eval_public_coding.py)
3. **Check the harness and diagnose failures.** Load an unchanged adapter copy and verify identical greedy tokens on fixed smoke prompts. Apply a known nonzero entry edit, check that the second-pass input changes, then restore and reproduce baseline output with fresh caches. On practice items log strict correctness, missing final code, cap hits, wrong completed solutions and regressions. Expose summary statistics such as cosine similarity and RMS distance between the anchor and first-pass output at matched token positions. Record which failure class the editor predicts its edit will improve.
4. **Run independent edit sessions.** Start each session from the pinned two-pass adapter. Give the same Qwen model practice prompts, its outputs, grades and activation summaries. Ask it to choose a bounded weight edit or withdraw. For the first pilot, permit a scalar multiplier in [0.5, 1.5] on the learned state-carry gate for the second-pass entry. Write a candidate adapter copy and record the exact tensor, transformation and checksum. Verify the runtime loads the change, including any pre-folding. Keep every other weight fixed. Prototype the activation capture and candidate export before the first scored run.
5. **Match the search budgets.** Run three editor sessions with at most two candidate evaluations each. Give the sweep the same six practice evaluations on the same items and seeds, with multipliers 0.5, 0.7, 0.9, 1.1, 1.3 and 1.5. Each method nominates one candidate by practice pass@1, breaking ties by fewer mean tokens. Give each nominee one paired validation check against the original. Retain the candidate only for a positive validation gain, otherwise use the original. Log withdrawals, all attempts, editor tokens and GPU-hours. Freeze both selections before opening the final set. This initial search measures the value of model-guided gate selection within a deliberately small edit space.

### Evaluation plan

| Final arm | Question |
|---|---|
| Original two-pass v3.1 adapter | How many problems does the starting checkpoint solve? |
| Same adapter with the sweep-selected edit | How much can ordinary tuning recover? |
| Same adapter with Qwen's selected edit | Does failure-guided self-editing add value at the same serving depth? |

- **Primary endpoint.** Run all three arms on identical final problems with two predeclared sampling seeds per problem. Score each generation independently using strict pass@1 (final code passes all tests). Count missing answers and cap hits without passing final code as failures. Average the two scores within each problem. Report paired percentage-point gains against each comparator, win/loss counts by seed and 95% paired bootstrap intervals resampling whole problems. Keep both seeds and all arms together in each resample.
- **Efficiency and mechanism.** Report cap-hit rate, mean and median generated tokens, latency, serving GPU-hours and edit-search cost. Show which baseline failures became passes and which formerly passing solutions broke. Compare completed-but-wrong and unfinished outputs separately. For a cheap deployment regression check, also run all three arms on a fixed direct-answer coding subset and disclose its pass@1 change.
- **Reproducibility.** Save the run manifest, edit transcripts, candidate hashes, per-problem generations and grades, and the paired analysis. Isolate result caches by adapter hash, depth, decoding configuration, split and seed. Time a small practice batch first and estimate total device-hours before scheduling the full run. [Existing vLLM evaluation runner](../scripts/vllm_eval_uncapped.py)
- **DeepSeek decision.** Advance if the Qwen edit gains at least 3 percentage points over both comparators on the final set, both paired intervals exclude zero, the gains have the same sign on each seed, and mean generated tokens stay within 5% of the original. These are proposed spending thresholds. Wide intervals count as inconclusive. If the sweep matches the editor, retain the cheaper tuning method. On success, repeat the protocol on Looped DeepSeek at two passes with its own editor, fresh tasks and a native entry-gate edit. [DeepSeek adapter design](https://github.com/jasontitus/dsv41-loop-eval/blob/main/vllm_loop/DESIGN.md)

### Follow-up: does looping itself help self-rewriting?

A successful gate edit establishes that the loop offers a useful place to intervene. To measure whether recurrence makes self-editing more effective, run four arms on a new locked set: one pass before and after self-editing, and two passes before and after self-editing. Give each model the same bounded edit family on a late coda projection active at both depths, with matched search budgets. Verify the edit changes the projection output in each arm. Compare the gain from editing at two passes minus the gain from editing at one pass, with a paired interval over problems. Report wall-clock cost at each depth alongside fixed-token-budget accuracy.

---

## 7. On-Policy Self-Distillation (OPSD) + Dual Progressive Margin for Looped Adapters

**Source & motivation:** Community feedback from a builder extending our looped-adapter setup onto **Gemma 4**, pointing to **Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models (`OPSD`)** ([Zhao et al., `arXiv:2601.18734`](https://arxiv.org/abs/2601.18734) / [post link](https://t.co/6ugEsxohGA)):

> *"Hey Jason, I'm building on your looped-adapter setup (on Gemma 4) and tried On-Policy Self-Distillation, which worked noticeably better than SFT without off-policy drift. With your fast rollouts + Dual Progressive Margin, might be worth a shot too"*

### Why OPSD Directly Targets Our SFT Off-Policy Drift
- **The off-policy mismatch in looped SFT:** During offline teacher-forced SFT (`v3` Stage 1 on Qwen, `R5-A` and `v4.1` on DeepSeek-V4.1), Pass `T` is supervised on `T=1` stock reasoning traces (`~18k` tokens), whereas at inference Pass `T` naturally compresses `<think>` chains by `30%–53%` (`~9k–14k` tokens) and visits a different hidden-state trajectory. Over-stepping offline SFT causes formatting/tool-call drift (e.g., `Agentic19` churn between `R5-A` and `v4.1`, or `Direct` prose regressions before retention), while pure sparse-reward RLVR (`GSPO`) gets zero gradient signal on hard problems where all $G$ rollouts fail unit tests.
- **How OPSD fixes both:**
  1. **On-policy student rollouts ($y \sim \pi_\theta(\cdot \mid x, T)$):** The looped student (`T=2` or `T=3`, seeing only problem prompt $x$) generates its own compact `<think>` rollout at **`500–1,100 tok/s` batch** via our `FULL_DECODE_ONLY` CUDA-Graph + fused BF16 `addmm` LoRA `vLLM` stack.
  2. **Privileged in-context teacher ($p_{\text{priv}}(\cdot \mid x, y^\star, y_{<t})$):** The frozen `T=1` base model (seeing both prompt $x$ and a verified reference solution / unit-test fix $y^\star$ in its prompt context) scores the **student's exact generated rollout tokens** $y_{1..L}$ in a single cheap forward pass — providing dense, token-level directional supervision on failed and passing rollouts alike, with zero distribution mismatch.

### Pairing OPSD With Dual Progressive Margin (`Pass T < Pass T-1 < Pass 0`)
- Standard OPSD minimizes per-token reverse/generalized JSD $D(p_T(\cdot \mid x, y_{<t}) \,\|\, p_{\text{priv}}(\cdot \mid x, y^\star, y_{<t}))$ on student-sampled prefixes $y_{<t}$.
- In our looped architecture, evaluating the student on its own rollout $[x, y]$ produces `Pass 0` (`d=1`, stock unprivileged base on $[x, y]$), `Pass T-1`, and `Pass T` logits in one forward sweep. Replacing ground-truth NLL in our detached chunked-head loss ([`LOOP_VRAM_AND_VLLM_CUDAGRAPH_OPTIMIZATIONS.md`](https://github.com/jasontitus/mlx-stq-trainer/blob/main/docs/LOOP_VRAM_AND_VLLM_CUDAGRAPH_OPTIMIZATIONS.md)) with privileged-teacher KL yields an **On-Policy Progressive Margin**:
  $$\mathcal{L}_{\text{OPSD-Loop}} = \bar{D}_T + \lambda_1 \max\!\bigl(0,\, \bar{D}_T - \mathrm{sg}(\bar{D}_{d=1}) + m_1\bigr) + \lambda_2 \max\!\bigl(0,\, \bar{D}_T - \mathrm{sg}(\bar{D}_{T-1}) + m_2\bigr)$$
  where $\bar{D}_p = \frac{1}{|y|}\sum_{t \in y} D_{\text{KL}}\!\bigl(p_p(\cdot \mid x, y_{<t}) \,\|\, p_{\text{priv}}(\cdot \mid x, y^\star, y_{<t})\bigr)$ (computed via top-128 sparse logits + tail mass).
- Every extra recurrent pass is explicitly forced to extract *more* of the privileged reference solution's signal from problem $x$ alone than shallower passes, without ever forcing the student onto off-policy teacher token sequences.

### Pilot Protocol
1. **Fast validation on `Qwen3.8-27B` / `Qwen4-35B-A3B` (then `DeepSeek-V4.1`):** Start from the Open-Channel SFT checkpoint (`T=3`, `L_readout` frozen), 512 decontaminated hard coding + multi-turn repo-bugfix prompts with verified reference solutions $y^\star$ (held-out disjoint from `lcb53`, `AIME 2025`, `GPQA`, and `Agentic19`).
2. **3-way controlled comparison at matched rollout/token budget:**
   - Arm A: Offline SFT + Dual Progressive Margin on verified $y^\star$ traces (current `v4.1` recipe).
   - Arm B: OPSD without progressive margin ($\lambda_1 = \lambda_2 = 0$).
   - Arm C: **OPSD + Dual Progressive Margin** ($\lambda_1, \lambda_2 > 0$) + `20%` online unprivileged `s_0` KL retention on multi-turn tool calls.
3. **Endpoints:** Paired Pass@1 and token count on uncapped `LiveCodeBench v6` (`64k`), `AIME 2025`, and multi-turn `Agentic19` repo bugfixing (specifically testing whether OPSD eliminates the SFT coding-vs-agentic trade-off).
