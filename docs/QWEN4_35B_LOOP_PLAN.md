# Looped Qwen4-35B-A3B (`qwen4_moe`) — Architecture, Self-Distillation, & Cost Plan

## 1. Executive Summary

This document specifies the architecture, on-policy trace generation pipeline, **Wide-Open-Channel (`v4.1`)** training recipe, mandatory **`d=1` single-pass ablation protocol**, and cloud compute budget for looping **`Qwen/Qwen4-35B-A3B`** (`Qwen/Qwen4-35B-A3B-FP8`, `model_type="qwen4_moe"`). *(For the companion Hopper/Blackwell `vLLM` & PyTorch/Triton engine optimization guide — UVA pinned PLE offload, FP8 QSA indexer KV, CuTe-DSL delayed-HC preservation, `fla-core`, and 3-way parallel eval sharding — see [`docs/QWEN4_ENGINE_OPTIMIZATIONS.md`](QWEN4_ENGINE_OPTIMIZATIONS.md).)*

Because `Qwen4-35B-A3B` activates only **`~3.8B` parameters per token** (`256` routed experts, `top_k=8`, `moe_intermediate_size=512`, `hidden_size=2048`, `hc_count=4`) and places its `20.5 GB` N-gram Per-Layer Embedding (`PLE`) sidecar at physical `layers[1]` (`ple_layer_ids=[2]`), **looping `L12..27` (`4` hybrid macro-blocks = `16` layers) adds only `~1.5B` active parameters of compute per extra pass** while keeping all `256` expert weight banks shared by reference (`0` duplicate expert VRAM). Combined with **Boundary-12 anchor caching** (which runs `L0..11 + PLE` once and unloads the `20.5 GB` PLE table during SFT), the entire pipeline — self-distilling `~8,700` execution-verified traces, training Two-Phase Open-Channel SFT + Contrastive RLVR + MTP drafter, and running 5-arm `vLLM` evaluation — fits on a **single `80 GB / 94 GB H100` (`$2.39–$3.19/hr`)** for **`~$29–$43` end-to-end** (`~$45–$60` including one tuning iteration buffer).

---

## 2. Repository Support Added for `Qwen/Qwen4-35B-A3B`

All core MLX, `vLLM`, training, distillation, and parity-test modules are now wired for `40`-layer `qwen4_moe`:

1. **[qwen4_exp_mlx.py](../qwen4_exp_mlx.py):**
   - Added `QWEN4_35B_A3B_TEXT_DEFAULTS` (`model_type="qwen4_moe_text"`, `num_hidden_layers=40`, `hidden_size=2048`, `hc_count=4`, `hc_lowrank=256`, `num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=256`, `num_experts=256`, `num_experts_per_tok=8`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `ple_layer_ids=[2]`, `max_position_embeddings=1_048_576`).
   - Added automatic `qwen4_moe` / `qwen4_moe_text` config resolution in `ModelArgs.from_dict` and exported `Qwen4MoeTextModel`, `Qwen4MoeMTP`, and `load_qwen4_moe_model`.
2. **[looped_qwen38_flash.py](../looped_qwen38_flash.py):**
   - Added `default_qwen4_loop_geometry(40)` -> **`Prelude L0..11` (`12L`) + `Core L12..27` (`16L`) + `Coda L28..39` (`12L`, `coda_lora_layers=8` freezing `L36..39`)**, `DFLASH2_QWEN4_35B_DEFAULT_LAYERS = (3, 11, 19, 27, 35)`, and `FlashLoopConfig.for_num_layers(40)` (`Qwen4MoeLoopConfig` / `LoopedQwen4Moe`).
   - Upgraded `HCWorkspaceEntry` and `HCCrossPassMixer` with per-stream `delta_rms_match=True`, `anchor_dropout`, `force_carry`, `compute_prelude`, `compute_pass0_from_anchor`, `forward_control_t1` (`d=1` single-pass LoRA mode), and `gate_diagnostics()`.
3. **[vllm_looped_qwen38/layers.py](../vllm_looped_qwen38/vllm_looped_qwen38/layers.py), [modeling_looped_qwen4_exp.py](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py), & [__init__.py](../vllm_looped_qwen38/vllm_looped_qwen38/__init__.py):**
   - Added `rms_match_per_stream` + `rms_flag` buffer to `HCPreFoldedWorkspaceEntry` and `HCPreFoldedCrossPassMixer` (preserving CUDA-Graph buffer `data_ptr()`s across `reload_loop_adapters` hot-swaps).
   - Auto-selects `core_start=12, core_end=28, coda_lora_layers=8` when `hf_text_config.num_hidden_layers == 40`.
   - Added `VLLM_LOOPED_CONTROL_T1=1` (`d=1` single-pass LoRA ablation on the exact `40`-layer base graph with zero extra pass shells) and registered `LoopedQwen4MoeForCausalLM` & `LoopedQwen4MoeForConditionalGeneration`.
4. **[scripts/train_flash_loop.py](../scripts/train_flash_loop.py) & [scripts/distill_qwen4_35b_traces.py](../scripts/distill_qwen4_35b_traces.py):**
   - Wired Two-Phase Open-Channel SFT (`--delta-rms-match`, `--freeze-lora-steps`, `--gate-lr`, `--lam-margin`, `--lam-prog`, `--elide-think-prob`, `--lam-stop 0.0`, `--train-control-t1`) and batched `vLLM` execution-verified on-policy trace distillation with built-in zero-contamination scrubbing.
5. **[looped_head_optim.py](../looped_head_optim.py) & [loop_guards.py](../vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py) (VRAM & `vLLM` CUDA-Graph Optimizations):**
   - Ported the adversarially audited `T=3` memory and serving optimizations from `mlx-stq-trainer`:
     * **Detached Chunked-Head + Pre-Backward Reference Eviction (`15%–25%` peak VRAM reduction at `T=3`):** `chunked_seq_nll_and_topk_pt` + `detached_dual_margin_head_grad_pt` (`[:-1]`/`[1:]` shift, sequence-mean Dual Progressive Margin hinges, `int32 -> int64` gather cast, `1e-7` tail-KL clamp, per-chunk detached leaf `h_chunk` inside `model.no_sync()`, `empty_cache()` before trunk backward) + CoT-elided `d=1` margin guard in `train_loop.py` & `train_flash_loop.py`.
     * **Full Decode CUDA Graphs (`mode=0` + `FULL_DECODE_ONLY`, `10×–34×` faster than `--enforce-eager` with `<8s` startup):** Eliminated CUDA `.item()` stream-capture hazards in `loop_guards._boundary_mask_from_offsets`, added calibrated FP8 KV-scale propagation (`propagate_loop_pass_kv_scales`) across `loop_pass_layers` in `load_weights`, and configured `compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}` across eval, RLVR, and trace distillation.
     * **Hardware Unified Memory (`cudaMallocManaged`) Paging:** Cold expert blocks among the `256` frozen MoE experts page cleanly via `MLX-CUDA` Unified Memory (or `CUDAPluggableAllocator` `cudaMemAdviseSetReadMostly` in PyTorch) when long `8k–24k` `T=3` steps spike scratch HBM.
6. **[tests/test_qwen4_35b_loop.py](../tests/test_qwen4_35b_loop.py):**
   - Verifies `40L` `qwen4_moe` config defaults, zero-init `T=3` & `d=1` identity, `HCPreFolded*` `data_ptr()` invariance, detached chunked-head Dual Progressive Margin + `int32` top-k KL gradient parity (`atol < 1e-5`), FP8 KV-scale propagation, and MLX-vs-PyTorch `< 1e-5` numerical parity.

---

## 3. Macro-Block Loop Topology for `Qwen4-35B-A3B` (`40` Layers)

`Qwen4-35B-A3B` consists of `10` hybrid `4`-layer macro-blocks (`3× GatedDeltaNet + 1× QSA`), with widened `4`-stream Hyper-Connection state `[B, S, 8192]` (`4 × 2048`):

| Stage | Physical Layers | Macro-Blocks | Execution | Trainable Modules (`~58M` params total) |
| :--- | :--- | :---: | :---: | :--- |
| **Prelude** | `L0 .. L11` (`12L`) | `3` (`PLE` @ `L1`) | `1×` (Frozen) | None (`20.5 GB` FP8 PLE runs once; unloads after anchor cache) |
| **Pass-0 Core** | `L12 .. L27` (`16L`) | `4` | `1×` (Frozen) | None (produces clean `s_0` reference manifold) |
| **Extra Core (`p=1..T-1`)** | `L12 .. L27` (`16L`) | `4` | `(T-1)×` | `HCWorkspaceEntry` (`r=128`, `delta_rms_match`), `16× HCCrossPassMixer` (`r=128`), Pass-Conditioned LoRA (`r=16`) on GDN/QSA, `shared_expert`, & `256`-expert router `mlp.gate` (`256` experts stay 100% frozen) |
| **Coda** | `L28 .. L39` (`12L`) | `3` | `1×` | LoRA (`r=16`) on `L28 .. L35` (`8L`); **`L36 .. L39` (`4L`) frozen** for `Qwen4MoeMTP` head alignment |

* **Effective Depth:** `40L` (`Stock` / `d=1`) $\rightarrow$ **`56L` (`T=2`)** $\rightarrow$ **`72L` (`T=3`)**, with per-pass isolated `QSACache`, `QSAIndexer` sparse cache, and `GatedDeltaNet` recurrent state in `vLLM`.

---

## 4. Why We Generate Our Own On-Policy Traces (Stage 1)

Training `LoopedQwen4Moe` on off-policy traces from `Qwen3.8-27B` or `DeepSeek-R1` creates two failure modes:
1. **256-Expert Router Shift:** Off-policy phrasing routes Pass-0 (`s_0`) and Pass-1/2 (`s_1, s_2`) to different expert subsets, forcing LoRAs to spend capacity translating style instead of refining latent state (`d=1 == Loop` collapse).
2. **`<think>` Length-Cap Truncations:** Verbose external traces teach deeper passes to ramble past `28k` tokens.

Using [distill_qwen4_35b_traces.py](../scripts/distill_qwen4_35b_traces.py) on **`Qwen/Qwen4-35B-A3B-FP8`** solves both:
- **Pre-Flight Zero-Contamination Audit:** Every prompt is checked via `verify_zero_contamination.py` (`8`-grams, normalized SHA-256, `HumanEval+` signatures, and agentic tool schemas) against all `648` eval items (`7` suites) + all `175` `LiveCodeBench v6` problems before generation (`0.00%` overlap).
- **Multi-Domain Execution Verification (`~9,000` Prompts $\rightarrow$ `~8,700` Verified Traces):**
  - `3,600` Competitive Coding (`KodCode` / `LeetCode` / `MBPP` unit & stdio tests)
  - `2,000` Multi-File Bugfix (`python -I` regression suites)
  - `2,000` Olympiad Math (exact `\boxed{...}` integer verification)
  - `1,400` Independent Multi-Currency Treasury & Workflow Tool-Calling (JSON schema + ledger conservation simulator)
- **Shortest-Verified Best-of-`K` (`k=3` `<think>`, `k=2` Direct on `35%`):** Retains only `finish_reason == "stop"` trajectories that pass verification, selecting the **shortest verified `<think>` trace** per prompt so `T=2` and `T=3` internalize concise reasoning.

---

## 5. Training, RLVR, MTP, & Mandatory `d=1` Evaluation Pipeline

### Stage 2: Boundary-12 Anchor Pre-Cache + Two-Phase `v4.1` Open-Channel SFT
1. **Boundary-12 Anchor Pre-Cache (`~15 min`):** Run frozen `L0..11` (including `PLE` @ `L1`) once over the `~8,700` verified traces + `1,500` retention sequences, cache compressed `[S, 8192]` BF16 anchors to NVMe, and unload `L0..11 + PLE` (`saves ~32 GB` VRAM).
2. **Phase A — Frozen-LoRA Gate Opening (`150` steps, `--freeze-lora-steps 150`, `--delta-rms-match`, `--gate-lr 3e-4`):**
   - Keeps all Core & Coda LoRAs at exact zero (`lora_b = 0`) while training `HCWorkspaceEntry` and `16 × HCCrossPassMixer`.
   - **Exit Gate:** Held-out NLL must drop `>= 8%` below `Stock T=1` with `0` active LoRAs and `mean |tanh(g_state)| >= 0.08`.
3. **Phase B — Progressive Open-Channel Joint SFT (`900` steps, `grad_accum=8`, `seq_len=4096`):**
   - Enables `--lam-margin 0.30` (`--state-margin 0.03` vs `d=1`), `--lam-prog 0.35` (`--prog-margin 0.012` enforcing $L_{T=3} \le L_{T=2} - 0.012$), `--elide-think-prob 0.35` (`20%` `<think>` clause elision on `T >= 3`), and **`--lam-stop 0.0`** (no `<think>` length-floor penalty).
   - **Exit Gate:** Strict held-out ordering `NLL(T=3) < NLL(T=2) < NLL(d=1) < NLL(Stock)`.
4. **Matched `d=1` Standalone LoRA Control (`500` steps, `--train-control-t1`):** Trains an identical-rank single-pass `40L` LoRA adapter on the exact same dataset for fair apples-to-apples comparison.

### Stage 3: Multi-Domain Depth-Contrastive RLVR (`160` Steps) + `Qwen4MoeMTP` Calibration (`100` Steps)
1. **Depth-Contrastive GSPO (`160` steps):** Roll out `T=3`, `T=2`, and `d=1` on `280` unseen verifiable prompts across all `4` domains; assign `+0.55` contrastive advantage when `T=3` solves tasks `d=1` fails (or solves with `>= 15%` fewer `<think>` tokens).
2. **`Qwen4MoeMTP` Calibration (`100` steps, `--mtp-lora-rank 16`, `pos_offset=1`):** Aligns the built-in 4-stream QSA MTP drafter to the `T=3` Coda hidden manifold (`L36..39` frozen), targeting `>= 78%` draft acceptance (`~1.65–1.90×` speculative decode speedup, more than offsetting the `T=3` compute overhead!).

### Stage 4: Mandatory 5-Arm Paired `vLLM` Benchmark (`648` Items, `7` Suites)
Every candidate release must pass all `5` arms on `HumanEval+`, `HumanEvalFix`, `LiveCodeBench v6`, `AIME 2024`, `AIME 2025`, `BFCL v3`, and `Agentic State Planner`:
1. `stock_t1`: Unmodified `Qwen/Qwen4-35B-A3B-FP8` (`40L`)
2. `matched_d1_lora`: Standalone `d=1` LoRA trained at `T=1` (`40L`)
3. **`v41_d1_lora` (`VLLM_LOOPED_CONTROL_T1=1`):** Exact looped `v4.1` checkpoint evaluated single-pass (`40L`, `HCWorkspaceEntry` + `HCCrossPassMixer` bypassed) — **directly tests that loop gains are not disguised LoRA gains**
4. `v41_t2_cd020`: `LoopedQwen4Moe` @ `T=2` (`56L`) + `LoopCD` (`omega=0.20`)
5. `v41_t3_cd015`: `LoopedQwen4Moe` @ `T=3` (`72L`) + `LoopCD` (`omega=0.15`) + calibrated `Qwen4MoeMTP`

---

## 6. Instance Selection, Wall-Clock ETA, & Dollar Cost Estimate (With New Optimizations)

With **`FULL_DECODE_ONLY` CUDA Graphs (`mode=0`)** (`2.3×–3.2×` faster `vLLM` decode on `3.8B`-active MoE), **FP8 QSA indexer KV cache**, **streaming `FP8 -> 4-bit` MLX trunk + SSD-mmapped N-gram sidecar (`~20.5 GB` GPU footprint)**, and **pre-backward `d=1` / `T-1` reference eviction**, the entire pipeline runs on a **single `80 GB / 94 GB H100` (`minMemoryInGb=96`, `$2.39–$3.19/hr`)**:

| Pipeline Stage | Instance | Peak GPU VRAM | Est. Wall Time | Est. Cost (`$2.49–$3.19/hr`) |
| :--- | :--- | :---: | :---: | :---: |
| **Stage 0:** Env + `vllm/vllm-openai:qwen4` Gate + Zero-Contamination Audit | `1× H100 80/94GB` | `< 4 GB` | `0.15 hr` | **`$0.45`** |
| **Stage 1:** On-Policy `vLLM` Trace Distillation (`~4,600` prompts $\times$ `k=3` @ `FULL_DECODE_ONLY` + verifiers) | `1× H100 80/94GB` | `~66 GB` | `1.0 – 1.4 hrs` | **`$2.70 – $4.20`** |
| **Stage 2:** Streaming `FP8 -> 4-bit MLX` + `150`-Step Phase-A + `750`-Step Phase-B Open-Channel SFT + Joint `Qwen4MoeMTP` | `1× H100 80/94GB` | `~44 GB` | `2.2 – 2.8 hrs` | **`$6.00 – $8.80`** |
| **Stage 3:** `150`-Step Multi-Domain Progressive Contrastive GSPO RLVR (`FULL_DECODE_ONLY` rollouts + MLX update) | `1× H100 80/94GB` | `~64 GB` | `1.1 – 1.5 hrs` | **`$3.00 – $4.50`** |
| **Stage 4:** Paired 4-Arm `vLLM` Eval (`Stock`, `v4.1 @ d=1`, `T=2+CD`, `T=3+CD` across `7` suites + `LCBv6 all33`, `32k` cap) | `1× H100 80/94GB` | `~68 GB` | `0.8 – 1.2 hrs` | **`$2.20 – $3.60`** |
| **Total (Single Clean End-to-End Run via `scripts/runpod_qwen4_35b_smart.py`)** | **`1× H100 80/94GB`** | **`<= 68 GB`** | **`5.2 – 7.0 hrs`** | **`$14.35 – $21.55`** |
| **Recommended R&D Budget (with 1 Tuning/Ablation Buffer)** | **`1× H100 80/94GB`** | **`<= 68 GB`** | **`~8 – 10 hrs`** | **`$22.00 – $30.00`** |

> **Optional Zero-Cloud-SFT Alternative:** Because [qwen4_exp_mlx.py](../qwen4_exp_mlx.py) mmap-streams `ngram-table.safetensors` directly from SSD, `4`-bit MLX Stage 2 SFT can also run locally on a `96–128 GB` Apple Silicon Mac (`~38 GB` unified memory peak), reducing cloud spend to **`~$17–$25` total** (Stage 1 `vLLM` trace distillation + Stage 3 RLVR + Stage 4 `vLLM` evaluation on H100).

---

## 7. Unified Cross-Model Benchmark Matrix (`DeepSeek-V4.1` vs `Qwen3.8-27B` vs `Qwen4-35B-A3B`)

To compare recurrent-depth scaling cleanly across **Looped DeepSeek-V4.1-Flash (`552B` / `32B` active)**, **Looped Qwen3.8-27B (`27B` dense)**, and **Looped Qwen4-35B-A3B (`35B` / `3.8B` active)**, [vllm_eval_v4_six_arm.py](../scripts/vllm_eval_v4_six_arm.py) (`--include-dsv41-all33`) now aligns both repositories' evaluation suites and `LiveCodeBench v6` subset IDs:

| Benchmark / Subset | Items | Mode & Protocol | Looped DeepSeek-V4.1 (`R5-A@300`) | Looped Qwen3.8-27B (`v3.1` / `v4.1`) | Looped Qwen4-35B-A3B (`v4.1` Plan) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`LCBv6 all33`** *(union of `smoke4` + `lcb20` + `R13`)* | `33` | `high`, `temp=0.0`, `32k` cap | Stock FP `75.8%` (`25/33`) $\rightarrow$ `T=2` **`84.8%` (`28/33`)**; `1.75-bpw` `57.6%` $\rightarrow$ **`75.8%`** | `24/33` in `livecodebench_v6` + full `33/33` via `--include-dsv41-all33` | Full `33/33` via `--include-dsv41-all33` |
| **`LCBv6 lcb_v6_20`** *(`8` Med + `12` Hard)* | `20` | `high`/`xhigh` thinking | Stock FP `75.0%` (`15/20`) $\rightarrow$ `T=2` **`80.0%` (`16/20`)** | **100% (`20/20`) already inside `livecodebench_v6`** (auto-sliced in `summary.json`) | Auto-sliced from `livecodebench_v6` & `lcb_dsv41_all33` |
| **`LCBv6 R13` Hard** + **`smoke4`** | `13` / `4` | `high` thinking, `32k` cap | `R13`: Stock FP `61.5%` (`8/13`) $\rightarrow$ `T=2` **`84.6%` (`11/13`)**; `smoke4`: **`4/4` (`100%`)** | `8/13` in `livecodebench_v6`; full `13/13` + `4/4` via `--include-dsv41-all33` | Full `13/13` + `4/4` via `--include-dsv41-all33` |
| **`LiveCodeBench v6` Stratified-60** | `60` | `xhigh` thinking, `28k` cap | `bench/lcb_v6_60.txt` (exact same `60` IDs) | Primary competitive-coding suite (`60/60`) | Primary competitive-coding suite (`60/60`) |
| **`HumanEval+` (Direct) & `HumanEvalFix` (Think)** | `164` + `164` | Direct (`temp=0`) & Bugfix (`think`) | `HumanEval+` (`164`) + `MBPP+` (`200`) in `code514` NLL (`T=2` `-10–13%` over `d=1`) | Generative EvalPlus + `HumanEvalFix` across all arms | Generative EvalPlus + `HumanEvalFix` across all arms |
| **`AIME 2024` & `AIME 2025`** | `30` + `30` | `xhigh` thinking, `\boxed{}` | Not yet run generatively (`GSM8K-direct` `300` + `MMLU-redux` `300` teacher-forced) | Generative `30 + 30` across all arms | Generative `30 + 30` across all arms |
| **Tool-Calling & Stateful Agentic** | `120` + `80` | `BFCL v3` AST + Multi-step Simulator | Held-out DSML `nll_mask` (`100` trajectories) + external `55×2` live agent eval | Generative `BFCL v3` (`120`) + `Agentic State Planner` (`80`) | Generative `BFCL v3` (`120`) + `Agentic State Planner` (`80`) |
| **Mandatory `d=1` Gate-Ablation Control** | All suites | Same LoRA, `1` pass, entry gates bypassed | `loop@1` / `loopanc` (`DSV41_LOOP_CONTROL_T1=1` / `DSV41_LOOP_ANCHOR_ONLY=1`) | `v41_d1_lora` (`VLLM_LOOPED_CONTROL_T1=1`) + `eval_state_gain_suite` | `v41_d1_lora` (`VLLM_LOOPED_CONTROL_T1=1`) + `eval_state_gain_suite` |

