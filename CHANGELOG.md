# Changelog

## `v3.2.0` — `v4` / `v4.1` Open-Channel Recurrence, Progressive `T=3 < T=2 < d=1` Training, Zero-Contamination Gate, & `vLLM` AOT Cache Isolation (2026-12-03)

### Highlights
1. **`v4` Wide-Open-Channel Recurrence (`looped_qwen38.py`, `train_loop.py`, `vllm_looped_qwen38`):**
   - Added opt-in per-token residual RMS matching (`--delta-rms-match` / `delta_rms_match: true`) in `WorkspaceEntry` + `CrossPassMixer` (MLX) and `PreFoldedWorkspaceEntry` + `PreFoldedCrossPassMixer` (`vLLM`, `< 3e-5` FP32 parity), resolving the `~55×` pre-norm residual stream scale mismatch that kept `v3.1` `|tanh(g_state)|` at `1.54%`.
   - Added Two-Phase Open-Channel SFT controls (`--freeze-lora-steps`, `--anchor-dropout`, `--lam-margin`, `--state-margin`, `--train-control-t1`), physically decoupled gate optimizer groups + per-group gradient norm clipping (`g_state_base` vs. `g_mix_base` vs. `mixer.gamma` vs. `delta_kappa*`), and channel-contrastive GSPO RLVR (`--contrast-control-t1` in `scripts/train_v3_rlvr.py`).
   - Published opt-in `v4` checkpoints (`VLLM_LOOPED_CKPT=v4` / `--variant v4`, `mean |tanh(g_state)| = 9.45%`, `max = 38.45%`) alongside full 8-arm `vLLM 0.34.0` benchmarks in [`docs/V4_OPEN_CHANNEL_SCORECARD.md`](docs/V4_OPEN_CHANNEL_SCORECARD.md), while keeping `v3.1` as default pending final `v4.1` evaluation.
2. **`v4.1` Progressive `T=3 < T=2 < d=1` Margin, CoT Elision, Multi-Domain RLVR, & Truncation Fix (`train_loop.py`, `scripts/train_v3_rlvr.py`, `scripts/runpod_v41_smart.py`):**
   - Added progressive pass-improvement hinge loss (`--lam-prog`, `--prog-margin`, enforcing $L_T \le L_{T-1} - m_{\text{prog}}$ alongside $L_T \le L_{d=1} - m_{\text{state}}$), `T >= 3` CoT-clause elision (`--elide-think-prob`, `--elide-think-frac`), and dual `state_gain_t2` + `prog_gain_t3` checkpoint selection guards.
   - Removed the `--lam-stop` `</think>` penalty in `v4.1` after item-level `eval_6arm` forensics showed `v4` solved `95.2%–100.0%` of finished `<think>` traces (`39/40` on `LiveCodeBench v6`, `26/26` on `AIME 2024`, `23/24` on `AIME 2025`) while `--lam-stop 0.50` caused `20–33%` `28k`-cap truncations.
   - Upgraded `scripts/train_v3_rlvr.py` with `--multi-domain` (`KodCode/LeetCode/MBPP` + multi-file bugfix + exact Olympiad math + independent treasury batch-settlement tools), `--contrast-t2` (`T=3 > T=2 > d=1` bonus), verified token-compression rewards vs. `d=1`, and per-group gradient clipping.
   - Added right-sized `80–94 GB` Hopper pipeline runner `scripts/runpod_v41_smart.py` with VRAM-adaptive `max_num_seqs` & `seq_len`, `>= 80 MB/s` `/workspace` `fsync` preflight, `EXITED` preemption handling, and per-suite HF sync.
3. **Strict Un-Subsampled Zero-Contamination Auditor (`scripts/verify_zero_contamination.py`):**
   - Audits and scrubs (`--scrub-in-place --strict`) all SFT JSONLs, `rlvr_pool.jsonl`, `gsm8k_train.parquet`, and programmatic/RLVR task builders against `100%` of all `648` evaluation prompts across all 7 suites + full `LiveCodeBench v6` (`67,225` 8-grams, `762` exact hashes, `105` `HumanEval`/`HumanEvalFix` signatures).
4. **`vLLM 0.34.0` Compile-Cache Isolation & Multi-Arm Hot-Swap Harness (`vllm_looped_qwen38`, `scripts/vllm_eval_v4_six_arm.py`):**
   - Isolated `VLLM_CACHE_ROOT` per `(num_passes, control_t1)` topology in `vllm_looped_qwen38/__init__.py` to prevent `torch_aot_compile` graph hash collisions when switching between `control_t1` (`64L`) and looped (`80L`/`96L`) runs.
   - Added `control_t1` (`VLLM_LOOPED_CONTROL_T1=1`) single-pass same-LoRA ablation mode, `LoopedAdapterHotSwapExtension` alias in `worker_ext.py`, non-confounded zero-restart multi-arm evaluator `scripts/vllm_eval_v4_six_arm.py` (`--v41-ckpt`, `--only-arms`, `--worker-order`, `enable_prefix_caching=False`), and `tests/test_v4_open_channel_parity.py`.

---

## `v3.1.2` — Plugin `0.3.5` (Bonsai MTP Fix `0% → 78%`), Safe Pack Exporter, & `vLLM`/MLX Guards (2026-11-28)

### Key Improvements & Bug Fixes (`liblooped_qwen38` `v0.3.5`, PRs #1–#3)
1. **Synced `liblooped_qwen38.dylib` to `v0.3.5` with `CommunityServe/plugins` catalog (PR #3):**
   - Replaced custom unrotated Bonsai MTP head construction with host-rotated `Weight.side/.block`, saving ~`1.3 GB` RAM and fixing **Ternary Bonsai 2.5 27B (`1.76-bit`) MTP draft acceptance from `0.0%` → `71.8%–79.3%`** (`+41%` faster `<think>` decode on a `24 GB` M4 Pro Mac mini at `12.5 GB` peak Unified Memory with `32k` context).
   - Generalized `LoopCD` `ref_pass` (`1..T-1`), added per-model `loopcd` settings parsing, added LoopCD parameters to `CacheFacts.layout_namespace`, added `resident_bytes` adapter billing, hardened config validation, and fixed double-free error paths in `mtp.zig` and `plugin.zig` while keeping `thinking_default = .on` and `effort_vocab = .qwen38`.
   - Built against `mlx-serve-plugin-kit-26.11.4` (`Zig 0.17.0`), passed Zig unit tests + `mlx-serve plugin check` (`26.11.4`).
2. **Exporter symlink protection & regression tests (PR #2):**
   - `scripts/export_mlx_serve_pack.py` now routes all pack-owned JSON writes through `write_pack_file()` (never modifying base model files through stale symlinks), refuses `--out` dirs overlapping the base model (`check_out_dir()`), and drops stale base links (`remove_base_links()`), verified by 8 stdlib regression tests in `tests/test_export_mlx_serve_pack.py`.
3. **Checkpoint compatibility, `TP=1` enforcement, atomic hot-swap, & opt-in loop guards (PR #1):**
   - Added `LoopConfig.from_metadata` / `FlashLoopConfig.from_metadata` in `scripts/run_mlx.py`, strict `TP=1` checks in `install_cuda.sh`, CUDA-Graph-safe `cd_thinking_buf` + 1D packed batch isolation for `LoopCD-Hidden`, two-phase atomic `reload_loop_adapters()`, `T_max` pass-slot clamping, and opt-in `loop_guards.py` / `form_a_u1_quant.py` modules.
4. **Added MIT `LICENSE`**.

---

## `v3.1.1` — `mlx-serve` Reasoning/Sampler Defaults, `24 GB` Mac `16k` Context, `2.6×` MTP Fix, & Bonsai Hadamard Support (2026-11-28)

### Key Improvements & Bug Fixes (`liblooped_qwen38` `v0.3.4`)
1. **Enabled `<think>` reasoning & `temp = 0.6` by default in `mlx-serve` (`config.zig`, `export_mlx_serve_pack.py`):**
   - Fixed `p.chat.thinking_default` from `.off` → **`.on`**, set `p.chat.effort_vocab = .qwen38`, and updated exported `generation_config.json` from `"temperature": 1.0` → **`0.6`**. Previously, default chat requests ran with `thinking=false` and `temp=1.0` unless manually overridden.
2. **Restored full `16,384`-token context window & prefix cache on `24 GB` Macs (`install_mac.sh`, `export_mlx_serve_pack.py`):**
   - Stripped un-loaded `vision_tower.*` keys and `vision_config` from exported text packs (~`850 MB` of phantom weight billing saved on `mxfp4` / multimodal base packs).
   - On `< 32 GB` Macs (`24 GB`), `install_mac.sh` now defaults to `--no-mtp` (`--mtp` to force) + `--ctx-size 16384 --kv-quant 8`, freeing `~2.1 GB` so `mlx-serve` no longer clamps context to `890` tokens or `0 MB` hot-cache.
3. **Fixed `[Load::eval_gpu]` bug that disabled BF16 MTP speculative decoding (`mtp.zig`, `plugin.zig`):**
   - `mlx_load_safetensors` now loads `model-mtp.safetensors` and `loop_adapter.safetensors` on a CPU stream (`mlx_default_cpu_stream_new()`), restoring **`2.2×–2.6×` faster single-stream decode** on `32 GB+` Macs.
4. **Fixed `install_mac.sh` Homebrew `mlx-serve` detection & `plugin check` path:**
   - Fixed `find_compatible_mlx_serve` when `mlx-serve plugin --help` exits with code `1` (preventing duplicate standalone downloads when Homebrew `mlx-serve 26.11.4` is already installed) and fixed `plugin check` after `plugin install` strips the `lib` prefix.
5. **Added native Prism Bonsai 2.5 27B (`prism_hadamard_qwen35`) & Loop-Aware Mixed `4/6/8-bit` + `G1/G2` Gauge support:**
   - `liblooped_qwen38.dylib` (`v0.3.4`) now natively executes `block=1024` signed Walsh-Hadamard rotations (`mlx_hadamard_transform`) on `2-bit` ternary Bonsai packs (including chunked unrotated `8-bit` MTP head construction), fixed `6-bit` `_linear_dims` in `looped_qwen38.py`, and added `scripts/build_loop_mixed_pack.py`.

---

## `v3.1.0` — Turnkey Mac & CUDA Installers, Everyday User Guide, `LoopCD-Hidden`, & `Qwen3.8-Flash-Next` (2026-11-28)

### Highlights for AI Users
- **One-Command Mac Installer (`install_mac.sh`) & `.dmg` Disk Image (`Looped-Qwen3.8-Mac-Installer.dmg`):** Sets up `Looped-Qwen3.8-27B` end-to-end on Apple Silicon and automatically opens the built-in browser chat console (`http://127.0.0.1:11234`) when ready.
- **Zero Re-Download for Existing `mlx-serve` & Homebrew Users:** Automatically detects `/opt/homebrew/bin/mlx-serve` / `MLX-Serve.app` and reuses any `Qwen3.8-27B` pack already downloaded in `~/.mlx-serve/models/` or `~/.cache/huggingface/hub/` (`0 GB` base download, zero Python `pip` dependencies).
- **One-Command NVIDIA CUDA Installer (`install_cuda.sh`) & Zero-Config `vLLM` Plugin (`v0.3.1`):** Automatically selects `BF16` (`80 GB+` GPUs) vs. `FP8` (`48 GB` / `2×24 GB` GPUs with automatic `--tensor-parallel-size`) and auto-downloads the `240 MB` `v3.1` adapter from HuggingFace.
- **Plain-English Everyday AI User Guide (`docs/USER_GUIDE.md`):** Step-by-step instructions for Browser Chat, `MLX-Serve.app`, Claude Code, Cursor, Cline / Roo Code, Continue, OpenWebUI, and cloud GPUs.

### Model, Plugin, & Architecture Upgrades
- **`v3.1` Stop-Guard Adapter + `LoopCD-Hidden` (`arXiv:2610.02185`):** Native `LoopCD-Hidden` (`ω = 0.15` for `T >= 3`) is now built into **both** `liblooped_qwen38.dylib` (`v0.3.1` for `mlx-serve`) and `vllm_looped_qwen38` (`v0.3.1` for `vLLM`), lifting `v3.1` `+3.2 pp` across `314` thinking items (`0` extra FLOPs, `0` extra KV/SSM cache).
- **Looped `Qwen3.8-Flash-Next` (`qwen4_exp`) Support:** Added full MLX (`qwen4_exp_mlx.py`, `looped_qwen38_flash.py`, `scripts/train_flash_loop.py`) and zero-fork `vLLM` (`modeling_looped_qwen4_exp.py`) support for looping 4-stream Hyper-Connections + 512-expert MoE + QSA + PLE models with MTP and DFlash2 speculative decoding.

### Resolved Build & Setup Issues
1. **Fixed external Zig source builds (`plugins/looped_qwen38/build.zig.zon`):** Replaced a hardcoded local path with relative `mlx-serve-plugin-kit` and added `./plugins/looped_qwen38/build_from_source.sh` (which auto-downloads `mlx-serve-plugin-kit-26.11.4` and its pinned Zig `0.17.0` toolchain).
2. **Fixed `--adapter` CLI argument error in `scripts/export_mlx_serve_pack.py`:** Added `--adapter` as a first-class alias for `--checkpoint`, matching all README examples.
3. **Eliminated manual HuggingFace `<hash>` path hunting & `.json` sidecar crashes:** `export_mlx_serve_pack.py` now defaults to `--base-model auto` (scanning `~/.mlx-serve/models` and HuggingFace cache or resolving repo IDs directly), auto-downloads `v3.1/ckpt_200.safetensors` + `model-mtp.safetensors`, and falls back cleanly if a sibling `.json` metadata file is omitted.
4. **Fixed uncalibrated `drafter/` & stock `mtp.*` collisions on `mlx-serve` Qwen3.8 packs:** `export_mlx_serve_pack.py` now skips base `drafter/` directories and strips stock `mtp.*` shard index entries when attaching our Looped-calibrated `model-mtp.safetensors`.
5. **Fixed `mlx-serve` launch command mismatch:** Standardized `mlx-serve --model ...` / `mlx-serve run Looped-Qwen3.8-27B` across all docs and exported packs directly to `~/.mlx-serve/models/Looped-Qwen3.8-27B`.
6. **Fixed silent `T=1` zero-init fallback in `vllm_looped_qwen38`:** When `VLLM_LOOPED_CKPT` is unset, `vllm_looped_qwen38` now auto-downloads `v3.1/ckpt_200.safetensors` from `sliderforthewin/Looped-Qwen3.8-27B` instead of silently running zero-initialized adapters.
7. **Added pure-Python Mac runner without `mlx-serve`:** Added `install_mac.sh --python`, `scripts/run_mlx.py`, and root `requirements.txt` for users who want standalone Python `mlx-lm` execution.
