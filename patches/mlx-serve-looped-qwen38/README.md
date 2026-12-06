# `mlx-serve` Port for Looped Qwen3.8-27B v2 (`LoopedQwen38`)

Native Zig/Metal runtime integration of `LoopedQwen38` v2 (`gated_workspace`, `WorkspaceEntry`, `CrossPassMixer`, pass-gated BF16 LoRA, and per-pass hybrid KV + GatedDeltaNet cache slotting) inside `mlx-serve`'s `qwen3_5` plugin.

## Architecture

- **Config (`src/plugins/qwen3_5/config.zig` + `src/sdk/config/model.zig`):**
  - Parses an optional `"looped_qwen"` object from `config.json` (overridable at launch via `--config-overrides '{"looped_qwen":{"num_passes":T}}'` without duplicating packs):
    ```json
    "looped_qwen": {
      "core_start": 24,
      "core_end": 40,
      "num_passes": 2,
      "lora_alpha": 32.0,
      "coda_lora_layers": 12,
      "mtp_pre_norm": true
    }
    ```
  - Expands logical cache slots to `core_start + T * (core_end - core_start) + (num_hidden_layers - core_end)` (`64` for `T=1`, `80` for `T=2`, `96` for `T=3`, `112` for `T=4`). Because `core_start` (24) and `core_len` (16) are multiples of `full_attention_interval` (4), `mlx-serve`'s hybrid KV + GatedDeltaNet cache layout, continuous batching, and prefix cache work unmodified.
- **LoRA Projection Hook (`src/sdk/bases/blocks/linear.zig`, `row_exact.zig`):**
  - Adds an optional pre-transposed BF16 `Lora { a_t, b_t }` to `Linear` (zero overhead when `null`).
  - Pass-specific `(pass_idx, rem_idx)` rank gates `1 + pass_delta[p_idx] + rem_delta[rem_idx]` and `lora_alpha / rank` are folded into `b_t` once at load time.
- **Looped Forward (`src/plugins/qwen3_5/looped.zig`):**
  - `prelude` (`0..23`) and `core` pass `0` (`24..39`) share the frozen 8-bit base weights with LoRA off and full projection joins active.
  - Extra core passes `p = 1..T-1` reuse the exact same frozen 8-bit base weights (zero weight duplication) with `WorkspaceEntry` (FP32 RMS-matched anchor interpolation + low-rank entry gate), per-layer `CrossPassMixer`, and pass-gated BF16 LoRA.
  - `coda` (`40..63`) activates rank-16 BF16 LoRA on layers `0..11` when `T > 1`, and returns the pre-norm hidden state when `mtp_pre_norm = true` so our calibrated BF16 `model-mtp.safetensors` drafter runs natively through `qwen3_5/mtp.zig`.

## Build, Export, Verify, and Serve

```bash
# 1. Apply patch to an mlx-serve checkout (upstream 2e829173+, Zig 0.17.1)
cp patches/mlx-serve-looped-qwen38/looped.zig <mlx-serve>/src/plugins/qwen3_5/looped.zig
python patches/mlx-serve-looped-qwen38/apply_patch.py <mlx-serve>
(cd <mlx-serve> && zig build check && zig build -Doptimize=ReleaseFast)

# 2. Export a zero-copy symlinked pack (base 8-bit model + ckpt_600 + calibrated BF16 MTP)
python scripts/export_mlx_serve_pack.py \
  --base-model models/Qwen3.8-27B-8bit \
  --checkpoint runs/v2_coder/ckpt_600.safetensors \
  --mtp runs/v2_coder/model-mtp.safetensors \
  --out runs/v2_coder/mlx_serve_pack

# 3. Serve at any loop depth T ∈ {1, 2, 3, 4} (use an absolute path for --model)
<mlx-serve>/zig-out/bin/mlx-serve \
  --model "$PWD/runs/v2_coder/mlx_serve_pack" \
  --host 127.0.0.1 --port 11234 --max-concurrent 24 --timeout 1800 \
  --config-overrides '{"looped_qwen":{"num_passes":2}}'

# 4. Verify greedy parity & throughput vs Python LoopedQwen38
python scripts/verify_mlx_serve_parity.py --dump-ref --passes 1,2,3 --max-tokens 64
python scripts/verify_mlx_serve_parity.py --check-server --server http://127.0.0.1:11234 --T 2 --bench-conc 16
```

## Verified Parity & Throughput (Apple M5 Max 128 GB, MLX 0.32.5, NAX on)

| Depth | Python `B=1` | `mlx-serve` `B=1` + MTP | `mlx-serve` `conc=16` | Python `BatchGenerator B=8` | MTP Acceptance (`avg/round`) | Greedy Parity vs Python |
|---|---:|---:|---:|---:|---:|---|
| **`T=1`** | `16.8 tok/s` | **`37.1 tok/s`** (`2.2×`) | **`109.7 tok/s`** *(HE+)* | `46–56 tok/s` | `3.0–3.5` tok/round | **3/3 (100% bit-exact)** |
| **`T=2`** | `11.0 tok/s` | **`36.7 tok/s`** (`3.3×`) | **`90.3 tok/s`** | `32.3 tok/s` | **`3.57` tok/round** (`4.57` tok/step) | **3/3 (100% bit-exact)** |
| **`T=3`** | `9.2 tok/s` | **`29.6 tok/s`** (`3.2×`) | **`68.7 tok/s`** | `23–31 tok/s` | **`3.00` tok/round** (`4.00` tok/step) | **2/3 bit-exact** *(1 near-tie on 6-row verify)* |
