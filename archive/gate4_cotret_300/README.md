# Archive: Gate 4 CoT-Retention Winning Adapter (`gate4-cotret-300`)

This directory preserves everything required to restore, verify, serve, benchmark, or retrain the **v1 Gate 4 winning adapter** (`runs/gate4_cotret/ckpt_300.safetensors`) if you ever want to compare against or roll back from `v2_coder`.

---

## 1. Frozen Artifact Inventory & Provenance

| Component | Identifier / Location | Integrity / Pin |
|---|---|---|
| **Git tag (v1 code)** | [`gate4-cotret-300`](https://github.com/jasontitus/loopedqwen/releases/tag/gate4-cotret-300) | Commit `cb423aefbd3e77d1821e8fffad8a8f42629c799c` |
| **Adapter weights** | GitHub Release asset `ckpt_300.safetensors` (`86,198,052` bytes, 176 FP32 tensors, `21,544,960` params) | SHA-256: `f7d526a7866c49c729057514247589716122210e27fbe439e511cc16cb02d987` |
| **Adapter config** | `archive/gate4_cotret_300/ckpt_300.json` (copied to `runs/gate4_cotret/ckpt_300.json`) | SHA-256: `7cb20f94d0a530dd3711eeb0ae218244c4ee20aea71ff8d527bbf620b0bf0cf3` |
| **Stock BF16 source** | Hugging Face `Qwen/Qwen3.8-27B` | Revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| **Quantized MLX base** | `models/Qwen3.8-27B-8bit` (~29 GB local) | `mlx_lm.convert(..., quantize=True, q_bits=8, q_group_size=64, dtype="bfloat16")` |
| **Tested runtime** | Apple M1 Ultra (128 GB unified memory), Python `3.13` | `mlx==0.32.2`, `mlx-lm==0.31.3`, `pyarrow==26.0.1` |

### Validated Operating Point & Scores (`T=2`, native thinking `off`)
- **GSM8K 0-shot visible CoT (1,024-token cap, matched prompt):** **44/45** vs stock `xhigh` **41/45** (and **91.1%** vs stock thinking-off **80.0%**).
- **GSM8K direct answer (no scratchpad):** **59.0%** (`59/100`) vs stock **40.0%** (`+19.0 pp`).
- **MMLU-redux (228 items, 57 subjects):** **84.7%** (`193/228`) at `T=2` and **85.1%** (`194/228`) at `T=3` vs stock **82.0%** (`187/228`).
- **Identity control (`T=1`):** Reproduces stock `Qwen3.8-27B-8bit` item-for-item (`0.0` logit delta).

---

## 2. Base Model & Python Environment

If you already have `.mlx-venv` (or `env.sh`) and `models/Qwen3.8-27B-8bit` on your Mac, skip straight to **Section 3**. Otherwise, from the repo root:

```bash
python3.13 -m venv .mlx-venv
.mlx-venv/bin/python -m pip install 'mlx==0.32.2' 'mlx-lm==0.31.3' 'pyarrow==26.0.1' pytest
export LOOPQ_PY="$PWD/.mlx-venv/bin/python"

# Convert Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 to 8-bit group-64 MLX:
export HF_BF16="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
"$LOOPQ_PY" -c 'import sys; from mlx_lm.convert import convert; convert(sys.argv[1], sys.argv[2], quantize=True, q_bits=8, q_group_size=64, dtype="bfloat16")' \
  "$HF_BF16" models/Qwen3.8-27B-8bit
```

---

## 3. Restore & Verify the Adapter Weights (One Command)

Run the bundled restore script from the repository root:

```bash
./archive/gate4_cotret_300/restore_and_verify.sh
```

What this does:
1. Restores `runs/gate4_cotret/ckpt_300.json` from `archive/gate4_cotret_300/ckpt_300.json` if missing or altered.
2. Downloads `ckpt_300.safetensors` from the `gate4-cotret-300` GitHub Release if not already on disk.
3. Verifies SHA-256 checksums of both files (`SHA256SUMS`) and checks all 176 tensors (`21,544,960` parameters).

---

## 4. Two Ways to Run It

### Option A (Fastest): Run Directly on `main` — Bit-Exact Parity, Zero Branch Switching

`LoopConfig.from_metadata` and `LoopedQwen38.load_adapters` on `main` detect v1 checkpoints (`mode="anchor_reset"`, `lora_targets="out_only"`, `per_pass_conditioning=False`, `lora_alpha=0.0`, `fp32_lora_eval=True`, `kappa -> delta_kappa`) and execute **IEEE-754 bit-identically** (`0.0` max logit diff across `T=1..4`) to commit `a665485`:

```bash
# Serve qwen38-t2-off on port 9128 (default_id automatically selects qwen38-t2-off for v1):
MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" scripts/serve_loop.py \
  --depth 2 --checkpoint runs/gate4_cotret/ckpt_300.safetensors --port 9128

# Optional bonus on main: accelerate the v1 adapter losslessly with Qwen3.8's BF16 MTP head!
MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" scripts/serve_loop.py \
  --depth 2 --checkpoint runs/gate4_cotret/ckpt_300.safetensors \
  --enable-mtp --port 9128
```

Verify the server and run a test completion:

```bash
curl -fsS http://127.0.0.1:9128/v1/models
curl -fsS http://127.0.0.1:9128/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen38-t2-off",
    "messages": [{"role": "user", "content": "Solve step by step, ending with #### <number>: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"}],
    "max_tokens": 512
  }'
```

Run the original GSM8K / MMLU benchmarks against `ckpt_300.safetensors`:

```bash
"$LOOPQ_PY" scripts/eval_gsm8k.py --passes 1,2 --n 45 --cot \
  --checkpoint runs/gate4_cotret/ckpt_300.safetensors --out runs/verify_gate4_cot

"$LOOPQ_PY" scripts/eval_mmlu.py --passes 1,2,3 \
  --checkpoint runs/gate4_cotret/ckpt_300.safetensors --out runs/verify_gate4_mmlu
```

---

### Option B (Full Code Rollback): Side-by-Side Worktree at Tag `gate4-cotret-300` (`a665485`)

If you want the exact untouched pre-v2 source files without disturbing your active `main` checkout or any running v2 training job, create a separate `git worktree`:

```bash
# Create an isolated checkout of tag gate4-cotret-300 (commit a665485):
git worktree add ../loopedqwen-gate4 gate4-cotret-300
cd ../loopedqwen-gate4

# Symlink your existing local quantized model and venv so nothing is duplicated:
mkdir -p models runs/gate4_cotret
ln -s "$OLDPWD/models/Qwen3.8-27B-8bit" models/Qwen3.8-27B-8bit
cp "$OLDPWD/runs/gate4_cotret/ckpt_300.safetensors" runs/gate4_cotret/ckpt_300.safetensors
shasum -a 256 -c "$OLDPWD/archive/gate4_cotret_300/SHA256SUMS"

# Serve with the original v1 scripts/serve_loop.py:
MLX_MPI_LIBNAME=/nonexistent "$OLDPWD/.mlx-venv/bin/python" scripts/serve_loop.py \
  --depth 2 --port 9128
```

---

## 5. Original Gate 4 Training Recipe (For Full Reproducibility)

At tag `gate4-cotret-300` (`a665485`), `runs/gate4_cotret/ckpt_300.safetensors` was produced by running:

```bash
"$LOOPQ_PY" train_loop.py \
  --model models/Qwen3.8-27B-8bit \
  --steps 300 --seq-len 320 \
  --lr 1e-4 --lora-lr 3e-5 --lam-kl 0.1 \
  --n-per-task 400 \
  --cot-ret data/gsm8k_train.parquet --cot-ret-n 200 \
  --seed 0 --ckpt-every 100 \
  --out runs/gate4_cotret
```
*(Architecture: `prelude 0..23`, `core 24..39`, `coda 40..63`, `mode="anchor_reset"`, `mixer_rank=64`, `lora_rank=16`, `coda_lora_rank=8`, `coda_lora_layers=8`, `T_max=4`, deep supervision `[0.35, 0.65]` at `T=3`, 20% retention steps mixing tool-framing + 200 disjoint GSM8K-train CoT traces with dense KL over the final 192 tokens against frozen `T=1`.)*
