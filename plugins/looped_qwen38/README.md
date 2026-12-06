# `looped_qwen38` — Zero-Fork `mlx-serve` Plugin for Looped Qwen3.8-27B (`v0.3.1`)

Standalone dynamic plugin (`liblooped_qwen38.dylib`) for [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) (`v26.11.4+`) implementing **Looped Qwen3.8-27B** (`v3` / `v3.1`) recurrent core execution (`T = 1 / 2 / 3 / 4`), **`LoopCD-Hidden`** contrastive latent extrapolation (`arXiv:2610.02185`), and native 1-layer BF16 Multi-Token Prediction (`MTP`) speculative decoding.

No fork or source build of `mlx-serve` is required. Standard un-looped `Qwen3.5` / `Qwen3.6` / `Qwen3.8` checkpoints continue to run on `mlx-serve`'s built-in `qwen3_5` plugin (`looped_qwen38` claims `.by_marker` only when `loop_adapter.safetensors` or `"looped_qwen"` is present).

## Fastest Setup (One Command — Works with Homebrew `mlx-serve` & Existing `Qwen3.8` Packs)

From anywhere on an Apple Silicon Mac:

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash
```

If you already installed `mlx-serve` via Homebrew (`brew install ddalcu/mlx-serve/mlx-serve`) or `MLX-Serve.app` and already pulled `Qwen3.8-27B`, `install_mac.sh` automatically reuses both with **0 GB base-model re-download**.

## Manual Step-by-Step Install

```bash
# 1. Install the prebuilt macOS arm64 plugin into ~/.mlx-serve/plugins/
mlx-serve plugin install liblooped_qwen38.dylib --yes

# 2. Ensure external plugins are enabled in ~/.mlx-serve/plugins.json
python3 -c 'import json, pathlib; p = pathlib.Path.home()/".mlx-serve/plugins.json"; p.parent.mkdir(parents=True, exist_ok=True); d = json.loads(p.read_text()) if p.is_file() else {}; d["enabled"] = True; p.write_text(json.dumps(d, indent=2)+"\n")'

# 3. Export a zero-copy symlinked pack (reuses ~/.mlx-serve/models or HF cache automatically,
#    and auto-downloads the 240 MB v3.1 adapter + 810 MB BF16 MTP sidecar from HuggingFace)
python3 scripts/export_mlx_serve_pack.py \
  --base-model auto \
  --out ~/.mlx-serve/models/Looped-Qwen3.8-27B

# 4. Chat or serve (defaults to T=3 + LoopCD-Hidden omega=0.15 + BF16 MTP)
mlx-serve run Looped-Qwen3.8-27B
# or start the HTTP server directly:
mlx-serve --model ~/.mlx-serve/models/Looped-Qwen3.8-27B --port 11234
```

### Runtime Environment Overrides

```bash
# Switch recurrent depth (T=1, 2, or 3) or LoopCD weight at launch without re-exporting:
LOOPED_QWEN38_NUM_PASSES=2 LOOPED_QWEN38_CD_OMEGA=0.0 \
  mlx-serve --model ~/.mlx-serve/models/Looped-Qwen3.8-27B --port 11234
```

## Build & Conformance Check from Source (Zero Local Setup Required)

`build_from_source.sh` automatically downloads `mlx-serve-plugin-kit-26.11.4` (including its pinned Zig `0.17.0` compiler in `.zig-toolchain/`), compiles `liblooped_qwen38.dylib` in `ReleaseFast`, runs unit tests, and executes `mlx-serve plugin check`:

```bash
./plugins/looped_qwen38/build_from_source.sh
```
