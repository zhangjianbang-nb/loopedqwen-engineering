#!/usr/bin/env bash
# Restore, verify, and sanity-check the archived v1 winning adapter (gate4-cotret-300).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

ARCHIVE_DIR="archive/gate4_cotret_300"
TARGET_DIR="runs/gate4_cotret"
WEIGHTS="$TARGET_DIR/ckpt_300.safetensors"
META="$TARGET_DIR/ckpt_300.json"
RELEASE_TAG="gate4-cotret-300"
REPO="jasontitus/loopedqwen"
RELEASE_URL="https://github.com/${REPO}/releases/download/${RELEASE_TAG}/ckpt_300.safetensors"

mkdir -p "$TARGET_DIR"

if [[ ! -f "$META" ]] || ! cmp -s "$ARCHIVE_DIR/ckpt_300.json" "$META"; then
  echo "[restore] Restoring $META from $ARCHIVE_DIR/ckpt_300.json"
  cp "$ARCHIVE_DIR/ckpt_300.json" "$META"
fi

if [[ ! -f "$WEIGHTS" ]]; then
  echo "[restore] $WEIGHTS not found locally; downloading from GitHub Release ${RELEASE_TAG}..."
  if command -v gh >/dev/null 2>&1; then
    gh release download "$RELEASE_TAG" --repo "$REPO" --pattern ckpt_300.safetensors --dir "$TARGET_DIR"
  else
    curl -fL "$RELEASE_URL" -o "$WEIGHTS"
  fi
fi

echo "[verify] Checking SHA-256 checksums against $ARCHIVE_DIR/SHA256SUMS..."
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 -c "$ARCHIVE_DIR/SHA256SUMS"
else
  sha256sum -c "$ARCHIVE_DIR/SHA256SUMS"
fi

PY="${LOOPQ_PY:-}"
if [[ -z "$PY" ]]; then
  if [[ -x "$ROOT/.mlx-venv/bin/python" ]]; then
    PY="$ROOT/.mlx-venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PY="$(command -v python3)"
  fi
fi

if [[ -n "$PY" ]]; then
  "$PY" - "$WEIGHTS" "$META" <<'PYEOF'
import json, sys
from pathlib import Path
try:
    import mlx.core as mx
    import mlx_lm
    w = mx.load(sys.argv[1])
    meta = json.loads(Path(sys.argv[2]).read_text())
    n_params = sum(v.size for v in w.values())
    assert len(w) == 176, f"expected 176 tensors, got {len(w)}"
    assert n_params == 21_544_960, f"expected 21,544,960 params, got {n_params}"
    print(
        f"[verify] MLX {mx.__version__} / mlx-lm {mlx_lm.__version__}: "
        f"loaded {len(w)} tensors ({n_params:,} params), mode={meta['loop_config']['mode']}, T_max={meta['T_max']}"
    )
except ImportError:
    print("[info] MLX not installed in current python; skipped tensor-level check (set LOOPQ_PY to verify).")
PYEOF
fi

if [[ -d "models/Qwen3.8-27B-8bit" ]]; then
  echo "[verify] Found base model directory: models/Qwen3.8-27B-8bit"
else
  echo "[note] models/Qwen3.8-27B-8bit is not present in this checkout yet."
  echo "       See $ARCHIVE_DIR/README.md ('2. Base Model & Python Environment') to symlink or convert it."
fi

cat <<'EOF'

Ready to run the archived Gate 4 winning adapter (optimal point: T=2, thinking off):

  MLX_MPI_LIBNAME=/nonexistent "${LOOPQ_PY:-.mlx-venv/bin/python}" scripts/serve_loop.py \
    --depth 2 --checkpoint runs/gate4_cotret/ckpt_300.safetensors --port 9128

EOF
