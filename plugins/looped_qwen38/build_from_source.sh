#!/usr/bin/env bash
# Reproducible one-command source build for `liblooped_qwen38.dylib` (macOS arm64).
# Automatically downloads `mlx-serve-plugin-kit-26.11.4` (including its pinned Zig 0.17.0
# toolchain) if `./mlx-serve-plugin-kit` is not already present.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

KIT_VERSION="${MLX_SERVE_KIT_VERSION:-26.11.4}"
KIT_DIR="${MLX_SERVE_KIT:-$SCRIPT_DIR/mlx-serve-plugin-kit}"
KIT_URL="https://github.com/ddalcu/mlx-serve/releases/download/v${KIT_VERSION}/mlx-serve-plugin-kit-${KIT_VERSION}.tar.gz"

if [[ ! -f "$KIT_DIR/build.zig.zon" ]]; then
  echo "==> Downloading mlx-serve-plugin-kit-${KIT_VERSION} (~1.3 MB, includes Zig 0.17.0)..."
  TMP_TAR="$(mktemp -t mlx_serve_kit.XXXXXX.tar.gz)"
  TMP_EXTRACT="$(mktemp -d -t mlx_serve_kit_extract.XXXXXX)"
  trap 'rm -rf "$TMP_TAR" "$TMP_EXTRACT"' EXIT
  curl -fL --retry 3 -o "$TMP_TAR" "$KIT_URL"
  tar -xzf "$TMP_TAR" -C "$TMP_EXTRACT"
  EXTRACTED="$(find "$TMP_EXTRACT" -maxdepth 2 -name build.zig.zon -exec dirname {} \; | head -n 1)"
  if [[ -z "$EXTRACTED" ]]; then
    echo "ERROR: Could not locate build.zig.zon in downloaded plugin kit archive." >&2
    exit 1
  fi
  rm -rf "$KIT_DIR"
  mv "$EXTRACTED" "$KIT_DIR"
fi

if [[ "$KIT_DIR" != "$SCRIPT_DIR/mlx-serve-plugin-kit" ]]; then
  rm -rf "$SCRIPT_DIR/mlx-serve-plugin-kit"
  ln -s "$KIT_DIR" "$SCRIPT_DIR/mlx-serve-plugin-kit"
fi

ZIG_BIN="${ZIG:-$SCRIPT_DIR/mlx-serve-plugin-kit/.zig-toolchain/zig}"
if [[ ! -x "$ZIG_BIN" ]]; then
  ZIG_BIN="$(command -v zig || true)"
fi
if [[ -z "$ZIG_BIN" ]]; then
  echo "ERROR: Zig 0.17.0 toolchain not found in $KIT_DIR/.zig-toolchain/zig or PATH." >&2
  exit 1
fi

echo "==> Building liblooped_qwen38.dylib with $($ZIG_BIN version)..."
"$ZIG_BIN" build -Doptimize=ReleaseFast

echo "==> Running MLX-free unit tests..."
"$ZIG_BIN" build test

DYLIB="$SCRIPT_DIR/zig-out/lib/liblooped_qwen38.dylib"
echo "==> Built: $DYLIB ($(du -h "$DYLIB" | awk '{print $1}'))"

if command -v mlx-serve >/dev/null 2>&1; then
  echo "==> Running mlx-serve plugin conformance suite..."
  mlx-serve plugin check "$DYLIB"
fi

echo "==> Done! Install into mlx-serve with:"
echo "    mlx-serve plugin install \"$DYLIB\" --yes"
