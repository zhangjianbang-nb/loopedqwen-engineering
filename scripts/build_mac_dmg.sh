#!/usr/bin/env bash
# Builds a self-contained macOS `.dmg` installer (`Looped-Qwen3.8-Mac-Installer.dmg`)
# bundling:
#   - `Install Looped Qwen3.8.command` (double-clickable Terminal installer)
#   - `liblooped_qwen38.dylib` (prebuilt mlx-serve v26.11.4+ plugin with LoopCD + MTP)
#   - `install_mac.sh` & `export_mlx_serve_pack.py`
#   - `README.txt`
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DMG="${1:-$REPO_ROOT/Looped-Qwen3.8-Mac-Installer.dmg}"
DYLIB="$REPO_ROOT/plugins/looped_qwen38/zig-out/lib/liblooped_qwen38.dylib"

if [[ ! -f "$DYLIB" ]]; then
  echo "ERROR: $DYLIB not found. Run ./plugins/looped_qwen38/build_from_source.sh first." >&2
  exit 1
fi

STAGE="$(mktemp -d -t looped_qwen_dmg.XXXXXX)"
trap 'rm -rf "$STAGE"' EXIT

VOL_NAME="Looped Qwen3.8 Installer"
APP_DIR="$STAGE/$VOL_NAME"
mkdir -p "$APP_DIR"

cp "$REPO_ROOT/install_mac.sh" "$APP_DIR/install_mac.sh"
cp "$REPO_ROOT/scripts/export_mlx_serve_pack.py" "$APP_DIR/export_mlx_serve_pack.py"
cp "$DYLIB" "$APP_DIR/liblooped_qwen38.dylib"
chmod +x "$APP_DIR/install_mac.sh" "$APP_DIR/liblooped_qwen38.dylib"

cat > "$APP_DIR/Install Looped Qwen3.8.command" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xattr -cr "$HERE" 2>/dev/null || true
echo ""
bash "$HERE/install_mac.sh" "$@"
EOF
chmod +x "$APP_DIR/Install Looped Qwen3.8.command"

cat > "$APP_DIR/README.txt" <<'EOF'
Looped Qwen3.8-27B — Easy Mac Installer (Apple Silicon)
=======================================================

What this installs:
  A private, offline AI assistant (Looped Qwen 3.8 27B) that thinks deeper
  internally while writing ~2x less filler text — giving you a local browser
  chat app AND a local server for Claude Code, Cursor, Cline, and ChatBox.

How to install from this Disk Image (.dmg):
  1. Double-click "Install Looped Qwen3.8.command".
     (Tip: If macOS says the file is from an unidentified developer,
      right-click "Install Looped Qwen3.8.command" -> click "Open" -> "Open".)
  2. Wait for the one-time model download to finish (0 GB if you already
     downloaded Qwen 3.8 in MLX-Serve!).
  3. Your web browser will automatically open http://127.0.0.1:11234 so you
     can start chatting right away!

Even faster (Terminal one-liner — skips macOS Gatekeeper popups):
  Open Terminal (Cmd+Space -> type Terminal) and paste:
    curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash

Connecting your favorite AI apps once running:
  - Browser Chat       : http://127.0.0.1:11234
  - MLX-Serve Mac App  : Select "Looped-Qwen3.8-27B" from the model menu
  - Claude Code        : Run `mlx-serve launch claude` in Terminal
  - Cursor / Cline     : Base URL = http://127.0.0.1:11234/v1
                         API Key  = local
                         Model    = Looped-Qwen3.8-27B

Full User Guide: https://github.com/jasontitus/loopedqwen/blob/main/docs/USER_GUIDE.md
EOF

rm -f "$OUT_DMG"
hdiutil create \
  -volname "$VOL_NAME" \
  -srcfolder "$APP_DIR" \
  -ov \
  -format UDZO \
  "$OUT_DMG" >/dev/null

echo "Built macOS installer disk image: $OUT_DMG ($(du -h "$OUT_DMG" | awk '{print $1}'))"
