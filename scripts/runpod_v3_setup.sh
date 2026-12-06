#!/usr/bin/env bash
# Fast pod bootstrap script for Looped Qwen3.8-27B v3 on RunPod.
# Assumes the pod is launched with image: jasontitus/loopedqwen-v3:cu128
# (so mlx[cuda12], mlx-lm, hf_transfer, safetensors, pyarrow, tmux are pre-installed).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/loopedqwen}"
BRANCH="${BRANCH:-feat/v3-bugopt}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.8-27B}"
WARMSTART_REPO="${WARMSTART_REPO:-sliderforthewin/loopedqwen-v3-staging}"

echo "=== 1. Verify MLX CUDA GPU ==="
python3 -c '
import mlx.core as mx
print("mlx version:", mx.__version__)
print("default_device:", mx.default_device())
print("cuda available:", mx.cuda.is_available() if hasattr(mx, "cuda") else "n/a")
'

echo "=== 2. Clone or update repo ($BRANCH) ==="
if [ -n "${GITHUB_TOKEN:-}" ]; then
  REPO_URL="https://x-access-token:${GITHUB_TOKEN}@github.com/jasontitus/loopedqwen.git"
else
  REPO_URL="https://github.com/jasontitus/loopedqwen.git"
fi
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone --branch "$BRANCH" --single-branch "$REPO_URL" "$REPO_DIR" \
    || (git clone "$REPO_URL" "$REPO_DIR" && cd "$REPO_DIR" && git checkout -B "$BRANCH")
else
  cd "$REPO_DIR"
  git fetch origin && git checkout "$BRANCH" && git pull --ff-only origin "$BRANCH" || true
fi

cd "$REPO_DIR"
mkdir -p runs/v2_coder runs/v3_bugopt data/v3_bugopt

echo "=== 3. Pre-fetch base model ($MODEL_ID) + warmstart weights with hf_transfer ==="
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 -c "
import os
from huggingface_hub import snapshot_download, hf_hub_download

path = snapshot_download('${MODEL_ID}')
print('Base model cached at:', path)

ws_repo = '${WARMSTART_REPO}'
if ws_repo and os.environ.get('HF_TOKEN'):
    for fname in ['ckpt_600.safetensors', 'ckpt_600.json', 'model-mtp.safetensors']:
        dst = os.path.join('runs/v2_coder', fname)
        if not os.path.exists(dst):
            hf_hub_download(repo_id=ws_repo, filename=fname, local_dir='runs/v2_coder')
            print('Downloaded warmstart:', dst)
"

echo "=== Setup complete ==="
