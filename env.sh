# Project environment: mlx-lm 0.31.3 + mlx 0.32.2 (python 3.13), has models/qwen3_5.py
export LOOPQ_PY="${LOOPQ_PY:-python3}"
export LOOPQ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export BASE_MODEL=$LOOPQ_ROOT/models/Qwen3.8-27B-8bit
export HF_BF16=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
