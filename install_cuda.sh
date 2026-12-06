#!/usr/bin/env bash
# ==============================================================================
# Looped Qwen3.8-27B — One-Command NVIDIA CUDA (`vLLM`) Installer & Launcher
# ==============================================================================
# Auto-detects NVIDIA GPU count & VRAM (choosing BF16 on >=72 GB VRAM or FP8 on
# >=48 GB GPUs with TP=1), installs `vllm`
# (if missing) and the zero-fork `vllm-looped-qwen38` plugin, pre-caches the
# 240 MB `v3.1` adapter from HuggingFace, writes `~/.local/bin/looped-qwen-cuda`,
# and launches `vllm serve` with `T=3 + LoopCD-Hidden (omega=0.15)`.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_cuda.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_cuda.sh | bash -s -- --fp8 --no-start
# ==============================================================================
set -euo pipefail

GITHUB_REPO="jasontitus/loopedqwen"
MODEL_CHOICE="auto"   # auto | bf16 | fp8 | <explicit HF repo>
VARIANT="v3.1"
NUM_PASSES="3"
CD_OMEGA=""
TP_SIZE="auto"
MAX_MODEL_LEN="81920"
PORT="8000"
HOST="0.0.0.0"
START_SERVER="1"
SKIP_MODELS="0"
DRY_RUN="0"

usage() {
  cat <<'EOF'
Usage: install_cuda.sh [options]

Options:
  --bf16                 Force BF16 base model (Qwen/Qwen3.8-27B, recommended >=75 GB VRAM)
  --fp8                  Force FP8 base model (Qwen/Qwen3.8-27B-FP8, fits >=48 GB GPU, TP=1)
  --model <repo|dir>     Explicit HuggingFace model ID or local checkpoint directory
  --variant <v3.1|v3>    Looped adapter checkpoint variant (default: v3.1)
  --passes <1..8>        Recurrent core passes T (default: 3)
  --omega <float>        LoopCD-Hidden extrapolation weight (default: 0.15 for T>=3, 0.0 for T<3)
  --tp <n>               Tensor parallel size (currently requires 1; default: 1)
  --max-model-len <n>    Maximum context length (default: 81920; auto-adjusted to 65536 on tight VRAM)
  --port <n>             vLLM OpenAI server port (default: 8000)
  --host <ip>            vLLM bind address (default: 0.0.0.0)
  --no-start             Install plugin, pre-cache adapter, and write launcher without starting server
  --skip-models          Install plugin & launcher only (skip pre-caching adapter)
  --dry-run              Detect GPUs & print planned vLLM command without installing anything
  -h, --help             Show this help message
EOF
}

need_arg() {
  if (( $1 < 2 )); then
    echo "ERROR: $2 requires a value." >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bf16) MODEL_CHOICE="bf16"; shift ;;
    --fp8) MODEL_CHOICE="fp8"; shift ;;
    --model) need_arg "$#" "$1"; MODEL_CHOICE="$2"; shift 2 ;;
    --variant) need_arg "$#" "$1"; VARIANT="$2"; shift 2 ;;
    --passes) need_arg "$#" "$1"; NUM_PASSES="$2"; shift 2 ;;
    --omega) need_arg "$#" "$1"; CD_OMEGA="$2"; shift 2 ;;
    --tp) need_arg "$#" "$1"; TP_SIZE="$2"; shift 2 ;;
    --max-model-len) need_arg "$#" "$1"; MAX_MODEL_LEN="$2"; shift 2 ;;
    --port) need_arg "$#" "$1"; PORT="$2"; shift 2 ;;
    --host) need_arg "$#" "$1"; HOST="$2"; shift 2 ;;
    --no-start) START_SERVER="0"; shift ;;
    --skip-models) SKIP_MODELS="1"; START_SERVER="0"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

GPU_COUNT=0
PER_GPU_MB=0
GPU_NAME="none"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_COUNT="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | wc -l | tr -d ' ')"
  if (( GPU_COUNT > 0 )); then
    PER_GPU_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')"
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)"
  fi
fi
PER_GPU_GB=$(( PER_GPU_MB / 1024 ))
TOTAL_VRAM_GB=$(( (PER_GPU_MB * (GPU_COUNT > 0 ? GPU_COUNT : 1)) / 1024 ))

if [[ "$TP_SIZE" == "auto" ]]; then
  TP_SIZE="1"
elif [[ "$TP_SIZE" != "1" ]]; then
  echo "ERROR: vllm-looped-qwen38 currently requires --tp 1 (tensor_parallel_size == 1; use a >=48 GB GPU for FP8 or >=80 GB for BF16)." >&2
  exit 1
fi

if ! [[ "$NUM_PASSES" =~ ^[1-8]$ ]]; then
  echo "ERROR: --passes must be an integer in 1..8, got '$NUM_PASSES'." >&2
  exit 1
fi

EFFECTIVE_VRAM_GB=$(( (PER_GPU_MB * TP_SIZE) / 1024 ))
DTYPE_ARGS=()

if [[ "$MODEL_CHOICE" == "auto" ]]; then
  if (( EFFECTIVE_VRAM_GB >= 72 || GPU_COUNT == 0 )); then
    BASE_MODEL="Qwen/Qwen3.8-27B"
    DTYPE_ARGS=(--dtype bfloat16)
  else
    BASE_MODEL="Qwen/Qwen3.8-27B-FP8"
    if (( EFFECTIVE_VRAM_GB < 56 && MAX_MODEL_LEN > 65536 )); then
      MAX_MODEL_LEN="65536"
    fi
  fi
elif [[ "$MODEL_CHOICE" == "bf16" ]]; then
  BASE_MODEL="Qwen/Qwen3.8-27B"
  DTYPE_ARGS=(--dtype bfloat16)
elif [[ "$MODEL_CHOICE" == "fp8" ]]; then
  BASE_MODEL="Qwen/Qwen3.8-27B-FP8"
else
  BASE_MODEL="$MODEL_CHOICE"
fi

if [[ -z "$CD_OMEGA" ]]; then
  if (( NUM_PASSES >= 3 )); then
    CD_OMEGA="0.15"
  else
    CD_OMEGA="0.0"
  fi
fi

echo "=================================================================="
echo " Looped Qwen3.8-27B — NVIDIA CUDA (vLLM) Setup"
echo "=================================================================="
echo "  Detected GPUs           : ${GPU_COUNT}x ${GPU_NAME} (${PER_GPU_GB} GB each)"
echo "  Selected Base Model     : ${BASE_MODEL} (TP=${TP_SIZE}, max_len=${MAX_MODEL_LEN})"
echo "  Adapter Variant         : ${VARIANT} (T=${NUM_PASSES}, LoopCD omega=${CD_OMEGA})"
echo "  OpenAI Endpoint         : http://${HOST}:${PORT}/v1"
echo "  Launcher Path           : $HOME/.local/bin/looped-qwen-cuda"
echo "=================================================================="

if (( GPU_COUNT == 0 )) && [[ "$DRY_RUN" == "0" && "$START_SERVER" == "1" ]]; then
  echo "WARNING: nvidia-smi did not detect an NVIDIA GPU. Switching to --no-start (install only)."
  START_SERVER="0"
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] Planned launch command:"
  echo "  VLLM_LOOPED_CKPT=${VARIANT} VLLM_LOOPED_NUM_PASSES=${NUM_PASSES} VLLM_LOOPED_CD_OMEGA=${CD_OMEGA} \\"
  echo "  vllm serve ${BASE_MODEL} --hf-overrides '{\"architectures\":[\"LoopedQwen3_5ForCausalLM\"]}' ${DTYPE_ARGS[*]:-} --tensor-parallel-size ${TP_SIZE} --max-model-len ${MAX_MODEL_LEN} --host ${HOST} --port ${PORT}"
  exit 0
fi

PY_BIN="${PYTHON:-$(command -v python3 || command -v python)}"
if [[ -z "$PY_BIN" ]]; then
  echo "ERROR: python3 not found on PATH." >&2
  exit 1
fi

SCRIPT_SOURCE_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

if ! "$PY_BIN" -c "import vllm" >/dev/null 2>&1; then
  echo "==> [1/3] Installing vLLM (not yet present in $PY_BIN)..."
  "$PY_BIN" -m pip install --upgrade vllm hf_transfer
else
  echo "==> [1/3] Found existing vLLM in $PY_BIN; installing hf_transfer for fast downloads..."
  "$PY_BIN" -m pip install --quiet --upgrade hf_transfer huggingface_hub safetensors
fi

echo "==> [2/3] Installing zero-fork vllm-looped-qwen38 plugin..."
if [[ -n "$SCRIPT_SOURCE_DIR" && -f "$SCRIPT_SOURCE_DIR/vllm_looped_qwen38/pyproject.toml" ]]; then
  "$PY_BIN" -m pip install --no-deps -e "$SCRIPT_SOURCE_DIR/vllm_looped_qwen38"
else
  "$PY_BIN" -m pip install --upgrade "git+https://github.com/${GITHUB_REPO}.git#subdirectory=vllm_looped_qwen38"
fi

if [[ "$SKIP_MODELS" == "0" ]]; then
  echo "==> Pre-caching 240 MB Looped Qwen3.8 (${VARIANT}) adapter from HuggingFace..."
  HF_HUB_ENABLE_HF_TRANSFER=1 "$PY_BIN" -c "
from vllm_looped_qwen38.modeling_looped_qwen3_5 import resolve_adapter_checkpoint
p = resolve_adapter_checkpoint('${VARIANT}')
print('Cached adapter at:', p)
"
fi

mkdir -p "$HOME/.local/bin"
LAUNCHER="$HOME/.local/bin/looped-qwen-cuda"
DTYPE_STR="${DTYPE_ARGS[*]:-}"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER="\${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export VLLM_LOOPED_CKPT="\${VLLM_LOOPED_CKPT:-$VARIANT}"
export VLLM_LOOPED_NUM_PASSES="\${VLLM_LOOPED_NUM_PASSES:-$NUM_PASSES}"
export VLLM_LOOPED_CD_OMEGA="\${VLLM_LOOPED_CD_OMEGA:-$CD_OMEGA}"

MODEL="$BASE_MODEL"
TP="$TP_SIZE"
MAX_LEN="$MAX_MODEL_LEN"
PORT="$PORT"
HOST="$HOST"
DTYPE_FLAG="$DTYPE_STR"
EXTRA=()

_need_arg() {
  if (( \$1 < 2 )); then
    echo "ERROR: \$2 requires a value." >&2
    exit 1
  fi
}

while [[ \$# -gt 0 ]]; do
  case "\$1" in
    --passes) _need_arg "\$#" "\$1"; export VLLM_LOOPED_NUM_PASSES="\$2"; shift 2 ;;
    --passes=*) export VLLM_LOOPED_NUM_PASSES="\${1#*=}"; shift ;;
    --omega) _need_arg "\$#" "\$1"; export VLLM_LOOPED_CD_OMEGA="\$2"; shift 2 ;;
    --omega=*) export VLLM_LOOPED_CD_OMEGA="\${1#*=}"; shift ;;
    --variant|--ckpt) _need_arg "\$#" "\$1"; export VLLM_LOOPED_CKPT="\$2"; shift 2 ;;
    --variant=*|--ckpt=*) export VLLM_LOOPED_CKPT="\${1#*=}"; shift ;;
    --model) _need_arg "\$#" "\$1"; MODEL="\$2"; shift 2 ;;
    --model=*) MODEL="\${1#*=}"; shift ;;
    --fp8) MODEL="Qwen/Qwen3.8-27B-FP8"; DTYPE_FLAG=""; shift ;;
    --bf16) MODEL="Qwen/Qwen3.8-27B"; DTYPE_FLAG="--dtype bfloat16"; shift ;;
    -tp|-tp=*|--tp|--tp=*|--tensor*)
      TP_FLAG="\$1"
      if [[ "\$TP_FLAG" == *=* ]]; then
        TP_VAL="\${TP_FLAG#*=}"
        shift
      else
        if [[ \$# -lt 2 ]]; then
          echo "ERROR: \$TP_FLAG requires a value (currently requires 1)." >&2
          exit 1
        fi
        TP_VAL="\$2"
        shift 2
      fi
      if [[ "\$TP_VAL" != "1" ]]; then
        echo "ERROR: vllm-looped-qwen38 currently requires --tp 1 (tensor_parallel_size == 1; got '\$TP_VAL' via \$TP_FLAG)." >&2
        exit 1
      fi
      TP="\$TP_VAL"
      ;;
    -tp?*)
      TP_FLAG="\$1"
      TP_VAL="\${TP_FLAG#-tp}"
      if [[ "\$TP_VAL" != "1" ]]; then
        echo "ERROR: vllm-looped-qwen38 currently requires --tp 1 (tensor_parallel_size == 1; got '\$TP_VAL' via \$TP_FLAG)." >&2
        exit 1
      fi
      TP="\$TP_VAL"
      shift
      ;;
    --max-model-len) _need_arg "\$#" "\$1"; MAX_LEN="\$2"; shift 2 ;;
    --port) _need_arg "\$#" "\$1"; PORT="\$2"; shift 2 ;;
    --host) _need_arg "\$#" "\$1"; HOST="\$2"; shift 2 ;;
    *) EXTRA+=("\$1"); shift ;;
  esac
done

if [[ "\$TP" != "1" ]]; then
  echo "ERROR: vllm-looped-qwen38 currently requires --tp 1 (tensor_parallel_size == 1; got '\$TP')." >&2
  exit 1
fi

if ! [[ "\$VLLM_LOOPED_NUM_PASSES" =~ ^[1-8]\$ ]]; then
  echo "ERROR: --passes / VLLM_LOOPED_NUM_PASSES must be an integer in 1..8, got '\$VLLM_LOOPED_NUM_PASSES'." >&2
  exit 1
fi

CMD=(
  "$PY_BIN" -m vllm.entrypoints.openai.api_server
  --model "\$MODEL"
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}'
  --tensor-parallel-size "\$TP"
  --max-model-len "\$MAX_LEN"
  --host "\$HOST"
  --port "\$PORT"
)
if [[ -n "\$DTYPE_FLAG" ]]; then
  # shellcheck disable=SC2206
  CMD+=(\$DTYPE_FLAG)
fi
if (( \${#EXTRA[@]} > 0 )); then
  CMD+=("\${EXTRA[@]}")
fi

echo "Launching Looped Qwen3.8-27B on vLLM (T=\$VLLM_LOOPED_NUM_PASSES, LoopCD omega=\$VLLM_LOOPED_CD_OMEGA, ckpt=\$VLLM_LOOPED_CKPT)..."
exec "\${CMD[@]}"
EOF
chmod +x "$LAUNCHER"

echo "==> [3/3] Installed CUDA launcher: $LAUNCHER"
echo "    - Start server          : $LAUNCHER"
echo "    - Switch passes / omega : $LAUNCHER --passes 2 --omega 0"
echo "    - Switch to FP8         : $LAUNCHER --fp8"

if [[ "$START_SERVER" == "1" ]]; then
  echo ""
  exec "$LAUNCHER"
fi
