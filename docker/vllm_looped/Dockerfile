# Turnkey CUDA vLLM image with `vllm-looped-qwen38` pre-installed and `v3.1` adapter pre-cached.
#
# Build (from repository root):
#   docker build -f docker/vllm_looped/Dockerfile -t looped-qwen38-vllm .
#
# Run OpenAI-compatible vLLM server (80 GB+ GPU; pass MODEL=Qwen/Qwen3.8-27B-FP8 on 48 GB GPUs):
#   docker run --gpus all --ipc=host -p 8000:8000 \
#     -v ~/.cache/huggingface:/workspace/.cache/huggingface \
#     looped-qwen38-vllm
FROM vllm/vllm-openai:latest

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_HOME=/workspace/.cache/huggingface \
    VLLM_LOOPED_CKPT=v3.1 \
    VLLM_LOOPED_NUM_PASSES=3 \
    VLLM_LOOPED_CD_OMEGA=0.15

RUN python3 -m pip install --no-cache-dir hf_transfer "huggingface_hub>=0.24.0" pyarrow httpx safetensors

COPY vllm_looped_qwen38 /opt/vllm_looped_qwen38
RUN python3 -m pip install --no-cache-dir --no-deps -e /opt/vllm_looped_qwen38

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      openssh-server git rsync curl ca-certificates \
    && mkdir -p /var/run/sshd /root/.ssh /workspace \
    && chmod 700 /root/.ssh \
    && rm -rf /var/lib/apt/lists/* \
    && printf '#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p /var/run/sshd /root/.ssh /workspace\nchmod 700 /root/.ssh\nif [ -n "${PUBLIC_KEY:-}" ]; then\n  echo "$PUBLIC_KEY" > /root/.ssh/authorized_keys\n  chmod 600 /root/.ssh/authorized_keys\n  env | grep -E "^(HF_|GITHUB_|RUNPOD_|CUDA_|NVIDIA_|VLLM_|PATH=|LD_LIBRARY_PATH=)" > /etc/rp_environment || true\n  ssh-keygen -A >/dev/null 2>&1 || true\n  if [ "${RUNPOD_SSH_ONLY:-0}" = "1" ]; then\n    exec /usr/sbin/sshd -D -e\n  fi\n  /usr/sbin/sshd\nfi\nif [ "$#" -gt 0 ]; then\n  exec "$@"\nfi\nMODEL="${MODEL:-Qwen/Qwen3.8-27B}"\nDTYPE_ARGS=()\nif [ "$MODEL" = "Qwen/Qwen3.8-27B" ]; then\n  DTYPE_ARGS=(--dtype bfloat16)\nfi\nexec python3 -m vllm.entrypoints.openai.api_server \\\n  --model "$MODEL" \\\n  --hf-overrides '\''{"architectures":["LoopedQwen3_5ForCausalLM"]}'\'' \\\n  "${DTYPE_ARGS[@]}" \\\n  --tensor-parallel-size "${TP_SIZE:-1}" \\\n  --max-model-len "${MAX_MODEL_LEN:-81920}" \\\n  --host 0.0.0.0 --port "${PORT:-8000}"\n' > /entrypoint_looped.sh \
    && chmod +x /entrypoint_looped.sh

EXPOSE 8000 22
WORKDIR /workspace
ENTRYPOINT ["/entrypoint_looped.sh"]
CMD []
