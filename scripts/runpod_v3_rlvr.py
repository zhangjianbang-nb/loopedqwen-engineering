#!/usr/bin/env python3
"""Autonomous RunPod runner for Stage 2 (vLLM-Accelerated Outcome-Verified RLVR)
+ Stage 3 (Final BF16 MTP Drafter Re-Calibration on the RLVR adapter).

Uses `jasontitus/loopedqwen-v3:cu128` (system `mlx[cuda12]` + `mlx-lm`) and installs
`vllm==0.34.0` + `vllm_looped_qwen38` into an isolated `/opt/vllm` venv via `uv` so
rollout generation runs at `1,200+ tok/s` in a clean subprocess before MLX-CUDA runs
250 GSPO + T=1 KL + LoopMTP steps + 400 MTP drafter alignment steps.

Enforces dual kill-switches (`trap self_terminate EXIT` inside the pod + local
`finally:` `terminate_pod`) so zero idle GPU billing can ever occur.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runpod_v3_eval import scp_to
from runpod_v3_smoke import (
    gql,
    read_gh_token,
    read_hf_token,
    read_runpod_key,
    ssh_run,
    terminate_pod,
    wait_for_ssh,
)
from runpod_v3_train import create_train_pod, pod_is_alive


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="jasontitus/loopedqwen-v3:cu128")
    ap.add_argument("--hf-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--stage1b-ckpt", default="v3_runs/stage1b_4k/ckpt_600")
    ap.add_argument("--num-prompts", type=int, default=480)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--steps-rlvr", type=int, default=250)
    ap.add_argument("--steps-mtp", type=int, default=400)
    ap.add_argument("--mtp-seq-len", type=int, default=1536)
    ap.add_argument("--mtp-only", action="store_true", help="Run Stage 3 MTP directly from HF v3_runs/stage2_rlvr/ckpt_final")
    ap.add_argument("--memory-limit-gb", type=float, default=75.0)
    ap.add_argument("--max-hours", type=float, default=2.8)
    ap.add_argument("--local-out", default="runs/v3_bugopt")
    args = ap.parse_args()

    api_key = read_runpod_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    candidates = [
        ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
        ("NVIDIA H200", "COMMUNITY"),
        ("NVIDIA H200", "SECURE"),
        ("NVIDIA H100 80GB HBM3", "SECURE"),
    ]

    pod_id = ""
    host = ""
    port = 0
    rc = 1
    t_start = time.time()

    try:
        for gpu_type, cloud_type in candidates:
            try:
                cand_id = create_train_pod(
                    api_key,
                    gpu_type=gpu_type,
                    image=args.image,
                    cloud_type=cloud_type,
                    hf_token=hf_token,
                    gh_token=gh_token,
                    ssh_pub=ssh_pub,
                )
            except RuntimeError as exc:
                msg = str(exc)
                if "SUPPLY_CONSTRAINT" in msg or "CONCURRENCY_EXCEEDED" in msg:
                    print(f"[rlvr] {gpu_type} ({cloud_type}) busy, trying next...", flush=True)
                    continue
                raise

            print(f"[rlvr] Probing MLX-CUDA on {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
            try:
                cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=300)
                ok = False
                for _ in range(10):
                    if ssh_run(
                        cand_host,
                        cand_port,
                        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                        "python3 -c 'import mlx.core as mx; assert mx.cuda.is_available(); print(\"MLX_CUDA_OK\", mx.__version__)'",
                        timeout_s=45,
                    ) == 0:
                        ok = True
                        break
                    time.sleep(4)
                if ok:
                    pod_id, host, port = cand_id, cand_host, cand_port
                    break
                terminate_pod(api_key, cand_id)
            except Exception as exc:
                print(f"[rlvr] Preflight failed on {cand_id} ({exc}); terminating...", flush=True)
                try:
                    terminate_pod(api_key, cand_id)
                except Exception:
                    pass

        if not pod_id:
            raise RuntimeError("No healthy MLX-CUDA GPU booted on RunPod")

        max_secs = int(args.max_hours * 3600)
        mtp_only_flag = "1" if args.mtp_only else "0"
        remote_script = f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME=/workspace/.cache/huggingface
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi

self_terminate() {{
  local ec=$?
  echo "$ec" > /workspace/rlvr.rc
  echo "[rlvr-pod] Exiting ($ec). Uploading final artifacts & self-terminating pod ${{RUNPOD_POD_ID:-unknown}}..."
  python3 -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    api = HfApi()
    for sub, pfx in (('runs/v3_bugopt/stage2_rlvr', 'v3_runs/stage2_rlvr'), ('runs/v3_bugopt/drafter_final', 'v3_runs/drafter_final')):
        d = Path('/workspace/loopedqwen') / sub
        if d.exists():
            for p in d.glob('*'):
                if p.is_file() and not p.name.startswith('_'):
                    api.upload_file(path_or_fileobj=str(p), path_in_repo=f'{{pfx}}/{{p.name}}', repo_id='{args.hf_repo}')
    lp = Path('/workspace/rlvr.log')
    if lp.exists():
        log_dest = 'v3_runs/drafter_final/mtp_pod.log' if '{mtp_only_flag}' == '1' else 'v3_runs/stage2_rlvr/rlvr_pod.log'
        api.upload_file(path_or_fileobj=str(lp), path_in_repo=log_dest, repo_id='{args.hf_repo}')
except Exception as e:
    print('upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation(\\$id: String!) {{ podTerminate(input: {{podId: \\$id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'v3-rlvr-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[rlvr-pod] Self-terminated pod', pid)
    except Exception as e:
        print('[rlvr-pod] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

REPO_URL="https://x-access-token:${{GITHUB_TOKEN}}@github.com/jasontitus/loopedqwen.git"
rm -rf /workspace/loopedqwen
git clone --branch feat/v3-bugopt --single-branch "$REPO_URL" /workspace/loopedqwen
cd /workspace/loopedqwen
bash scripts/runpod_v3_setup.sh

if [ "{mtp_only_flag}" != "1" ]; then
  # Install isolated /opt/vllm venv for 1,200+ tok/s RLVR rollout generation
  export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  export UV_CACHE_DIR=/tmp/.uv_cache
  uv venv /opt/vllm --python 3.12 --clear
  uv pip install --python /opt/vllm/bin/python "vllm==0.34.0" hf_transfer pyarrow safetensors huggingface_hub
  uv pip install --python /opt/vllm/bin/python --no-deps /workspace/loopedqwen/vllm_looped_qwen38
  export PYTHONPATH="/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen:${{PYTHONPATH:-}}"

  echo "=== Downloading Qwen/Qwen3.8-27B + Stage 1B ckpt + RLVR pool ==="
  python3 -c "
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.8-27B')
for fname in ['rlvr_pool.jsonl', 'sft_train_2k.jsonl', 'gsm8k_train.parquet']:
    hf_hub_download(repo_id='{args.hf_repo}', filename=f'v3_data/{{fname}}', local_dir='data/v3_bugopt')
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='{args.hf_repo}', filename='{args.stage1b_ckpt}' + ext, local_dir='runs/v3_bugopt/stage1b_dl')
"
  mv data/v3_bugopt/v3_data/* data/v3_bugopt/
  cp -f data/v3_bugopt/gsm8k_train.parquet data/gsm8k_train.parquet
  mkdir -p runs/v3_bugopt/stage1b_4k
  mv runs/v3_bugopt/stage1b_dl/v3_runs/stage1b_4k/* runs/v3_bugopt/stage1b_4k/

  CKPT_1B="runs/v3_bugopt/stage1b_4k/$(basename {args.stage1b_ckpt}).safetensors"
  echo "================ STAGE 2: vLLM-Accelerated Outcome-Verified RLVR ({args.steps_rlvr} steps) ================"
  python3 -u scripts/train_v3_rlvr.py \\
    --phase all \\
    --vllm-python /opt/vllm/bin/python \\
    --model Qwen/Qwen3.8-27B \\
    --resume "$CKPT_1B" \\
    --mtp-weights runs/v2_coder/model-mtp.safetensors \\
    --rlvr-pool data/v3_bugopt/rlvr_pool.jsonl \\
    --num-prompts {args.num_prompts} \\
    --group-size {args.group_size} \\
    --steps {args.steps_rlvr} \\
    --memory-limit-gb {args.memory_limit_gb} \\
    --post-ckpt-cmd "python3 scripts/sync_ckpt_hf.py {{ckpt}} {args.hf_repo} v3_runs/stage2_rlvr" \\
    --out runs/v3_bugopt/stage2_rlvr

  python3 scripts/sync_ckpt_hf.py runs/v3_bugopt/stage2_rlvr/ckpt_final.safetensors {args.hf_repo} v3_runs/stage2_rlvr
else
  echo "=== Downloading Qwen/Qwen3.8-27B + Stage 2 ckpt_final + sft_train_2k ==="
  python3 -c "
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.8-27B')
hf_hub_download(repo_id='{args.hf_repo}', filename='v3_data/sft_train_2k.jsonl', local_dir='data/v3_bugopt')
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='{args.hf_repo}', filename='v3_runs/stage2_rlvr/ckpt_final' + ext, local_dir='runs/v3_bugopt/stage2_dl')
"
  mv data/v3_bugopt/v3_data/* data/v3_bugopt/
  mkdir -p runs/v3_bugopt/stage2_rlvr
  mv runs/v3_bugopt/stage2_dl/v3_runs/stage2_rlvr/* runs/v3_bugopt/stage2_rlvr/
fi

echo "================ STAGE 3: Final BF16 MTP Drafter Alignment ({args.steps_mtp} steps) ================"
python3 -u train_drafter.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint runs/v3_bugopt/stage2_rlvr/ckpt_final.safetensors \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --code-data data/v3_bugopt/sft_train_2k.jsonl \\
  --seq-len {args.mtp_seq_len} \\
  --mode mtp --depth 2 --steps {args.steps_mtp} \\
  --out runs/v3_bugopt/drafter_final

echo "================ ALL STAGE 2 RLVR + STAGE 3 MTP COMPLETE ================"
"""
        scp_to(host, port, "scripts/train_v3_rlvr.py", "/tmp/train_v3_rlvr.py")
        wrapper = (
            f"cat <<'EOF_RLVR' > /workspace/run_rlvr.sh\n{remote_script}\nEOF_RLVR\n"
            f"chmod +x /workspace/run_rlvr.sh\n"
            f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_rlvr.sh > /workspace/rlvr.log 2>&1 < /dev/null &\n"
            f"sleep 2 && ps aux | grep run_rlvr.sh | grep -v grep\n"
        )
        assert ssh_run(host, port, wrapper, timeout_s=60) == 0, "Failed launching remote run_rlvr.sh"
        print(f"[rlvr] Detached RLVR+MTP job started on pod {pod_id} (cap={args.max_hours}h)!", flush=True)

        deadline = t_start + max_secs + 180
        while time.time() < deadline:
            time.sleep(45)
            if not pod_is_alive(api_key, pod_id):
                print(f"[poll {(time.time()-t_start)/60:.1f}m] Pod {pod_id} self-terminated cleanly!", flush=True)
                pod_id = ""
                rc = 0
                break
            try:
                out = subprocess.check_output(
                    [
                        "ssh", "-4", "-i", str(Path.home() / ".ssh/id_ed25519"), "-p", str(port),
                        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "ConnectTimeout=15", f"root@{host}",
                        "if [ -f /workspace/rlvr.rc ]; then echo DONE:$(cat /workspace/rlvr.rc); fi; tail -n 4 /workspace/rlvr.log 2>/dev/null || true",
                    ],
                    text=True,
                    timeout=30,
                )
            except Exception as exc:
                print(f"[poll {(time.time()-t_start)/60:.1f}m] SSH retry ({exc})", flush=True)
                continue
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            done_rc = None
            for ln in lines:
                if ln.startswith("DONE:"):
                    done_rc = int(ln.split(":", 1)[1].strip())
            tail = " | ".join(ln for ln in lines if not ln.startswith("DONE:"))[-260:]
            print(f"[poll {(time.time()-t_start)/60:.1f}m] {tail}", flush=True)
            if done_rc is not None:
                rc = done_rc
                break
    finally:
        if pod_id and pod_is_alive(api_key, pod_id):
            try:
                terminate_pod(api_key, pod_id)
            except Exception as exc:
                print(f"[CRITICAL] Failed terminating {pod_id}: {exc}", flush=True)

    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    subprocess.call([
        sys.executable, "-c",
        f"from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='{args.hf_repo}', allow_patterns=['v3_runs/stage2_rlvr/*', 'v3_runs/drafter_final/*'], local_dir='{local_out}')"
    ])
    sys.exit(rc)


if __name__ == "__main__":
    main()
