#!/usr/bin/env python3
"""Autonomous RunPod runner for Looped Qwen3.8-27B v3 Stage 1A + Stage 1B + Stage 3 MTP.

Belt-and-suspenders cost & reliability guarantees:
  * Uses pre-baked image `jasontitus/loopedqwen-v3:cu128` (zero pip install time).
  * Cheapest-first Hopper selection with MLX-CUDA preflight:
      1. Community H100 SXM ($2.69/hr)
      2. Community H200 SXM ($3.59/hr, 141 GB VRAM)
      3. Secure H100 SXM ($4.39/hr)
  * Syncs EVERY saved checkpoint (`ckpt_*.safetensors` + `.json` + `train.jsonl`)
    to `sliderforthewin/loopedqwen-v3-staging` immediately via `scripts/sync_ckpt_hf.py`.
  * DUAL KILL SWITCH so the pod can NEVER be left running idle:
      1. Pod-side `trap cleanup EXIT` calls RunPod GraphQL `podTerminate($RUNPOD_POD_ID)`
         the instant training finishes, crashes, or hits `timeout` — EVEN IF THIS MAC
         SLEEPS OR LOSES NETWORK.
      2. Local `finally:` block calls `terminate_pod(api_key, pod_id)` BEFORE
         downloading final artifacts from HuggingFace to local `runs/v3_bugopt/`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runpod_v3_smoke import (
    gql,
    read_gh_token,
    read_hf_token,
    read_runpod_key,
    ssh_run,
    terminate_pod,
    wait_for_ssh,
)


def create_train_pod(
    api_key: str,
    *,
    gpu_type: str,
    image: str,
    cloud_type: str,
    hf_token: str,
    gh_token: str,
    ssh_pub: str,
) -> str:
    env = [
        {"key": "PUBLIC_KEY", "value": ssh_pub},
        {"key": "HF_HUB_ENABLE_HF_TRANSFER", "value": "1"},
        {"key": "RUNPOD_API_KEY", "value": api_key},
    ]
    if hf_token:
        env.append({"key": "HF_TOKEN", "value": hf_token})
    if gh_token:
        env.append({"key": "GITHUB_TOKEN", "value": gh_token})

    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus imageName
      }
    }
    """
    variables = {
        "input": {
            "cloudType": cloud_type,
            "gpuCount": 1,
            "volumeInGb": 150,
            "containerDiskInGb": 30,
            "minVcpuCount": 4,
            "minMemoryInGb": 32,
            "gpuTypeId": gpu_type,
            "name": "loopedqwen-v3-train",
            "imageName": image,
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "env": env,
        }
    }
    res = gql(api_key, mutation, variables)["podFindAndDeployOnDemand"]
    print(f"[runpod] Created pod {res['id']} ({res['name']}) image={res['imageName']}", flush=True)
    return res["id"]


def pod_is_alive(api_key: str, pod_id: str) -> bool:
    for attempt in range(6):
        try:
            res = gql(api_key, "query($id: String!) { pod(input: {podId: $id}) { id desiredStatus } }", {"id": pod_id})
            return bool(res.get("pod"))
        except Exception as exc:
            msg = str(exc)
            if "POD_NOT_FOUND" in msg or "not found" in msg.lower():
                return False
            # Transient local Wi-Fi / DNS blip: assume pod is still alive and retry
            time.sleep(3 * (attempt + 1))
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="NVIDIA H100 80GB HBM3")
    ap.add_argument("--cloud", default="COMMUNITY", choices=["COMMUNITY", "SECURE", "ALL"])
    ap.add_argument("--image", default="jasontitus/loopedqwen-v3:cu128")
    ap.add_argument("--hf-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--skip-1a", action="store_true", help="Resume directly from HF v3_runs/stage1a_2k/ckpt_600")
    ap.add_argument("--steps-1a", type=int, default=600)
    ap.add_argument("--steps-1b", type=int, default=600)
    ap.add_argument("--steps-mtp", type=int, default=400)
    ap.add_argument("--memory-limit-gb", type=float, default=75.0)
    ap.add_argument("--max-hours", type=float, default=7.5)
    ap.add_argument("--local-out", default="runs/v3_bugopt")
    args = ap.parse_args()

    api_key = read_runpod_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    candidates = [(args.gpu, args.cloud)]
    if args.gpu == "NVIDIA H100 80GB HBM3" and args.cloud == "COMMUNITY":
        candidates.extend([
            ("NVIDIA H200", "COMMUNITY"),
            ("NVIDIA H100 80GB HBM3", "ALL"),
        ])

    pod_id = None
    host = ""
    port = 0
    rc = 1
    t_start = time.time()
    try:
        for _wait_round in range(30):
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
                        print(f"[train] Capacity/concurrency limit on {gpu_type} ({cloud_type}), trying next...", flush=True)
                        continue
                    raise

                print(f"[train] Probing GPU & MLX-CUDA on pod {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
                try:
                    cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=360)
                    ssh_ok = False
                    for _ in range(10):
                        if ssh_run(
                            cand_host,
                            cand_port,
                            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                            "python3 -c 'import mlx.core as mx; assert mx.cuda.is_available(); print(\"MLX_CUDA_OK\", mx.__version__)'",
                            timeout_s=45,
                        ) == 0:
                            ssh_ok = True
                            break
                        time.sleep(4)
                    if ssh_ok:
                        pod_id, host, port = cand_id, cand_host, cand_port
                        break
                    print(f"[train] Host failed MLX-CUDA preflight on {cand_id}; terminating and trying next...", flush=True)
                    terminate_pod(api_key, cand_id)
                except Exception as exc:
                    print(f"[train] Preflight error on {cand_id} ({exc}); terminating and trying next...", flush=True)
                    try:
                        terminate_pod(api_key, cand_id)
                    except Exception:
                        pass
            if pod_id:
                break
            print("[train] All GPU slots temporarily busy (eval pods finishing); retrying in 45s...", flush=True)
            time.sleep(45)
        if not pod_id:
            raise RuntimeError("No healthy MLX-CUDA GPU available on RunPod")

        max_secs = int(args.max_hours * 3600)
        skip_1a_flag = "1" if args.skip_1a else "0"
        remote_script = f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi

self_terminate() {{
  local ec=$?
  echo "$ec" > /workspace/train.rc
  echo "[pod] Training script exiting with code $ec. Uploading logs & self-terminating pod ${{RUNPOD_POD_ID:-unknown}}..."
  python3 -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    api = HfApi()
    lp = Path('/workspace/train.log')
    if lp.exists():
        api.upload_file(path_or_fileobj=str(lp), path_in_repo='v3_runs/train_pod_1b.log', repo_id='{args.hf_repo}')
except Exception as e:
    print('log upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation(\\$id: String!) {{ podTerminate(input: {{podId: \\$id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'v3-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[pod] Self-terminated pod', pid)
    except Exception as e:
        print('[pod] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

nvidia-smi
REPO_URL="https://x-access-token:${{GITHUB_TOKEN}}@github.com/jasontitus/loopedqwen.git"
rm -rf /workspace/loopedqwen
git clone --branch feat/v3-bugopt --single-branch "$REPO_URL" /workspace/loopedqwen
cd /workspace/loopedqwen
bash scripts/runpod_v3_setup.sh

echo "=== Downloading v3 dataset + GSM8K CoT retention from {args.hf_repo} ==="
python3 -c "
import json
from pathlib import Path
from huggingface_hub import hf_hub_download
for fname in ['sft_train_2k.jsonl', 'sft_train_4k.jsonl', 'manifest.json', 'gsm8k_train.parquet']:
    hf_hub_download(repo_id='{args.hf_repo}', filename=f'v3_data/{{fname}}', local_dir='data/v3_bugopt')
"
mv data/v3_bugopt/v3_data/* data/v3_bugopt/
if [ -f data/v3_bugopt/gsm8k_train.parquet ]; then
  cp data/v3_bugopt/gsm8k_train.parquet data/gsm8k_train.parquet
fi

# Curate Stage 1B 4k dataset from Stage 1A eval learnings:
# 1) Drop short synthetic <think> items (<550 chars) that compressed HumanEvalFix <think> length
# 2) Upsample unit-test-verified Qwen3.8 Direct coding traces 2x to close the remaining Direct gap
python3 -c "
import json
from pathlib import Path
src = Path('data/v3_bugopt/sft_train_4k.jsonl')
dst = Path('data/v3_bugopt/sft_train_4k_curated.jsonl')
kept = []
dropped_short_think = 0
for ln in src.read_text().splitlines():
    if not ln.strip():
        continue
    r = json.loads(ln)
    is_dir = bool(r.get('is_direct')) or not bool(r.get('reasoning'))
    if not is_dir and len(r.get('reasoning') or '') < 550:
        dropped_short_think += 1
        continue
    kept.append(ln)
    if r.get('bucket') == 'bucket3_direct_code':
        kept.append(ln)
dst.write_text('\\n'.join(kept) + '\\n')
print(f'[curate-1b] Kept {{len(kept)}} rows (dropped {{dropped_short_think}} short <think> templates)')
"

if [ "{skip_1a_flag}" = "1" ]; then
  echo "=== Skipping Phase 1A: downloading completed stage1a_2k/ckpt_{args.steps_1a} from {args.hf_repo} ==="
  mkdir -p runs/v3_bugopt/stage1a_2k
  python3 -c "
from huggingface_hub import hf_hub_download
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='{args.hf_repo}', filename='v3_runs/stage1a_2k/ckpt_{args.steps_1a}' + ext, local_dir='runs/v3_bugopt/stage1a_2k_dl')
"
  mv runs/v3_bugopt/stage1a_2k_dl/v3_runs/stage1a_2k/* runs/v3_bugopt/stage1a_2k/
else
  echo "================ PHASE 1A: seq_len=2048, {args.steps_1a} steps ================"
  python3 -u train_loop.py \\
    --model Qwen/Qwen3.8-27B \\
    --resume runs/v2_coder/ckpt_600.safetensors \\
    --mtp-weights runs/v2_coder/model-mtp.safetensors \\
    --code-data data/v3_bugopt/sft_train_2k.jsonl \\
    --ext-coding-frac 0.85 --drop-truncated --respect-item-thinking --kl-on-direct \\
    --n-coding 200 --n-per-latent-task 200 \\
    --steps {args.steps_1a} --grad-accum 2 --seq-len 2048 --delta-chunk-size 64 \\
    --lr 3e-5 --lora-lr 1e-5 \\
    --lam-kl 0.15 --lam-mtp 0.15 --lam-dflash 0.02 \\
    --thinking-mix 0.80 --ret-frac 0.25 --max-train-passes 4 \\
    --memory-limit-gb {args.memory_limit_gb} --ckpt-every 150 --auto-resume \\
    --post-ckpt-cmd "python3 scripts/sync_ckpt_hf.py {{ckpt}} {args.hf_repo} v3_runs/stage1a_2k" \\
    --out runs/v3_bugopt/stage1a_2k
fi

echo "================ PHASE 1B (Curated 4k + Eval-Tuned): seq_len=4096, {args.steps_1b} steps ================"
python3 -u train_loop.py \\
  --model Qwen/Qwen3.8-27B \\
  --resume runs/v3_bugopt/stage1a_2k/ckpt_{args.steps_1a}.safetensors \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --code-data data/v3_bugopt/sft_train_4k_curated.jsonl \\
  --ext-coding-frac 0.95 --drop-truncated --respect-item-thinking \\
  --kl-on-all --match-effort-to-len --t2-prob 0.65 \\
  --n-coding 100 --n-per-latent-task 100 \\
  --steps {args.steps_1b} --grad-accum 2 --seq-len 4096 --delta-chunk-size 128 \\
  --lr 2e-5 --lora-lr 7e-6 \\
  --lam-kl 0.20 --lam-mtp 0.15 --lam-dflash 0.02 \\
  --thinking-mix 0.80 --ret-frac 0.25 --max-train-passes 4 \\
  --memory-limit-gb {args.memory_limit_gb} --ckpt-every 200 --auto-resume \\
  --post-ckpt-cmd "python3 scripts/sync_ckpt_hf.py {{ckpt}} {args.hf_repo} v3_runs/stage1b_4k" \\
  --out runs/v3_bugopt/stage1b_4k

echo "================ STAGE 3: BF16 MTP Drafter Re-Calibration ({args.steps_mtp} steps) ================"
python3 -u train_drafter.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint runs/v3_bugopt/stage1b_4k/ckpt_{args.steps_1b}.safetensors \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --code-data data/v3_bugopt/sft_train_2k.jsonl \\
  --mode mtp --depth 2 --steps {args.steps_mtp} \\
  --out runs/v3_bugopt/drafter_stage1

python3 -c "
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
for p in Path('runs/v3_bugopt/drafter_stage1').glob('*'):
    if p.is_file():
        api.upload_file(path_or_fileobj=str(p), path_in_repo=f'v3_runs/drafter_stage1/{{p.name}}', repo_id='{args.hf_repo}')
print('Uploaded calibrated MTP drafter!')
"
echo "================ ALL V3 STAGE 1 + MTP COMPLETE ================"
"""

        wrapper = (
            f"cat <<'EOF_V3_TRAIN' > /workspace/run_train.sh\n{remote_script}\nEOF_V3_TRAIN\n"
            f"chmod +x /workspace/run_train.sh\n"
            f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_train.sh > /workspace/train.log 2>&1 < /dev/null &\n"
            f"sleep 2 && ps aux | grep run_train.sh | grep -v grep\n"
        )
        assert ssh_run(host, port, wrapper, timeout_s=60) == 0, "Failed to launch remote run_train.sh"
        print(
            f"[train] Detached training started on pod {pod_id} (dual kill-switch active, cap={args.max_hours}h). Polling every 60s...",
            flush=True,
        )

        deadline = t_start + max_secs + 180
        while time.time() < deadline:
            time.sleep(60)
            if not pod_is_alive(api_key, pod_id):
                print(f"[poll {(time.time()-t_start)/60:.1f}m] Pod {pod_id} already self-terminated cleanly!", flush=True)
                pod_id = None
                rc = 0
                break
            try:
                out = subprocess.check_output(
                    [
                        "ssh",
                        "-i", str(Path.home() / ".ssh/id_ed25519"),
                        "-p", str(port),
                        "-o", "StrictHostKeyChecking=no",
                        "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "ConnectTimeout=15",
                        f"root@{host}",
                        "if [ -f /workspace/train.rc ]; then echo DONE:$(cat /workspace/train.rc); fi; tail -n 5 /workspace/train.log 2>/dev/null || true",
                    ],
                    text=True,
                    timeout=30,
                )
            except Exception as exc:
                print(f"[poll {(time.time()-t_start)/60:.1f}m] Transient SSH error ({exc}); checking pod status...", flush=True)
                continue

            lines = [ln for ln in out.splitlines() if ln.strip()]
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
        # ALWAYS terminate pod BEFORE downloading HF artifacts so zero idle GPU billing occurs
        if pod_id and pod_is_alive(api_key, pod_id):
            try:
                terminate_pod(api_key, pod_id)
            except Exception as exc:
                print(f"[CRITICAL] Failed to terminate pod {pod_id}: {exc}", flush=True)

    # Pull all synced checkpoints & logs back to local runs/v3_bugopt AFTER pod termination
    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    print(f"[download] Syncing v3_runs/ from {args.hf_repo} -> {local_out} ...", flush=True)
    subprocess.call([
        sys.executable, "-c",
        f"from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='{args.hf_repo}', allow_patterns=['v3_runs/*'], local_dir='{local_out}')"
    ])
    sys.exit(rc)


if __name__ == "__main__":
    main()
