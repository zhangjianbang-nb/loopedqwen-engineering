#!/usr/bin/env python3
"""Run HumanEval+ Direct, HumanEval+ Think, and optional AIME 2024 (T=1,2,3)
evaluation for a v3 checkpoint on a RunPod 80GB GPU pod (either newly provisioned
or attached to an existing eval pod), copying JSONL results back locally and
unconditionally terminating the pod via dual pod-side + local kill-switches.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runpod_v3_smoke import (
    read_gh_token,
    read_hf_token,
    read_runpod_key,
    ssh_run,
    terminate_pod,
    wait_for_ssh,
)
from runpod_v3_train import create_train_pod, pod_is_alive


def scp_to(host: str, port: int, src: str, dst: str) -> int:
    return subprocess.call([
        "scp",
        "-4",
        "-i", str(Path.home() / ".ssh/id_ed25519"),
        "-P", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        src,
        f"root@{host}:{dst}",
    ])


def scp_from(host: str, port: int, src: str, dst: str) -> int:
    return subprocess.call([
        "scp",
        "-r",
        "-i", str(Path.home() / ".ssh/id_ed25519"),
        "-P", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        f"root@{host}:{src}",
        dst,
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--ckpt-hf-prefix", default="v3_runs/stage1a_2k")
    ap.add_argument("--ckpt-name", default="ckpt_600")
    ap.add_argument("--passes", default="1,2")
    ap.add_argument("--include-aime", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-mins", type=int, default=90)
    ap.add_argument("--local-out", default="runs/v3_bugopt/eval_stage1a_600")
    ap.add_argument("--attach-pod-id", default=None)
    ap.add_argument("--attach-host", default=None)
    ap.add_argument("--attach-port", type=int, default=0)
    args = ap.parse_args()

    api_key = read_runpod_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    candidates = [
        ("NVIDIA A100-SXM4-80GB", "COMMUNITY"),
        ("NVIDIA A100 80GB PCIe", "COMMUNITY"),
        ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
        ("NVIDIA A100-SXM4-80GB", "ALL"),
        ("NVIDIA H100 80GB HBM3", "ALL"),
    ]

    pod_id = args.attach_pod_id
    host = args.attach_host or ""
    port = int(args.attach_port or 0)
    rc = 1
    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    try:
        if not pod_id:
            for gpu_type, cloud_type in candidates:
                try:
                    cand_id = create_train_pod(
                        api_key,
                        gpu_type=gpu_type,
                        image="jasontitus/loopedqwen-v3:cu128",
                        cloud_type=cloud_type,
                        hf_token=hf_token,
                        gh_token=gh_token,
                        ssh_pub=ssh_pub,
                    )
                except RuntimeError as exc:
                    if "SUPPLY_CONSTRAINT" in str(exc):
                        print(f"[eval] Supply constraint on {gpu_type} ({cloud_type}), trying next...", flush=True)
                        continue
                    raise

                print(f"[eval] Probing MLX-CUDA on {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
                try:
                    cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=300)
                    ok = False
                    for _ in range(15):
                        if ssh_run(
                            cand_host,
                            cand_port,
                            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                            "python3 -c 'import mlx.core as mx; assert mx.cuda.is_available(); print(\"MLX_CUDA_OK\", mx.__version__)'",
                            timeout_s=45,
                        ) == 0:
                            ok = True
                            break
                        time.sleep(5)
                    if ok:
                        pod_id, host, port = cand_id, cand_host, cand_port
                        break
                    terminate_pod(api_key, cand_id)
                except Exception as exc:
                    print(f"[eval] Preflight failed on {cand_id}: {exc}", flush=True)
                    try:
                        terminate_pod(api_key, cand_id)
                    except Exception:
                        pass

            if not pod_id:
                raise RuntimeError("No healthy 80GB GPU available for eval")

            prep_cmd = """set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi
REPO_URL="https://x-access-token:${GITHUB_TOKEN}@github.com/jasontitus/loopedqwen.git"
rm -rf /workspace/loopedqwen
git clone --branch feat/v3-bugopt --single-branch "$REPO_URL" /workspace/loopedqwen
mkdir -p /workspace/loopedqwen/data/public_benchmarks /workspace/loopedqwen/runs/v3_bugopt/eval_ckpt /workspace/loopedqwen/runs/v3_bugopt/eval_out
"""
            assert ssh_run(host, port, prep_cmd, timeout_s=120) == 0
            assert scp_to(
                host,
                port,
                "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet",
                "/workspace/loopedqwen/data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet",
            ) == 0
            if args.include_aime and Path("/tmp/aime_2024.parquet").exists():
                assert scp_to(host, port, "/tmp/aime_2024.parquet", "/workspace/loopedqwen/data/aime.parquet") == 0
        else:
            print(f"[eval] Attached to existing eval pod {pod_id} ({host}:{port}); stopping any old eval_public_coding.py cleanly so JSONL resumes...", flush=True)
            ssh_run(host, port, "pkill -f eval_public_coding.py || true; sleep 2", timeout_s=30)

        aime_block = ""
        if args.include_aime:
            aime_block = f"""
echo "================ AIME 2024 (n=30, passes=1,2,3, 4k cap, medium) ================"
python3 -u scripts/eval_public_coding.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint runs/v3_bugopt/eval_ckpt/{args.ckpt_name}.safetensors \\
  --benchmarks aime --n-aime 30 --passes 1,2,3 \\
  --thinking --effort medium \\
  --batch-size {args.batch_size} --block-size 30 \\
  --out runs/v3_bugopt/eval_out/aime_2024
"""

        max_secs = args.max_mins * 60
        remote_script = f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi

self_terminate() {{
  local ec=$?
  echo "$ec" > /workspace/eval.rc
  echo "[eval-pod] Exiting ($ec). Uploading eval JSONLs to HF & self-terminating pod ${{RUNPOD_POD_ID:-unknown}}..."
  python3 -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    api = HfApi()
    for p in Path('/workspace/loopedqwen/runs/v3_bugopt/eval_out').rglob('*.jsonl'):
        rel = p.relative_to('/workspace/loopedqwen/runs/v3_bugopt/eval_out')
        api.upload_file(path_or_fileobj=str(p), path_in_repo=f'v3_runs/eval_{args.ckpt_name}/{{rel}}', repo_id='{args.hf_repo}')
    lp = Path('/workspace/eval.log')
    if lp.exists():
        api.upload_file(path_or_fileobj=str(lp), path_in_repo='v3_runs/eval_{args.ckpt_name}/eval_pod.log', repo_id='{args.hf_repo}')
except Exception as e:
    print('upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation($id: String!) {{ podTerminate(input: {{podId: $id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'v3-eval-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[eval-pod] Self-terminated pod', pid)
    except Exception as e:
        print('[eval-pod] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

cd /workspace/loopedqwen
if [ ! -f runs/v3_bugopt/eval_ckpt/{args.ckpt_name}.safetensors ]; then
  python3 -c "
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.8-27B')
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='{args.hf_repo}', filename='{args.ckpt_hf_prefix}/{args.ckpt_name}' + ext, local_dir='runs/v3_bugopt/eval_ckpt')
"
  mv runs/v3_bugopt/eval_ckpt/{args.ckpt_hf_prefix}/* runs/v3_bugopt/eval_ckpt/
fi

echo "================ HUMANEVAL+ DIRECT (n=164, passes={args.passes}) ================"
python3 -u scripts/eval_public_coding.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint runs/v3_bugopt/eval_ckpt/{args.ckpt_name}.safetensors \\
  --benchmarks humaneval_plus --passes {args.passes} \\
  --batch-size {args.batch_size} --block-size 32 \\
  --out runs/v3_bugopt/eval_out/he_direct

echo "================ HUMANEVAL+ THINK (n=164, passes={args.passes}, medium) ================"
python3 -u scripts/eval_public_coding.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint runs/v3_bugopt/eval_ckpt/{args.ckpt_name}.safetensors \\
  --benchmarks humaneval_plus --passes {args.passes} \\
  --thinking --effort medium \\
  --batch-size {args.batch_size} --block-size 32 \\
  --out runs/v3_bugopt/eval_out/he_think
{aime_block}
echo "================ ALL EVALS COMPLETE ================"
"""
        wrapper = (
            f"cat <<'EOF_V3_EVAL' > /workspace/run_eval.sh\n{remote_script}\nEOF_V3_EVAL\n"
            f"chmod +x /workspace/run_eval.sh\n"
            f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_eval.sh > /workspace/eval.log 2>&1 < /dev/null &\n"
            f"sleep 2 && ps aux | grep run_eval.sh | grep -v grep\n"
        )
        assert ssh_run(host, port, wrapper, timeout_s=60) == 0
        print(f"[eval] Detached eval suite started on pod {pod_id} (dual kill-switch, cap={args.max_mins}m). Polling every 60s...", flush=True)

        deadline = t0 + max_secs + 180
        while time.time() < deadline:
            time.sleep(60)
            if not pod_is_alive(api_key, pod_id):
                print(f"[eval-poll {(time.time()-t0)/60:.1f}m] Pod {pod_id} self-terminated cleanly!", flush=True)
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
                        "if [ -f /workspace/eval.rc ]; then echo DONE:$(cat /workspace/eval.rc); fi; tail -n 8 /workspace/eval.log 2>/dev/null || true",
                    ],
                    text=True,
                    timeout=30,
                )
            except Exception as exc:
                print(f"[eval-poll {(time.time()-t0)/60:.1f}m] Transient SSH error ({exc}); retrying...", flush=True)
                continue
            lines = [ln for ln in out.splitlines() if ln.strip()]
            done_rc = None
            for ln in lines:
                if ln.startswith("DONE:"):
                    done_rc = int(ln.split(":", 1)[1].strip())
            tail = " | ".join(ln for ln in lines if not ln.startswith("DONE:"))[-280:]
            print(f"[eval-poll {(time.time()-t0)/60:.1f}m] {tail}", flush=True)
            if done_rc is not None:
                rc = done_rc
                break
    finally:
        if pod_id and pod_is_alive(api_key, pod_id):
            try:
                terminate_pod(api_key, pod_id)
            except Exception as exc:
                print(f"[CRITICAL] Failed to terminate eval pod {pod_id}: {exc}", flush=True)

    # Pull all eval JSONLs & log from HF AFTER pod termination
    subprocess.call([
        sys.executable, "-c",
        f"from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='{args.hf_repo}', allow_patterns=['v3_runs/eval_{args.ckpt_name}/*'], local_dir='{local_out}')"
    ])
    sys.exit(rc)


if __name__ == "__main__":
    main()
