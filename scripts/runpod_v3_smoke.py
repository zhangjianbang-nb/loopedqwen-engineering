#!/usr/bin/env python3
"""Launch a RunPod 1x H100 SXM pod using jasontitus/loopedqwen-v3:cu128,
run the 2k + worst-case 4k T=4 smoke tests, and unconditionally terminate
the pod in a finally block so it can never be left billing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def read_runpod_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"].strip()
    for p in (Path(".env"),):
        if p.exists():
            m = re.search(r"^\s*RUNPOD_API_KEY\s*=\s*(.+?)\s*$", p.read_text(), re.M)
            if m:
                return m.group(1).strip().strip("\"'")
    raise RuntimeError("RUNPOD_API_KEY not found")


def read_hf_token() -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    p = Path.home() / ".cache/huggingface/token"
    if p.exists():
        return p.read_text().strip()
    return ""


def read_gh_token() -> str:
    if os.environ.get("GITHUB_TOKEN"):
        return os.environ["GITHUB_TOKEN"].strip()
    try:
        out = subprocess.check_output(["gh", "auth", "token"], text=True, timeout=10).strip()
        return out
    except Exception:
        return ""


def gql(api_key: str, query: str, variables: dict | None = None) -> dict:
    payload = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            out = subprocess.check_output(
                [
                    "curl", "-4", "-sS", "-X", "POST",
                    f"https://api.runpod.io/graphql?api_key={api_key}",
                    "-H", "Content-Type: application/json",
                    "-A", "loopedqwen-v3-smoke",
                    "-d", json.dumps(payload),
                ],
                text=True,
                timeout=30,
            )
            data = json.loads(out)
            if "errors" in data:
                raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
            return data["data"]
        except RuntimeError:
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"RunPod GraphQL unreachable after 5 IPv4 retries: {last_err}")


def create_pod(api_key: str, *, gpu_type: str, image: str, cloud_type: str, hf_token: str, gh_token: str, ssh_pub: str) -> str:
    env = [
        {"key": "PUBLIC_KEY", "value": ssh_pub},
        {"key": "HF_HUB_ENABLE_HF_TRANSFER", "value": "1"},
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
            "volumeInGb": 120,
            "containerDiskInGb": 30,
            "minVcpuCount": 4,
            "minMemoryInGb": 32,
            "gpuTypeId": gpu_type,
            "name": "loopedqwen-v3-smoke",
            "imageName": image,
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "env": env,
        }
    }
    res = gql(api_key, mutation, variables)["podFindAndDeployOnDemand"]
    print(f"[runpod] Created pod {res['id']} ({res['name']}) image={res['imageName']}", flush=True)
    return res["id"]


def wait_for_ssh(api_key: str, pod_id: str, timeout_s: int = 300) -> tuple[str, int]:
    q = """
    query($id: String!) {
      pod(input: {podId: $id}) {
        id desiredStatus
        runtime {
          uptimeInSeconds
          ports { ip isIpPublic privatePort publicPort type }
        }
      }
    }
    """
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        pod = gql(api_key, q, {"id": pod_id})["pod"]
        rt = pod.get("runtime") if pod else None
        if rt and rt.get("ports"):
            for p in rt["ports"]:
                if p.get("privatePort") == 22 and p.get("isIpPublic") and p.get("ip") and p.get("publicPort"):
                    host, port = p["ip"], int(p["publicPort"])
                    print(f"[runpod] Pod SSH endpoint ready: {host}:{port} (uptime={rt.get('uptimeInSeconds')}s)", flush=True)
                    return host, port
        print(f"[runpod] Waiting for pod {pod_id} SSH... ({int(time.time()-t0)}s)", flush=True)
        time.sleep(5)
    raise TimeoutError(f"Pod {pod_id} did not expose SSH within {timeout_s}s")


def terminate_pod(api_key: str, pod_id: str) -> None:
    print(f"[runpod] Terminating pod {pod_id}...", flush=True)
    try:
        gql(api_key, "mutation($id: String!) { podTerminate(input: {podId: $id}) }", {"id": pod_id})
        print(f"[runpod] Terminated pod {pod_id}.", flush=True)
    except RuntimeError as exc:
        if "POD_NOT_FOUND" in str(exc) or "not found" in str(exc).lower():
            print(f"[runpod] Pod {pod_id} already self-terminated.", flush=True)
            return
        raise


def ssh_run(host: str, port: int, cmd: str, timeout_s: int = 900) -> int:
    ssh_cmd = [
        "ssh",
        "-4",
        "-i", str(Path.home() / ".ssh/id_ed25519"),
        "-p", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        f"root@{host}",
        cmd,
    ]
    return subprocess.call(ssh_cmd, timeout=timeout_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="NVIDIA H100 80GB HBM3")
    ap.add_argument("--cloud", default="COMMUNITY", choices=["COMMUNITY", "SECURE", "ALL"])
    ap.add_argument("--image", default="jasontitus/loopedqwen-v3:cu128")
    ap.add_argument("--memory-limit-gb", type=float, default=76.0)
    args = ap.parse_args()

    api_key = read_runpod_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    candidates = [(args.gpu, args.cloud)]
    if args.gpu == "NVIDIA H100 80GB HBM3" and args.cloud == "COMMUNITY":
        candidates.extend([("NVIDIA H200", "COMMUNITY"), ("NVIDIA H100 80GB HBM3", "ALL")])

    pod_id = None
    t_start = time.time()
    try:
        for gpu_type, cloud_type in candidates:
            try:
                pod_id = create_pod(
                    api_key,
                    gpu_type=gpu_type,
                    image=args.image,
                    cloud_type=cloud_type,
                    hf_token=hf_token,
                    gh_token=gh_token,
                    ssh_pub=ssh_pub,
                )
                break
            except RuntimeError as exc:
                if "SUPPLY_CONSTRAINT" in str(exc):
                    print(f"[runpod] Supply constraint on {gpu_type} ({cloud_type}), trying next candidate...", flush=True)
                    continue
                raise
        if not pod_id:
            raise RuntimeError("No candidate GPU available on RunPod")
        host, port = wait_for_ssh(api_key, pod_id, timeout_s=300)

        # Wait a few seconds for sshd inside container to accept connections
        for attempt in range(12):
            if ssh_run(host, port, "echo SSH_OK && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", timeout_s=30) == 0:
                break
            print(f"[ssh] Retry {attempt+1}/12...", flush=True)
            time.sleep(5)
        else:
            raise RuntimeError("Could not connect via SSH after 12 attempts")

        remote_script = f"""set -euo pipefail
nvidia-smi
# Load RunPod container env vars (sshd non-interactive sessions often skip /etc/environment)
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
if [ -z "${{GITHUB_TOKEN:-}}" ] && [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN)=' | sed 's/^/export /')" || true
fi
if [ -n "${{GITHUB_TOKEN:-}}" ]; then
  REPO_URL="https://x-access-token:${{GITHUB_TOKEN}}@github.com/jasontitus/loopedqwen.git"
else
  REPO_URL="https://github.com/jasontitus/loopedqwen.git"
fi
git clone --branch feat/v3-bugopt --single-branch "$REPO_URL" /workspace/loopedqwen
cd /workspace/loopedqwen
bash scripts/runpod_v3_setup.sh

echo "================ SMOKE TEST A: seq_len=2048, T=2, 2 steps ================"
python3 -u train_loop.py \
  --model Qwen/Qwen3.8-27B \
  --resume runs/v2_coder/ckpt_600.safetensors \
  --mtp-weights runs/v2_coder/model-mtp.safetensors \
  --steps 2 --grad-accum 1 --seq-len 2048 --delta-chunk-size 64 \
  --force-passes 2 --kl-on-direct --ret-frac 0.0 \
  --memory-limit-gb {args.memory_limit_gb} --out runs/v3_bugopt/smoke_2k

echo "================ SMOKE TEST B: WORST-CASE seq_len=4096, T=4, 2 steps ================"
python3 -u train_loop.py \
  --model Qwen/Qwen3.8-27B \
  --resume runs/v2_coder/ckpt_600.safetensors \
  --mtp-weights runs/v2_coder/model-mtp.safetensors \
  --steps 2 --grad-accum 1 --seq-len 4096 --delta-chunk-size 128 \
  --force-passes 4 --kl-on-direct --ret-frac 0.5 \
  --memory-limit-gb {args.memory_limit_gb} --out runs/v3_bugopt/smoke_4k_T4

echo "================ ALL SMOKE TESTS PASSED ================"
"""
        rc = ssh_run(host, port, remote_script, timeout_s=900)
        print(f"[smoke] Remote script exited with code {rc} after {time.time() - t_start:.1f}s", flush=True)
        sys.exit(rc)
    finally:
        if pod_id:
            try:
                terminate_pod(api_key, pod_id)
            except Exception as exc:
                print(f"[CRITICAL] Failed to terminate pod {pod_id}: {exc}", flush=True)


if __name__ == "__main__":
    main()
