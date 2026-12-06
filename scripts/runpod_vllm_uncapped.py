#!/usr/bin/env python3
"""RunPod H200 (141 GB) runner for 64k / 80k (`81,920`-token) uncapped vLLM evaluations.

Supports both:
  1. `--mode stage1a-completion` (~25-35 min on 1x H200, ~$2.00-$3.00):
     Completes all 24k-capped items on AIME 2025, LiveCodeBench v6, and GPQA Diamond
     plus full AIME 2024 under official Qwen3.8 Thinking settings (`80k` cap, reporting
     exact `24k`, `64k`, and `80k` pass@1) + fixed HumanEval+ helper scope.
  2. `--mode full-external`:
     End-of-v3 full un-subsampled comparison of Stock `Qwen/Qwen3.8-27B` (`T=1` unmodified)
     vs Final v3 Adapter at `T=2` and `T=3` with parallel pod support (`--passes`).

Enforces dual kill-switches (`trap self_terminate EXIT` inside the pod + local `finally:`
`terminate_pod` + RunPod GraphQL verification).
"""
from __future__ import annotations

import argparse
import json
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
from runpod_v3_train import create_train_pod
from runpod_vllm_grid import pod_alive_safe, ssh_capture
from vllm_eval_uncapped import aggregate_uncapped_scoreboard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404")
    ap.add_argument("--hf-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--ckpt-hf-prefix", default="v3_runs/stage1a_2k")
    ap.add_argument("--ckpt-name", default="ckpt_600")
    ap.add_argument("--mode", choices=["stage1a-completion", "full-external", "gate0-deep", "loopcd-sweep", "v31-verify"], default="stage1a-completion")
    ap.add_argument("--passes", default="2,3,1")
    ap.add_argument("--cd-specs", default="", help="Optional LoopCD specs 'TAG:T:OMEGA:REF:RMS'")
    ap.add_argument("--cap-tokens", type=int, default=81920)
    ap.add_argument("--aime-trials", type=int, default=1)
    ap.add_argument("--clamp-pass-idx", default="", help="Optional VLLM_LOOPED_CLAMP_PASS_IDX (e.g. '2' for T=5,6 Gate 0)")
    ap.add_argument("--max-mins", type=int, default=70)
    ap.add_argument("--hf-out-prefix", default="v3_runs/vllm_eval_stage1a_80k")
    ap.add_argument("--local-out", default="runs/v3_bugopt/vllm_eval_stage1a_80k")
    ap.add_argument("--prev-dir", default="runs/v3_bugopt/vllm_eval_stage1a_600")
    ap.add_argument("--label", default="uncapped_80k")
    args = ap.parse_args()

    api_key = read_runpod_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)

    # Strictly 141-143 GB H200 NVL / H200 with CUDA 13 (>=580) drivers & fast PyPI egress
    candidates = [
        ("NVIDIA H200 NVL", "SECURE"),
        ("NVIDIA H200 NVL", "COMMUNITY"),
        ("NVIDIA H200", "COMMUNITY"),
        ("NVIDIA H200", "SECURE"),
    ]

    pod_id = ""
    host = ""
    port = 0
    t0 = time.time()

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
                        print(f"[{args.label}] {gpu_type} ({cloud_type}) unavailable, trying next...", flush=True)
                        continue
                    raise

                print(f"[{args.label}] Waiting for fast SSH on {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
                try:
                    cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=150)
                    if cand_host.startswith("213.181."):
                        print(f"[{args.label}] Skipping throttled subnet {cand_host} on {cand_id}; terminating...", flush=True)
                        terminate_pod(api_key, cand_id)
                        continue
                    ok = False
                    for _ in range(10):
                        if ssh_run(
                            cand_host,
                            cand_port,
                            "curl -fsSL --max-time 6 -o /dev/null https://pypi.org/simple/vllm/ && "
                            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                            "python3 -c 'import subprocess, torch; drv=subprocess.check_output([\"nvidia-smi\",\"--query-gpu=driver_version\",\"--format=csv,noheader\"],text=True).strip(); "
                            "assert int(drv.split(\".\")[0]) >= 580, f\"Driver {drv} < 580 (CUDA 13 required for vllm 0.34)\"; "
                            "assert torch.cuda.is_available(); x = torch.ones(8, device=\"cuda\"); print(\"CUDA_OK\", drv, torch.cuda.get_device_name(0))'",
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
                    print(f"[{args.label}] Preflight failed on {cand_id} ({exc}); terminating...", flush=True)
                    try:
                        terminate_pod(api_key, cand_id)
                    except Exception:
                        pass
            if pod_id:
                break
            print(f"[{args.label}] HBM3/H200 slot busy (waiting 30s for active H200 to finish)...", flush=True)
            time.sleep(30)

        if not pod_id:
            raise RuntimeError(f"[{args.label}] No healthy GPU pod booted within 150s")

        print(f"[{args.label}] Installing vllm==0.34.0 via uv + cloning repo on {pod_id}...", flush=True)
        prep_cmd = """set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export UV_CACHE_DIR=/tmp/.uv_cache
export UV_CONCURRENT_DOWNLOADS=10
export UV_HTTP_TIMEOUT=90
uv venv /opt/vllm --python 3.12 --clear
uv pip install --python /opt/vllm/bin/python "vllm==0.34.0" hf_transfer pyarrow safetensors huggingface_hub || uv pip install --python /opt/vllm/bin/python "vllm==0.34.0" hf_transfer pyarrow safetensors huggingface_hub

REPO_URL="https://x-access-token:${GITHUB_TOKEN}@github.com/jasontitus/loopedqwen.git"
rm -rf /workspace/loopedqwen
git clone --branch feat/v3-bugopt --single-branch "$REPO_URL" /workspace/loopedqwen
uv pip install --python /opt/vllm/bin/python --no-deps -e /workspace/loopedqwen/vllm_looped_qwen38

mkdir -p /workspace/loopedqwen/data/public_benchmarks /workspace/loopedqwen/runs/v3_bugopt/eval_ckpt /workspace/loopedqwen/runs/v3_bugopt/vllm_eval_stage1a_600
"""
        if ssh_run(host, port, prep_cmd, timeout_s=300) != 0:
            raise RuntimeError(f"[{args.label}] Failed uv vllm setup on {pod_id}")

        # Upload updated scripts + plugin + benchmark data so editable install picks up local edits immediately
        files_to_scp = [
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/worker_ext.py",
            "scripts/eval_public_coding.py",
            "scripts/vllm_eval_uncapped.py",
            "scripts/vllm_verify_v31.py",
            "data/aime.parquet",
            "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet",
            "data/public_benchmarks/mbpp_plus.jsonl",
            "data/public_benchmarks/aime_2025.jsonl",
            "data/public_benchmarks/gpqa_diamond.jsonl",
            "data/public_benchmarks/test6.jsonl",
        ]
        for rel in files_to_scp:
            if scp_to(host, port, rel, f"/workspace/loopedqwen/{rel}") != 0:
                raise RuntimeError(f"[{args.label}] Failed scp of {rel}")

        prev_remote = "/workspace/loopedqwen/runs/v3_bugopt/prev_eval"
        prev_p = Path(args.prev_dir)
        if prev_p.exists():
            ssh_run(host, port, f"mkdir -p {prev_remote}", timeout_s=20)
            for jf in sorted(prev_p.glob("*_T*.jsonl")):
                scp_to(host, port, str(jf), f"{prev_remote}/{jf.name}")

        if local_out.exists():
            ssh_run(host, port, f"mkdir -p /workspace/loopedqwen/{args.local_out}", timeout_s=20)
            t_json = local_out / "tournament_v31.json"
            if t_json.exists():
                scp_to(host, port, str(t_json), f"/workspace/loopedqwen/{args.local_out}/tournament_v31.json")
            for jf in sorted(local_out.glob("*.jsonl")):
                if args.mode == "v31-verify" and (
                    jf.name.endswith("_T1.jsonl")
                    or "_v3_T" in jf.name
                    or "_ckpt_" in jf.name
                    or "_v31_T2" in jf.name
                ):
                    continue
                scp_to(host, port, str(jf), f"/workspace/loopedqwen/{args.local_out}/{jf.name}")

        max_secs = args.max_mins * 60
        clamp_arg = f"--clamp-pass-idx {args.clamp_pass_idx}" if args.clamp_pass_idx else ""
        cd_arg = f"--cd-specs {args.cd_specs}" if args.cd_specs else ""
        if args.mode == "v31-verify":
            dl_and_run_block = f"""echo "[{args.label}] Downloading Qwen/Qwen3.8-27B + winning v3.1 ckpt_200 via hf_transfer..."
mkdir -p runs/v31_recovery
/opt/vllm/bin/python -c "
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.8-27B')
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='{args.hf_repo}', filename=f'v31_recovery/ckpt_200{{ext}}', local_dir='runs/v3_bugopt/eval_ckpt')
"
mv runs/v3_bugopt/eval_ckpt/v31_recovery/* runs/v31_recovery/

/opt/vllm/bin/python -u scripts/vllm_verify_v31.py \\
  --model Qwen/Qwen3.8-27B \\
  --ckpt-dir runs/v31_recovery \\
  --out-dir {args.local_out} \\
  --hf-repo {args.hf_repo} \\
  --hf-out-prefix {args.hf_out_prefix}"""
        else:
            dl_and_run_block = f"""echo "[{args.label}] Downloading Qwen/Qwen3.8-27B + {args.ckpt_name} via hf_transfer..."
/opt/vllm/bin/python -c "
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.8-27B')
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='{args.hf_repo}', filename='{args.ckpt_hf_prefix}/{args.ckpt_name}' + ext, local_dir='runs/v3_bugopt/eval_ckpt')
"
mv runs/v3_bugopt/eval_ckpt/{args.ckpt_hf_prefix}/* runs/v3_bugopt/eval_ckpt/

/opt/vllm/bin/python -u scripts/vllm_eval_uncapped.py \\
  --model Qwen/Qwen3.8-27B \\
  --ckpt runs/v3_bugopt/eval_ckpt/{args.ckpt_name}.safetensors \\
  --mode {args.mode} \\
  --passes {args.passes} {cd_arg} \\
  --cap-tokens {args.cap_tokens} \\
  --aime-trials {args.aime_trials} \\
  --out-dir {args.local_out} \\
  --prev-dir {prev_remote} {clamp_arg} \\
  --hf-repo {args.hf_repo} \\
  --hf-out-prefix {args.hf_out_prefix}"""

        remote_script = f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME=/workspace/.cache/huggingface
export PYTHONPATH="/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen:${{PYTHONPATH:-}}"
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi

self_terminate() {{
  local ec=$?
  echo "$ec" > /workspace/vllm_uncapped.rc
  echo "[{args.label}] Exiting ($ec). Uploading results to HF & self-terminating pod ${{RUNPOD_POD_ID:-unknown}}..."
  /opt/vllm/bin/python -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    api = HfApi()
    out_d = Path('/workspace/loopedqwen/{args.local_out}')
    if out_d.exists():
        for p in out_d.glob('*'):
            if p.is_file():
                api.upload_file(path_or_fileobj=str(p), path_in_repo=f'{args.hf_out_prefix}/{{p.name}}', repo_id='{args.hf_repo}')
    lp = Path('/workspace/vllm_uncapped.log')
    if lp.exists():
        api.upload_file(path_or_fileobj=str(lp), path_in_repo='{args.hf_out_prefix}/vllm_{args.label}.log', repo_id='{args.hf_repo}')
except Exception as e:
    print('upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation(\\$id: String!) {{ podTerminate(input: {{podId: \\$id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'v3-vllm-uncapped-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[{args.label}] Self-terminated pod', pid)
    except Exception as e:
        print('[{args.label}] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

cd /workspace/loopedqwen
{dl_and_run_block}
"""
        wrapper = (
            f"cat <<'EOF_UNCAPPED' > /workspace/run_vllm_uncapped.sh\n{remote_script}\nEOF_UNCAPPED\n"
            f"chmod +x /workspace/run_vllm_uncapped.sh\n"
            f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_vllm_uncapped.sh > /workspace/vllm_uncapped.log 2>&1 < /dev/null &\n"
            f"sleep 2 && ps aux | grep run_vllm_uncapped.sh | grep -v grep\n"
        )
        if ssh_run(host, port, wrapper, timeout_s=45) != 0:
            raise RuntimeError(f"[{args.label}] Failed launching detached job on {pod_id}")

        print(f"[{args.label}] Detached 80k worker active on pod {pod_id} (passes={args.passes}, cap={args.max_mins}m)!", flush=True)

        deadline = time.time() + max_secs + 240
        rc_final = 0
        while time.time() < deadline:
            time.sleep(30)
            if not pod_alive_safe(api_key, pod_id):
                print(f"[poll {(time.time()-t0)/60:.1f}m] [{args.label}] Pod {pod_id} self-terminated cleanly!", flush=True)
                break
            try:
                out = ssh_capture(
                    host,
                    port,
                    "if [ -f /workspace/vllm_uncapped.rc ]; then echo DONE:$(cat /workspace/vllm_uncapped.rc); fi; "
                    "grep -E '(>>>|<<<|\\[RESULT|\\[TOURNAMENT|\\[queue|\\[smoke|\\[stream|\\[LoopCD)' /workspace/vllm_uncapped.log 2>/dev/null | tail -n 4 || tail -n 4 /workspace/vllm_uncapped.log 2>/dev/null || true",
                )
            except Exception as exc:
                print(f"[poll {(time.time()-t0)/60:.1f}m] [{args.label}] SSH transient ({exc})", flush=True)
                continue
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            done_rc = None
            for ln in lines:
                if ln.startswith("DONE:"):
                    done_rc = int(ln.split(":", 1)[1])
            tail = " | ".join(ln for ln in lines if not ln.startswith("DONE:"))[-280:]
            print(f"[poll {(time.time()-t0)/60:.1f}m] [{args.label}] {tail}", flush=True)
            if done_rc is not None:
                rc_final = done_rc
                terminate_pod(api_key, pod_id)
                pod_id = ""
                break
    finally:
        if pod_id and pod_alive_safe(api_key, pod_id, retries=2):
            try:
                terminate_pod(api_key, pod_id)
            except Exception as exc:
                print(f"[CRITICAL] Failed terminating {pod_id}: {exc}", flush=True)

    print(f"[download] Syncing {args.hf_out_prefix} from {args.hf_repo} -> {local_out} ...", flush=True)
    subprocess.call([
        sys.executable, "-c",
        f"from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='{args.hf_repo}', allow_patterns=['{args.hf_out_prefix}/*'], local_dir='{local_out}')"
    ])
    sub_dir = local_out / args.hf_out_prefix
    if sub_dir.exists():
        for p in sub_dir.glob("*"):
            if p.is_file():
                p.replace(local_out / p.name)
    board = aggregate_uncapped_scoreboard(local_out)
    print(json.dumps(board, indent=2), flush=True)
    sys.exit(0 if rc_final == 0 else 1)


if __name__ == "__main__":
    main()
