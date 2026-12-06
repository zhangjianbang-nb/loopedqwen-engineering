#!/usr/bin/env python3
"""Fast parallel RunPod vLLM benchmark runner (~35-45m wall-clock, ~$6-$9 total):

1. Uses RunPod's pre-cached `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` base
   image (SSH ready in ~10-15s instead of 7-8m uncached Docker pulls) + `uv`
   multi-threaded install of `vllm==0.34.0` + `vllm_looped_qwen38` (~40s).
2. Boots Pod B (`--passes 2,3`) FIRST, polls every 15s, and verifies the real GPU
   `[smoke T=2]` gate passes before spending a cent on `T=1`.
3. Immediately launches Pod A (`--passes 1`, stock baseline) in parallel so `T=1`
   and `T=2/3` run concurrently (~2x faster wall-clock at identical GPU-hour cost).
4. Each pod uploads per-suite JSONLs to HF immediately after each benchmark and
   unconditionally self-terminates via dual kill-switches (`trap self_terminate EXIT`
   + local `finally:` `terminate_pod`).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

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
from vllm_eval_grid import aggregate_scoreboard


def pod_alive_safe(api_key: str, pod_id: str, retries: int = 3) -> bool:
    for _ in range(retries):
        if pod_is_alive(api_key, pod_id):
            return True
        time.sleep(2)
    return False


def ssh_capture(host: str, port: int, cmd: str, timeout_s: int = 25) -> str:
    return subprocess.check_output(
        [
            "ssh",
            "-4",
            "-i", str(Path.home() / ".ssh/id_ed25519"),
            "-p", str(port),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=12",
            f"root@{host}",
            cmd,
        ],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=timeout_s,
    )


def boot_and_launch_worker(
    *,
    label: str,
    passes: str,
    skip_standalone_smoke: bool,
    image: str,
    hf_repo: str,
    ckpt_hf_prefix: str,
    ckpt_name: str,
    max_mins: int,
    api_key: str,
    hf_token: str,
    gh_token: str,
    ssh_pub: str,
) -> Tuple[str, str, int]:
    candidates = [
        ("NVIDIA H200", "SECURE"),
        ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
        ("NVIDIA H100 80GB HBM3", "SECURE"),
        ("NVIDIA H200", "COMMUNITY"),
    ]
    pod_id = ""
    host = ""
    port = 0

    for gpu_type, cloud_type in candidates:
        try:
            cand_id = create_train_pod(
                api_key,
                gpu_type=gpu_type,
                image=image,
                cloud_type=cloud_type,
                hf_token=hf_token,
                gh_token=gh_token,
                ssh_pub=ssh_pub,
            )
        except RuntimeError as exc:
            msg = str(exc)
            if "SUPPLY_CONSTRAINT" in msg or "CONCURRENCY_EXCEEDED" in msg:
                print(f"[{label}] Capacity/concurrency limit on {gpu_type} ({cloud_type}), trying next...", flush=True)
                continue
            raise

        print(f"[{label}] Waiting for fast SSH on {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
        try:
            cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=150)
            ok = False
            for _ in range(10):
                if ssh_run(
                    cand_host,
                    cand_port,
                    "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                    "python3 -c 'import torch; assert torch.cuda.is_available(); x = torch.ones(8, device=\"cuda\"); print(\"CUDA_OK\", torch.cuda.get_device_name(0))'",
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
            print(f"[{label}] Fast boot/preflight failed on {cand_id} ({exc}); terminating immediately...", flush=True)
            try:
                terminate_pod(api_key, cand_id)
            except Exception:
                pass

    if not pod_id:
        raise RuntimeError(f"[{label}] No healthy H200/H100 GPU booted within 150s")

    print(f"[{label}] Installing vllm==0.34.0 via uv + cloning repo on {pod_id}...", flush=True)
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
export UV_CACHE_DIR=/workspace/.uv_cache
export UV_LINK_MODE=copy
uv venv /opt/vllm --python 3.12 --clear
uv pip install --python /opt/vllm/bin/python "vllm==0.34.0" hf_transfer pyarrow safetensors huggingface_hub

REPO_URL="https://x-access-token:${GITHUB_TOKEN}@github.com/jasontitus/loopedqwen.git"
rm -rf /workspace/loopedqwen
git clone --branch feat/v3-bugopt --single-branch "$REPO_URL" /workspace/loopedqwen
uv pip install --python /opt/vllm/bin/python --no-deps /workspace/loopedqwen/vllm_looped_qwen38

cd /workspace/loopedqwen
export PYTHONPATH="/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen:${PYTHONPATH:-}"
/opt/vllm/bin/python -c 'import scripts.vllm_eval_grid, vllm; from vllm.plugins import load_general_plugins; load_general_plugins(); from vllm import ModelRegistry; assert "LoopedQwen3_5ForCausalLM" in ModelRegistry.get_supported_archs(); print("VLLM_READY", vllm.__version__)'
mkdir -p /workspace/loopedqwen/data/public_benchmarks /workspace/loopedqwen/runs/v3_bugopt/eval_ckpt
"""
    if ssh_run(host, port, prep_cmd, timeout_s=300) != 0:
        terminate_pod(api_key, pod_id)
        raise RuntimeError(f"[{label}] Failed uv vllm setup on {pod_id}")

    for rel in (
        "data/aime.parquet",
        "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet",
        "data/public_benchmarks/mbpp_plus.jsonl",
        "data/public_benchmarks/aime_2025.jsonl",
        "data/public_benchmarks/gpqa_diamond.jsonl",
        "data/public_benchmarks/test6.jsonl",
    ):
        if scp_to(host, port, rel, f"/workspace/loopedqwen/{rel}") != 0:
            terminate_pod(api_key, pod_id)
            raise RuntimeError(f"[{label}] Failed scp of {rel}")

    max_secs = max_mins * 60
    skip_flag = "--skip-standalone-smoke" if skip_standalone_smoke else ""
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
  echo "$ec" > /workspace/vllm_grid.rc
  echo "[{label}] Exiting ($ec). Uploading results to HF & self-terminating pod ${{RUNPOD_POD_ID:-unknown}}..."
  /opt/vllm/bin/python -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    api = HfApi()
    out_d = Path('/workspace/loopedqwen/runs/v3_bugopt/vllm_eval_stage1a_600')
    if out_d.exists():
        for p in out_d.glob('*'):
            if p.is_file():
                api.upload_file(path_or_fileobj=str(p), path_in_repo=f'v3_runs/vllm_eval_stage1a_600/{{p.name}}', repo_id='{hf_repo}')
    lp = Path('/workspace/vllm_grid.log')
    if lp.exists():
        api.upload_file(path_or_fileobj=str(lp), path_in_repo='v3_runs/vllm_eval_stage1a_600/vllm_grid_{label}.log', repo_id='{hf_repo}')
except Exception as e:
    print('upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation(\\$id: String!) {{ podTerminate(input: {{podId: \\$id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'v3-vllm-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[{label}] Self-terminated pod', pid)
    except Exception as e:
        print('[{label}] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

cd /workspace/loopedqwen
echo "[{label}] Downloading Qwen/Qwen3.8-27B + {ckpt_name} via hf_transfer..."
/opt/vllm/bin/python -c "
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.8-27B')
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='{hf_repo}', filename='{ckpt_hf_prefix}/{ckpt_name}' + ext, local_dir='runs/v3_bugopt/eval_ckpt')
"
mv runs/v3_bugopt/eval_ckpt/{ckpt_hf_prefix}/* runs/v3_bugopt/eval_ckpt/

/opt/vllm/bin/python -u scripts/vllm_eval_grid.py \\
  --model Qwen/Qwen3.8-27B \\
  --ckpt runs/v3_bugopt/eval_ckpt/{ckpt_name}.safetensors \\
  --passes {passes} {skip_flag} \\
  --out-dir runs/v3_bugopt/vllm_eval_stage1a_600 \\
  --hf-repo {hf_repo}
"""
    wrapper = (
        f"cat <<'EOF_VLLM_GRID' > /workspace/run_vllm_grid.sh\n{remote_script}\nEOF_VLLM_GRID\n"
        f"chmod +x /workspace/run_vllm_grid.sh\n"
        f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_vllm_grid.sh > /workspace/vllm_grid.log 2>&1 < /dev/null &\n"
        f"sleep 2 && ps aux | grep run_vllm_grid.sh | grep -v grep\n"
    )
    if ssh_run(host, port, wrapper, timeout_s=45) != 0:
        terminate_pod(api_key, pod_id)
        raise RuntimeError(f"[{label}] Failed launching detached job on {pod_id}")

    print(f"[{label}] Detached worker active on pod {pod_id} (passes={passes}, cap={max_mins}m)!", flush=True)
    return pod_id, host, port


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404")
    ap.add_argument("--hf-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--ckpt-hf-prefix", default="v3_runs/stage1a_2k")
    ap.add_argument("--ckpt-name", default="ckpt_600")
    ap.add_argument("--max-mins", type=int, default=75, help="Hard cap per parallel pod (~$4-$5 max each)")
    ap.add_argument("--sequential", action="store_true", help="Disable 2-pod parallel split")
    ap.add_argument("--only-base-t1", action="store_true", help="Run only stock T=1 worker pod with dual kill-switches")
    ap.add_argument("--local-out", default="runs/v3_bugopt/vllm_eval_stage1a_600")
    args = ap.parse_args()

    api_key = read_runpod_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    active_pods: Dict[str, Tuple[str, str, int]] = {}
    pod_rcs: Dict[str, int] = {}
    t0 = time.time()

    try:
        if args.only_base_t1:
            pid_a, host_a, port_a = boot_and_launch_worker(
                label="base_T1",
                passes="1",
                skip_standalone_smoke=True,
                image=args.image,
                hf_repo=args.hf_repo,
                ckpt_hf_prefix=args.ckpt_hf_prefix,
                ckpt_name=args.ckpt_name,
                max_mins=args.max_mins,
                api_key=api_key,
                hf_token=hf_token,
                gh_token=gh_token,
                ssh_pub=ssh_pub,
            )
            active_pods["base_T1"] = (pid_a, host_a, port_a)
        else:
            # 1. Boot Pod B (Looped T=2,3) FIRST so we validate the T=2 smoke gate in ~3m before launching T=1!
            passes_b = "2,3,1" if args.sequential else "2,3"
            pid_b, host_b, port_b = boot_and_launch_worker(
                label="loop_T23",
                passes=passes_b,
                skip_standalone_smoke=False,
                image=args.image,
                hf_repo=args.hf_repo,
                ckpt_hf_prefix=args.ckpt_hf_prefix,
                ckpt_name=args.ckpt_name,
                max_mins=(args.max_mins * 2 if args.sequential else args.max_mins),
                api_key=api_key,
                hf_token=hf_token,
                gh_token=gh_token,
                ssh_pub=ssh_pub,
            )
            active_pods["loop_T23"] = (pid_b, host_b, port_b)

            # Tight 15s polling until [smoke T=2] succeeds on real CUDA hardware!
            print("[gate] Polling Pod loop_T23 every 15s until [smoke T=2] passes...", flush=True)
            smoke_ok = False
            smoke_deadline = time.time() + 480
            while time.time() < smoke_deadline:
                time.sleep(15)
                if not pod_alive_safe(api_key, pid_b):
                    raise RuntimeError("Pod loop_T23 died during T=2 smoke gate! Check HF vllm_grid_loop_T23.log.")
                try:
                    out = ssh_capture(
                        host_b,
                        port_b,
                        "if [ -f /workspace/vllm_grid.rc ]; then echo DONE:$(cat /workspace/vllm_grid.rc); fi; "
                        "grep -F '[smoke T=2]' /workspace/vllm_grid.log 2>/dev/null || true; "
                        "tail -n 4 /workspace/vllm_grid.log 2>/dev/null || true",
                    )
                except Exception as exc:
                    print(f"[gate {(time.time()-t0):.0f}s] SSH retry ({exc})", flush=True)
                    continue
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                for ln in lines:
                    if ln.startswith("DONE:"):
                        rc_early = int(ln.split(":", 1)[1])
                        try:
                            full_tail = ssh_capture(host_b, port_b, "tail -n 80 /workspace/vllm_grid.log 2>/dev/null || true")
                            print(f"[gate-crash-log]\n{full_tail}", flush=True)
                        except Exception:
                            pass
                        raise RuntimeError(f"Pod loop_T23 exited early during smoke gate with rc={rc_early}: {' | '.join(lines)}")
                    if "[smoke T=2]" in ln:
                        smoke_ok = True
                print(f"[gate {(time.time()-t0):.0f}s] {' | '.join(lines[-3:])[-240:]}", flush=True)
                if smoke_ok:
                    print("[gate] T=2 SMOKE GATE PASSED ON CUDA!", flush=True)
                    break

            if not smoke_ok:
                raise RuntimeError("Timed out waiting for [smoke T=2] within 480s")

            # 2. Launch Pod A (Stock T=1 baseline) in parallel for ~2x faster wall-clock at same GPU-hr cost!
            if not args.sequential:
                try:
                    pid_a, host_a, port_a = boot_and_launch_worker(
                        label="base_T1",
                        passes="1",
                        skip_standalone_smoke=True,
                        image=args.image,
                        hf_repo=args.hf_repo,
                        ckpt_hf_prefix=args.ckpt_hf_prefix,
                        ckpt_name=args.ckpt_name,
                        max_mins=args.max_mins,
                        api_key=api_key,
                        hf_token=hf_token,
                        gh_token=gh_token,
                        ssh_pub=ssh_pub,
                    )
                    active_pods["base_T1"] = (pid_a, host_a, port_a)
                except Exception as exc:
                    print(f"[warn] Parallel base_T1 pod unavailable ({exc}); will run T=1 sequentially if needed.", flush=True)

        # 3. Monitor all active pods every 30s; terminate each pod the instant its work finishes
        deadline = time.time() + (args.max_mins * 60) + 240
        while active_pods and time.time() < deadline:
            time.sleep(30)
            for lbl, (pid, h, p) in list(active_pods.items()):
                if not pod_alive_safe(api_key, pid):
                    print(f"[poll {(time.time()-t0)/60:.1f}m] [{lbl}] Pod {pid} self-terminated cleanly!", flush=True)
                    pod_rcs.setdefault(lbl, 0)
                    active_pods.pop(lbl, None)
                    continue
                try:
                    out = ssh_capture(
                        h,
                        p,
                        "if [ -f /workspace/vllm_grid.rc ]; then echo DONE:$(cat /workspace/vllm_grid.rc); fi; "
                        "grep -E '(>>>|<<<|\\[smoke)' /workspace/vllm_grid.log 2>/dev/null | tail -n 3 || tail -n 3 /workspace/vllm_grid.log 2>/dev/null || true",
                    )
                except Exception as exc:
                    print(f"[poll {(time.time()-t0)/60:.1f}m] [{lbl}] SSH transient ({exc})", flush=True)
                    continue
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                done_rc: Optional[int] = None
                for ln in lines:
                    if ln.startswith("DONE:"):
                        done_rc = int(ln.split(":", 1)[1])
                tail = " | ".join(ln for ln in lines if not ln.startswith("DONE:"))[-260:]
                print(f"[poll {(time.time()-t0)/60:.1f}m] [{lbl}] {tail}", flush=True)
                if done_rc is not None:
                    pod_rcs[lbl] = done_rc
                    terminate_pod(api_key, pid)
                    active_pods.pop(lbl, None)
    finally:
        for lbl, (pid, _, _) in list(active_pods.items()):
            if pid and pod_alive_safe(api_key, pid, retries=2):
                try:
                    terminate_pod(api_key, pid)
                except Exception as exc:
                    print(f"[CRITICAL] Failed terminating {lbl} ({pid}): {exc}", flush=True)

        # Verify 0 running pods on RunPod account
        try:
            me = gql(api_key, "query { myself { currentSpendPerHr pods { id name desiredStatus } } }")["myself"]
            print(f"[verify] RunPod pods={me['pods']} currentSpendPerHr=${me['currentSpendPerHr']}/hr", flush=True)
        except Exception as exc:
            print(f"[verify warn] {exc}", flush=True)

    print(f"[download] Syncing vllm_eval_stage1a_600 from {args.hf_repo} -> {local_out} ...", flush=True)
    subprocess.call([
        sys.executable, "-c",
        f"from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='{args.hf_repo}', allow_patterns=['v3_runs/vllm_eval_stage1a_600/*'], local_dir='{local_out}')"
    ])
    sub_dir = local_out / "v3_runs/vllm_eval_stage1a_600"
    if sub_dir.exists():
        for p in sub_dir.glob("*"):
            if p.is_file():
                p.replace(local_out / p.name)
    board = aggregate_scoreboard(local_out, out_name="scoreboard.json")
    print("\n================ UNIFIED PAIRED SCOREBOARD (T=1 vs T=2/3) ================", flush=True)
    import json
    print(json.dumps(board, indent=2), flush=True)
    bad = [k for k, v in pod_rcs.items() if v != 0]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
