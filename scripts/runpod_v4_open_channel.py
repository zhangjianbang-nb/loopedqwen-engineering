#!/usr/bin/env python3
"""Autonomous Single-Pod H200 RunPod Pipeline for Looped Qwen3.8-27B v4 ("Wide-Open Channel").

Executes end-to-end on a single 1x NVIDIA H200 (141 GB) pod (`jasontitus/loopedqwen-v3:cu128`
for MLX-CUDA training + isolated `/opt/vllm` `vllm==0.34.0` for rollout & 6-arm evaluation),
under a strict hard wall-clock & dollar budget (`<= $24`, dual pod self-termination kill-switches):

  * Stage 0 (Pod Preflight + Unit Parity Gate):
      Verifies CUDA >= 580 driver, `mlx.cuda.is_available()`, `vllm==0.34.0`, and runs
      `tests/test_v4_open_channel_parity.py` on GPU before training begins.
  * Stage 1 (`v4` Wide-Open-Channel Two-Phase SFT):
      - Phase A (`150` steps, `--freeze-lora-steps 150`, `--delta-rms-match`,
        `--gate-lr 6e-3`, `--lr 8e-4`, `seq_len=2560`, `grad_accum=2`):
        Opens `|tanh(g_state)|` and `|tanh(gamma)|` to `20%-55%` with **zero** LoRA shortcut!
      - Phase B (`210` steps warm-started from Phase A, `--lora-lr 2e-5`, `--gate-lr 1.5e-3`,
        `--lr 2.5e-4`, `--anchor-dropout 0.25`, `--lam-margin 0.35 --state-margin 0.02`,
        `--coda-lora-layers 12`, `--kl-on-all --lam-kl 0.20 --lam-stop 0.50`, `seq_len=3584`):
        Jointly specializes Core+early-Coda LoRAs around the live recurrent state, selecting
        `ckpt_best.safetensors` on held-out `state_gain_t2`.
  * Stage 2 (`Matched Standalone T=1 LoRA` Control, `210` steps):
      Trains `--train-control-t1` on the exact same curated 4k dataset, seed, LoRA rank (`16`),
      Coda layers (`12`), `--lora-lr 2e-5`, and `T=1` KL anchor (`--lam-kl 0.20`).
  * Stage 3 (`Channel-Contrastive GSPO RLVR` + `BF16 MTP` Calibration):
      Generates `G=6` rollouts across `200` unit-tested coding & multi-file bugfix tasks,
      contrasting directly against `v4 @ 1-Pass Same-LoRA` (`--contrast-control-t1`), runs
      `100` GSPO + `T=1` KL + LoopMTP update steps -> `ckpt_v4_final.safetensors`, and aligns
      the BF16 MTP speculative drafter (`200` steps).
  * Stage 4 (`Definitive 6-Arm vLLM 0.34.0 Paired Evaluation`):
      Evaluates `stock_t1`, `matched_t1_lora`, `v31_t1_lora`, `v31_t2`, `v31_t3_cd015`,
      `v4_t1_lora`, `v4_t2`, `v4_t2_cd020`, and `v4_t3_cd015` across:
        - `bfcl_tool_calling` (`n=120`), `agentic_state_planner` (`n=80`),
        - `humanevalfix_think` (`n=164`), `livecodebench_v6` (`n=60`),
        - `aime_2024` (`n=30`), `aime_2025` (`n=30`), `humaneval_plus_direct` (`n=164`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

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


def pod_is_running(api_key: str, pod_id: str) -> tuple[bool, bool]:
    """Return (exists, is_running_with_runtime)."""
    for attempt in range(5):
        try:
            res = gql(
                api_key,
                "query($id: String!) { pod(input: {podId: $id}) { id desiredStatus runtime { uptimeInSeconds } } }",
                {"id": pod_id},
            )
            p = res.get("pod")
            if not p:
                return False, False
            running = (p.get("desiredStatus") == "RUNNING") and (p.get("runtime") is not None)
            return True, running
        except Exception as exc:
            msg = str(exc)
            if "POD_NOT_FOUND" in msg or "not found" in msg.lower():
                return False, False
            time.sleep(3 * (attempt + 1))
    return True, True


def find_runpod_api_key() -> str:
    try:
        return read_runpod_key()
    except Exception:
        pass
    for cand in (
        ROOT / ".env",
        ROOT.parent / ".env",
        Path.home() / ".runpod/config.toml",
        Path.home() / ".config/runpod/config.toml",
    ):
        if cand.exists():
            txt = cand.read_text(errors="ignore")
            m = re.search(r"(?:RUNPOD_API_KEY|apikey)\s*=\s*['\"]?(rpa_[A-Za-z0-9_]+|[A-Za-z0-9_-]{24,})['\"]?", txt)
            if m:
                return m.group(1).strip()
    raise RuntimeError("RUNPOD_API_KEY not found in env or config files")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="jasontitus/loopedqwen-v3:cu128")
    ap.add_argument("--hf-staging-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--hf-out-prefix", default="v4_open_channel")
    ap.add_argument("--steps-phase-a", type=int, default=150)
    ap.add_argument("--steps-phase-b", type=int, default=210)
    ap.add_argument("--steps-t1-ctrl", type=int, default=210)
    ap.add_argument("--rlvr-prompts", type=int, default=200)
    ap.add_argument("--steps-rlvr", type=int, default=100)
    ap.add_argument("--steps-mtp", type=int, default=200)
    ap.add_argument("--memory-limit-gb", type=float, default=120.0)
    ap.add_argument("--max-hours", type=float, default=4.6, help="Hard self-destruct ceiling (<$19 on H200)")
    ap.add_argument("--resume-stage3", action="store_true", help="Skip completed Stage 1A/1B/2 and resume from staged HF checkpoints directly into Stage 3 RLVR + Stage 4 Eval")
    ap.add_argument("--only-stage4", action="store_true", help="Skip completed Stage 1A/1B/2/3 RLVR and run Stage 4 10-arm vLLM evaluation first, followed by fast MTP drafter export")
    ap.add_argument("--only-arms", default="", help="Optional comma-separated subset of Stage 4 arms to run on this shard pod")
    ap.add_argument("--worker-order", default="w1,w2,w3", help="Execution order of worker groups (w1,w2,w3)")
    ap.add_argument("--skip-mtp", action="store_true", help="Skip Stage 3B BF16 MTP drafter export on eval-only shard pods")
    ap.add_argument("--shard-tag", default="", help="Optional tag for remote log naming on parallel shard pods")
    ap.add_argument("--local-out", default="runs/v4_open_channel")
    args = ap.parse_args()

    api_key = find_runpod_api_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    local_out = ROOT / args.local_out
    local_out.mkdir(parents=True, exist_ok=True)

    # Strictly 141-143 GB H200 / H200 NVL so B=64 vLLM 0.34 has ~75 GB KV+GDN cache (zero preemption!)
    candidates = [
        ("NVIDIA H200", "COMMUNITY"),
        ("NVIDIA H200 NVL", "COMMUNITY"),
        ("NVIDIA H200 NVL", "SECURE"),
        ("NVIDIA H200", "SECURE"),
    ]

    pod_id = ""
    host = ""
    port = 0
    rc = 1
    t_start = time.time()

    try:
        for _round in range(15):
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
                        print(f"[v4-pod] {gpu_type} ({cloud_type}) unavailable, trying next...", flush=True)
                        continue
                    raise

                print(f"[v4-pod] Probing SSH + CUDA >=580 + MLX-CUDA + PyPI on {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
                try:
                    cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=240)
                    if cand_host.startswith(("213.181.", "216.81.")):
                        print(f"[v4-pod] Skipping throttled subnet {cand_host}; terminating {cand_id}...", flush=True)
                        terminate_pod(api_key, cand_id)
                        continue
                    ok = False
                    for _ in range(8):
                        if ssh_run(
                            cand_host,
                            cand_port,
                            "curl -fsSL --max-time 8 -o /dev/null https://pypi.org/simple/vllm/ && "
                            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                            "python3 -c 'import os, subprocess, time, mlx.core as mx; "
                            "drv=subprocess.check_output([\"nvidia-smi\",\"--query-gpu=driver_version\",\"--format=csv,noheader\"],text=True).strip(); "
                            "assert int(drv.split(\".\")[0]) >= 580, f\"Driver {drv} < 580\"; "
                            "assert mx.cuda.is_available(); "
                            "t0=time.time(); fd=os.open(\"/workspace/_io_probe\", os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o600); "
                            "os.write(fd, b\"0\"*(128*1024*1024)); os.fsync(fd); os.close(fd); os.remove(\"/workspace/_io_probe\"); "
                            "io_mbs=128.0/max(time.time()-t0, 1e-4); assert io_mbs >= 80.0, f\"Slow /workspace IO {io_mbs:.1f} MB/s\"; "
                            "print(f\"PREFLIGHT_OK drv={drv} mlx={mx.__version__} io={io_mbs:.0f}MB/s\")'",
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
                    print(f"[v4-pod] Preflight failed on {cand_id} ({exc}); terminating...", flush=True)
                    try:
                        terminate_pod(api_key, cand_id)
                    except Exception:
                        pass
            if pod_id:
                break
            print("[v4-pod] Waiting 30s for H200 capacity...", flush=True)
            time.sleep(30)

        if not pod_id:
            raise RuntimeError("Could not boot a healthy 1x H200 pod with driver >=580 & MLX-CUDA")

        # 1. Clone repo on pod & upload all local v4 files so exact tested code runs!
        init_cmd = """set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi
rm -rf /workspace/loopedqwen
git clone --depth 1 https://github.com/jasontitus/loopedqwen.git /workspace/loopedqwen
mkdir -p /workspace/loopedqwen/tests /workspace/loopedqwen/runs/v4_open_channel /workspace/loopedqwen/data/v3_bugopt /workspace/loopedqwen/data/public_benchmarks
"""
        assert ssh_run(host, port, init_cmd, timeout_s=180) == 0, "Failed cloning base repo on pod"

        files_to_upload = [
            "looped_qwen38.py",
            "train_loop.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/__init__.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/layers.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/worker_ext.py",
            "scripts/train_v3_rlvr.py",
            "scripts/vllm_eval_v4_six_arm.py",
            "tests/test_v4_open_channel_parity.py",
        ]
        for rel in files_to_upload:
            src_p = str(ROOT / rel)
            assert scp_to(host, port, src_p, f"/workspace/loopedqwen/{rel}") == 0, f"Failed scp of {rel}"

        max_secs = int(args.max_hours * 3600)
        stage12_block = f"""
echo "=== Downloading Stage 1B & Stage 2 checkpoints from {args.hf_staging_repo}/{args.hf_out_prefix} ==="
mkdir -p runs/v4_open_channel/stage1_phase_b runs/v4_open_channel/matched_t1_lora
python3 -c "
from huggingface_hub import hf_hub_download
for sub, dst in [('stage1_phase_b', 'runs/v4_open_channel/stage1_phase_b'), ('matched_t1_lora', 'runs/v4_open_channel/matched_t1_lora')]:
    for ext in ('.safetensors', '.json'):
        p = hf_hub_download(repo_id='{args.hf_staging_repo}', filename=f'{args.hf_out_prefix}/runs/{{sub}}/ckpt_best{{ext}}')
        import shutil
        shutil.copy2(p, f'{{dst}}/ckpt_best{{ext}}')
print('[resume-stage3] Restored Stage 1B and Matched T=1 checkpoints!')
"
SFT_V4_CKPT="runs/v4_open_channel/stage1_phase_b/ckpt_best.safetensors"
MATCHED_T1_CKPT="runs/v4_open_channel/matched_t1_lora/ckpt_best.safetensors"
""" if args.resume_stage3 else f"""
# Curate 4k dataset (same clean curation as v3.1 so dataset is 100% controlled across v3.1, Matched T=1, and v4!)
python3 -c "
import json
from pathlib import Path
src = Path('data/v3_bugopt/sft_train_4k.jsonl')
dst = Path('data/v3_bugopt/sft_train_4k_curated.jsonl')
kept = []
for ln in src.read_text().splitlines():
    if not ln.strip(): continue
    r = json.loads(ln)
    is_dir = bool(r.get('is_direct')) or not bool(r.get('reasoning'))
    if not is_dir and len(r.get('reasoning') or '') < 550:
        continue
    kept.append(ln)
    if r.get('bucket') == 'bucket3_direct_code':
        kept.append(ln)
dst.write_text('\\n'.join(kept) + '\\n')
print('Curated rows:', len(kept))
"

echo "================ STAGE 1A: v4 Phase-A Pure Recurrence Scaffold Warmup ({args.steps_phase_a} steps, LoRAs FROZEN) ================"
python3 -u train_loop.py \\
  --model Qwen/Qwen3.8-27B \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --code-data data/v3_bugopt/sft_train_4k_curated.jsonl \\
  --ext-coding-frac 0.90 --drop-truncated --respect-item-thinking \\
  --kl-on-all --lam-stop 0.50 --match-effort-to-len --t2-prob 0.65 \\
  --delta-rms-match --freeze-lora-steps {args.steps_phase_a} \\
  --gate-lr 2.5e-3 --lr 2.5e-4 --lora-lr 0.0 \\
  --coda-lora-layers 12 --lora-rank 16 --coda-lora-rank 16 \\
  --n-coding 120 --n-per-latent-task 120 \\
  --steps {args.steps_phase_a} --grad-accum 2 --seq-len 2560 --delta-chunk-size 128 \\
  --lam-kl 0.18 --lam-mtp 0.12 --lam-dflash 0.0 \\
  --thinking-mix 0.80 --ret-frac 0.20 --max-train-passes 4 \\
  --val-every 30 --val-n 24 \\
  --memory-limit-gb {args.memory_limit_gb} --ckpt-every 75 \\
  --out runs/v4_open_channel/stage1_phase_a
sync_hf_dir "runs/v4_open_channel/stage1_phase_a" "runs/stage1_phase_a"

if [ -f runs/v4_open_channel/stage1_phase_a/ckpt_best.safetensors ]; then
  PHASE_A_CKPT="runs/v4_open_channel/stage1_phase_a/ckpt_best.safetensors"
else
  PHASE_A_CKPT="runs/v4_open_channel/stage1_phase_a/ckpt_{args.steps_phase_a}.safetensors"
fi

echo "================ STAGE 1B: v4 Phase-B Joint Open-Channel Refinement ({args.steps_phase_b} steps, Anchor Dropout + State Margin) ================"
python3 -u train_loop.py \\
  --model Qwen/Qwen3.8-27B \\
  --resume "$PHASE_A_CKPT" \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --code-data data/v3_bugopt/sft_train_4k_curated.jsonl \\
  --ext-coding-frac 0.95 --drop-truncated --respect-item-thinking \\
  --kl-on-all --lam-stop 0.50 --match-effort-to-len --t2-prob 0.60 \\
  --delta-rms-match --anchor-dropout 0.25 --lam-margin 0.35 --state-margin 0.02 \\
  --gate-lr 6e-4 --lr 1.5e-4 --lora-lr 2e-5 \\
  --coda-lora-layers 12 --lora-rank 16 --coda-lora-rank 16 \\
  --n-coding 100 --n-per-latent-task 100 \\
  --steps {args.steps_phase_b} --grad-accum 2 --seq-len 3584 --delta-chunk-size 128 \\
  --lam-kl 0.20 --lam-mtp 0.12 --lam-dflash 0.0 \\
  --thinking-mix 0.80 --ret-frac 0.25 --max-train-passes 4 \\
  --val-every 70 --val-n 24 \\
  --memory-limit-gb {args.memory_limit_gb} --ckpt-every 70 \\
  --out runs/v4_open_channel/stage1_phase_b
sync_hf_dir "runs/v4_open_channel/stage1_phase_b" "runs/stage1_phase_b"

if [ -f runs/v4_open_channel/stage1_phase_b/ckpt_best.safetensors ]; then
  SFT_V4_CKPT="runs/v4_open_channel/stage1_phase_b/ckpt_best.safetensors"
else
  SFT_V4_CKPT="runs/v4_open_channel/stage1_phase_b/ckpt_{args.steps_phase_b}.safetensors"
fi

echo "================ STAGE 2: Matched Standalone T=1 LoRA Control ({args.steps_t1_ctrl} steps, 64L Channel Shut) ================"
python3 -u train_loop.py \\
  --model Qwen/Qwen3.8-27B \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --code-data data/v3_bugopt/sft_train_4k_curated.jsonl \\
  --ext-coding-frac 0.95 --drop-truncated --respect-item-thinking \\
  --kl-on-all --lam-stop 0.50 --match-effort-to-len \\
  --train-control-t1 \\
  --lora-lr 2e-5 --lr 2e-5 \\
  --coda-lora-layers 12 --lora-rank 16 --coda-lora-rank 16 \\
  --n-coding 100 --n-per-latent-task 100 \\
  --steps {args.steps_t1_ctrl} --grad-accum 2 --seq-len 3584 --delta-chunk-size 128 \\
  --lam-kl 0.20 --lam-mtp 0.12 --lam-dflash 0.0 \\
  --thinking-mix 0.80 --ret-frac 0.25 \\
  --val-every 70 --val-n 24 \\
  --memory-limit-gb {args.memory_limit_gb} --ckpt-every 70 \\
  --out runs/v4_open_channel/matched_t1_lora
sync_hf_dir "runs/v4_open_channel/matched_t1_lora" "runs/matched_t1_lora"

if [ -f runs/v4_open_channel/matched_t1_lora/ckpt_best.safetensors ]; then
  MATCHED_T1_CKPT="runs/v4_open_channel/matched_t1_lora/ckpt_best.safetensors"
else
  MATCHED_T1_CKPT="runs/v4_open_channel/matched_t1_lora/ckpt_{args.steps_t1_ctrl}.safetensors"
fi
"""

        only_arms_arg = f' --only-arms "{args.only_arms}"' if args.only_arms.strip() else ""
        worker_order_arg = f' --worker-order "{args.worker_order}"' if args.worker_order.strip() else ""
        mtp_stage4_block = "" if args.skip_mtp else f"""
echo "================ STAGE 3B: BF16 MTP Drafter Calibration ({args.steps_mtp} steps) ================"
DRAFTER_MEM_GB=$(python3 -c "import subprocess; m=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).splitlines()[0])//1024; print(min({int(args.memory_limit_gb)}, max(72, m-8)))")
python3 -u train_drafter.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint "$V4_FINAL_CKPT" \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --code-data data/v3_bugopt/sft_train_2k.jsonl \\
  --seq-len 1536 --mode mtp --depth 2 --steps {args.steps_mtp} \\
  --memory-limit-gb "$DRAFTER_MEM_GB" \\
  --out runs/v4_open_channel/drafter_v4
sync_hf_dir "runs/v4_open_channel/drafter_v4" "runs/drafter_v4"
"""
        log_remote_name = f"v4_pipeline_{args.shard_tag}.log" if args.shard_tag.strip() else "v4_pipeline.log"
        exit_sync_cmd = (
            'sync_hf_dir "runs/v4_open_channel/eval_6arm" "runs/eval_6arm"\n'
            + ("" if args.skip_mtp else '  sync_hf_dir "runs/v4_open_channel/drafter_v4" "runs/drafter_v4"\n')
            if args.only_stage4
            else 'sync_hf_dir "runs/v4_open_channel" "runs"\n'
        )

        stage34_block = f"""
echo "=== Downloading completed Stage 1B, Stage 2, & Stage 3 RLVR checkpoints from {args.hf_staging_repo}/{args.hf_out_prefix} ==="
mkdir -p runs/v4_open_channel/stage1_phase_b runs/v4_open_channel/matched_t1_lora runs/v4_open_channel/stage3_rlvr runs/v4_open_channel/eval_6arm
python3 -c "
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
for sub, stem, dst in [
    ('stage1_phase_b', 'ckpt_best', 'runs/v4_open_channel/stage1_phase_b'),
    ('matched_t1_lora', 'ckpt_best', 'runs/v4_open_channel/matched_t1_lora'),
    ('stage3_rlvr', 'ckpt_final', 'runs/v4_open_channel/stage3_rlvr'),
]:
    for ext in ('.safetensors', '.json'):
        p = hf_hub_download(repo_id='{args.hf_staging_repo}', filename=f'{args.hf_out_prefix}/runs/{{sub}}/{{stem}}{{ext}}')
        shutil.copy2(p, f'{{dst}}/{{stem}}{{ext}}')
try:
    dl = Path(snapshot_download(repo_id='{args.hf_staging_repo}', allow_patterns=['{args.hf_out_prefix}/runs/eval_6arm/*.summary.json', '{args.hf_out_prefix}/runs/eval_6arm/*.jsonl']))
    se = dl / '{args.hf_out_prefix}' / 'runs' / 'eval_6arm'
    if se.exists():
        for fp in se.glob('*'):
            if fp.is_file():
                shutil.copy2(fp, Path('runs/v4_open_channel/eval_6arm') / fp.name)
except Exception as e:
    print('[only-stage4 eval presync info]', e)
print('[only-stage4] Restored Stage 1B, Matched T=1, and Stage 3 RLVR ckpt_final!')
"
SFT_V4_CKPT="runs/v4_open_channel/stage1_phase_b/ckpt_best.safetensors"
MATCHED_T1_CKPT="runs/v4_open_channel/matched_t1_lora/ckpt_best.safetensors"
V4_FINAL_CKPT="runs/v4_open_channel/stage3_rlvr/ckpt_final.safetensors"
export VLLM_EVAL_HF_SYNC_REPO="{args.hf_staging_repo}"
export VLLM_EVAL_HF_SYNC_PREFIX="{args.hf_out_prefix}"
{mtp_stage4_block}
echo "================ STAGE 4: Definitive 10-Arm Non-Confounded vLLM 0.34.0 Evaluation ================"
/opt/vllm/bin/python -u scripts/vllm_eval_v4_six_arm.py \\
  --model Qwen/Qwen3.8-27B \\
  --v31-ckpt runs/v31_ref/v3.1/ckpt_200.safetensors \\
  --matched-t1-ckpt "$MATCHED_T1_CKPT" \\
  --v4-sft-ckpt "$SFT_V4_CKPT" \\
  --v4-ckpt "$V4_FINAL_CKPT" \\
  --think-cap 28672{only_arms_arg}{worker_order_arg} \\
  --out-dir runs/v4_open_channel/eval_6arm
sync_hf_dir "runs/v4_open_channel/eval_6arm" "runs/eval_6arm"
""" if args.only_stage4 else f"""
{stage12_block}

echo "================ STAGE 3: Channel-Contrastive GSPO RLVR ({args.steps_rlvr} steps) + BF16 MTP ({args.steps_mtp} steps) ================"
python3 -u scripts/train_v3_rlvr.py \\
  --phase all \\
  --vllm-python /opt/vllm/bin/python \\
  --model Qwen/Qwen3.8-27B \\
  --resume "$SFT_V4_CKPT" \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --rlvr-pool data/v3_bugopt/rlvr_pool.jsonl \\
  --num-prompts {args.rlvr_prompts} \\
  --group-size 6 \\
  --contrast-control-t1 \\
  --steps {args.steps_rlvr} \\
  --lr 5e-5 --lora-lr 5e-6 \\
  --memory-limit-gb {args.memory_limit_gb} \\
  --ckpt-every 50 \\
  --out runs/v4_open_channel/stage3_rlvr
sync_hf_dir "runs/v4_open_channel/stage3_rlvr" "runs/stage3_rlvr"

V4_FINAL_CKPT="runs/v4_open_channel/stage3_rlvr/ckpt_final.safetensors"

python3 -u train_drafter.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint "$V4_FINAL_CKPT" \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --code-data data/v3_bugopt/sft_train_2k.jsonl \\
  --seq-len 1536 --mode mtp --depth 2 --steps {args.steps_mtp} \\
  --out runs/v4_open_channel/drafter_v4
sync_hf_dir "runs/v4_open_channel/drafter_v4" "runs/drafter_v4"

echo "================ STAGE 4: Definitive 6-Arm Non-Confounded vLLM 0.34.0 Evaluation ================"
/opt/vllm/bin/python -u scripts/vllm_eval_v4_six_arm.py \\
  --model Qwen/Qwen3.8-27B \\
  --v31-ckpt runs/v31_ref/v3.1/ckpt_200.safetensors \\
  --matched-t1-ckpt "$MATCHED_T1_CKPT" \\
  --v4-sft-ckpt "$SFT_V4_CKPT" \\
  --v4-ckpt "$V4_FINAL_CKPT" \\
  --think-cap 28672 \\
  --out-dir runs/v4_open_channel/eval_6arm
sync_hf_dir "runs/v4_open_channel/eval_6arm" "runs/eval_6arm"
"""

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

sync_hf_dir() {{
  local subdir="$1"
  local remote_sub="$2"
  python3 -c "
import time
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
d = Path('/workspace/loopedqwen') / '$subdir'
if d.exists():
    for attempt in range(3):
        try:
            api.upload_folder(
                folder_path=str(d),
                path_in_repo=f'{args.hf_out_prefix}/$remote_sub',
                repo_id='{args.hf_staging_repo}',
                ignore_patterns=['_*', '*_bench_cache*', '*_tmp_vllm*'],
            )
            break
        except Exception as e:
            print(f'[sync_hf_dir retry {{attempt+1}}]', e)
            time.sleep(5 * (attempt + 1))
" || true
}}

self_terminate() {{
  local ec=$?
  echo "$ec" > /workspace/v4_pipeline.rc
  echo "[v4-pod] Exiting ($ec). Uploading final logs/checkpoints & self-terminating pod ${{RUNPOD_POD_ID}}..."
  {exit_sync_cmd}
  python3 -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    lp = Path('/workspace/v4_pipeline.log')
    if lp.exists():
        HfApi().upload_file(path_or_fileobj=str(lp), path_in_repo='{args.hf_out_prefix}/{log_remote_name}', repo_id='{args.hf_staging_repo}')
except Exception as e:
    print('log upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation(\\$id: String!) {{ podTerminate(input: {{podId: \\$id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'v4-open-channel-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[v4-pod] Self-terminated pod', pid)
    except Exception as e:
        print('[v4-pod] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

cd /workspace/loopedqwen

echo "=== STAGE 0: Install isolated /opt/vllm (vllm==0.34.0) & run MLX<->PyTorch + vLLM Plugin Gate ==="
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export UV_CACHE_DIR=/tmp/.uv_cache
export UV_LINK_MODE=copy
export UV_CONCURRENT_DOWNLOADS=10
export UV_HTTP_TIMEOUT=90
uv venv /opt/vllm --python 3.12 --clear
uv pip install --python /opt/vllm/bin/python "vllm==0.34.0" hf_transfer pyarrow safetensors huggingface_hub
uv pip install --python /opt/vllm/bin/python --no-deps /workspace/loopedqwen/vllm_looped_qwen38

# Run MLX + PyTorch parity + vLLM plugin & worker_ext import gate (both from /workspace/loopedqwen and /tmp)!
python3 tests/test_v4_open_channel_parity.py --dump-npz /tmp/v4_parity_ref.npz
/opt/vllm/bin/python tests/test_v4_open_channel_parity.py --verify-npz /tmp/v4_parity_ref.npz
/opt/vllm/bin/python -c "from vllm.plugins import load_general_plugins; from vllm import ModelRegistry; from vllm_looped_qwen38.worker_ext import LoopedWorkerExtension, LoopedAdapterHotSwapExtension; load_general_plugins(); assert 'LoopedQwen3_5ForCausalLM' in ModelRegistry.get_supported_archs(); print('[VLLM-PLUGIN-AND-WORKER-EXT PASS]')"

echo "=== Pre-fetching Qwen/Qwen3.8-27B + v3.1 reference + training datasets ==="
mkdir -p runs/v2_coder data/v3_bugopt runs/v31_ref
python3 -c "
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.8-27B')
hf_hub_download(repo_id='{args.hf_staging_repo}', filename='model-mtp.safetensors', local_dir='runs/v2_coder')
for fname in ['sft_train_2k.jsonl', 'sft_train_4k.jsonl', 'rlvr_pool.jsonl', 'gsm8k_train.parquet']:
    hf_hub_download(repo_id='{args.hf_staging_repo}', filename=f'v3_data/{{fname}}', local_dir='data/v3_bugopt')
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='sliderforthewin/Looped-Qwen3.8-27B', filename=f'v3.1/ckpt_200{{ext}}', local_dir='runs/v31_ref')
"
mv data/v3_bugopt/v3_data/* data/v3_bugopt/
cp -f data/v3_bugopt/gsm8k_train.parquet data/gsm8k_train.parquet

{stage34_block}

echo "================ ALL V4 STAGES COMPLETE ================"
"""
        launch_cmd = (
            f"cat <<'EOF_V4_PIPE' > /workspace/run_v4_pipeline.sh\n{remote_script}\nEOF_V4_PIPE\n"
            f"chmod +x /workspace/run_v4_pipeline.sh\n"
            f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_v4_pipeline.sh > /workspace/v4_pipeline.log 2>&1 < /dev/null &\n"
            f"sleep 2 && ps aux | grep run_v4_pipeline.sh | grep -v grep\n"
        )
        assert ssh_run(host, port, launch_cmd, timeout_s=60) == 0, "Failed launching /workspace/run_v4_pipeline.sh"
        print(
            f"[v4-pod] Detached v4 pipeline running on H200 pod {pod_id} ({host}:{port}, max_hours={args.max_hours})!",
            flush=True,
        )

        deadline = t_start + max_secs + 240
        while time.time() < deadline:
            time.sleep(60)
            exists, running = pod_is_running(api_key, pod_id)
            if not exists:
                print(f"[poll {(time.time()-t_start)/60:.1f}m] Pod {pod_id} self-terminated cleanly!", flush=True)
                pod_id = ""
                rc = 0
                break
            if not running:
                print(f"[poll {(time.time()-t_start)/60:.1f}m] Pod {pod_id} transitioned to EXITED/preempted; terminating...", flush=True)
                try:
                    terminate_pod(api_key, pod_id)
                except Exception:
                    pass
                pod_id = ""
                rc = 2
                break
            try:
                out = subprocess.check_output(
                    [
                        "ssh", "-4", "-i", str(Path.home() / ".ssh/id_ed25519"), "-p", str(port),
                        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "ConnectTimeout=15", f"root@{host}",
                        "if [ -f /workspace/v4_pipeline.rc ]; then echo DONE:$(cat /workspace/v4_pipeline.rc); fi; tail -n 5 /workspace/v4_pipeline.log 2>/dev/null || true",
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
            tail = " | ".join(ln for ln in lines if not ln.startswith("DONE:"))[-320:]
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

    print(f"[v4-pod] Downloading synced artifacts from {args.hf_staging_repo}/{args.hf_out_prefix} -> {local_out} ...", flush=True)
    subprocess.call([
        sys.executable, "-c",
        f"from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='{args.hf_staging_repo}', allow_patterns=['{args.hf_out_prefix}/**'], local_dir='{local_out}')"
    ])
    sys.exit(rc)


if __name__ == "__main__":
    main()
