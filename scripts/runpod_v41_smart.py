#!/usr/bin/env python3
"""Smart Right-Sized Hopper (80-94 GB H100 / H100 NVL) Pipeline for Looped Qwen3.8-27B v4.1.

Goals:
  1. Beat BOTH Stock Qwen3.8-27B (`stock_t1`) AND `v3.1` (`v31_t3_cd015`) with genuine
     open-channel latent looping (`v41_t3_cd015 > v41_t2_cd020 > v41_d1_lora`).
  2. Directly answer the external `d=1` Same-LoRA critique by keeping the inter-pass
     gate wide open (`|tanh(g_state)| >= 10%-40%`), enforcing dual progressive margins
     (`L_{T=3} < L_{T=2} < L_{d=1}`), applying CoT-clause elision (`20%` on `T >= 3`),
     removing the artificial `--lam-stop` `</think>` penalty that inflated `28k` cap hits,
     and running Multi-Domain (`Code + Bugfix + Olympiad Math + Stateful Agentic`)
     `T=3 > T=2 > d=1` Contrastive GSPO RLVR.
  3. Right-size GPU selection to `80-94 GB` Hopper instances (`$1.99-$3.19/hr` H100 PCIe /
     H100 SXM / H100 NVL, with Community H200 `$3.59/hr` fallback — never `$5.29/hr` H200 SECURE),
     with disk-fsync preflight (`>= 80 MB/s`), `EXITED` preemption detection, per-suite HF sync,
     and dual self-termination kill-switches.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from runpod_v3_eval import scp_to
from runpod_v3_smoke import (
    read_gh_token,
    read_hf_token,
    ssh_run,
    terminate_pod,
    wait_for_ssh,
)
from runpod_v3_train import create_train_pod, pod_is_alive
from runpod_v4_open_channel import find_runpod_api_key, pod_is_running


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="jasontitus/loopedqwen-v3:cu128")
    ap.add_argument("--hf-staging-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--hf-v4-prefix", default="v4_open_channel")
    ap.add_argument("--hf-out-prefix", default="v41_progressive")
    ap.add_argument("--steps-sft", type=int, default=900)
    ap.add_argument("--rlvr-prompts", type=int, default=280)
    ap.add_argument("--steps-rlvr", type=int, default=160)
    ap.add_argument("--steps-mtp", type=int, default=80)
    ap.add_argument("--max-hours", type=float, default=7.8, help="Hard self-destruct ceiling")
    ap.add_argument("--eval-only", action="store_true", help="Skip SFT/RLVR and run focused v4.1 + v3.1 eval + MTP drafter")
    ap.add_argument("--only-arms", default="v41_t3_cd015,v31_t3_cd015,v41_d1_lora,v41_t2_cd020")
    ap.add_argument("--worker-order", default="w3,w1,w2")
    ap.add_argument("--local-out", default="runs/v41_progressive")
    args = ap.parse_args()

    api_key = find_runpod_api_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    local_out = ROOT / args.local_out
    local_out.mkdir(parents=True, exist_ok=True)

    # Smart right-sized Hopper priority list ($1.99-$3.19/hr 80-94 GB H100s first; NO $5.29/hr H200 SECURE!)
    candidates = [
        ("NVIDIA H100 NVL", "COMMUNITY"),
        ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
        ("NVIDIA H100 PCIe", "COMMUNITY"),
        ("NVIDIA H100 NVL", "SECURE"),
        ("NVIDIA H100 PCIe", "SECURE"),
        ("NVIDIA H200", "COMMUNITY"),
        ("NVIDIA H200 NVL", "COMMUNITY"),
        ("NVIDIA H200 NVL", "SECURE"),
    ]

    pod_id = ""
    host = ""
    port = 0
    chosen_gpu = ""
    rc = 1
    t_start = time.time()

    try:
        for _round in range(20):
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
                    if any(tok in msg for tok in ("SUPPLY_CONSTRAINT", "CONCURRENCY_EXCEEDED", "not available", "No instances")):
                        print(f"[v4.1-pod] {gpu_type} ({cloud_type}) unavailable, trying next...", flush=True)
                        continue
                    print(f"[v4.1-pod] Skipping {gpu_type} ({cloud_type}): {msg[:120]}", flush=True)
                    continue

                print(f"[v4.1-pod] Probing SSH + CUDA >=580 + MLX-CUDA + Disk IO on {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
                try:
                    cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=240)
                    if cand_host.startswith(("213.181.", "216.81.")):
                        print(f"[v4.1-pod] Skipping throttled storage subnet {cand_host}; terminating {cand_id}...", flush=True)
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
                        chosen_gpu = f"{gpu_type} ({cloud_type})"
                        break
                    terminate_pod(api_key, cand_id)
                except Exception as exc:
                    print(f"[v4.1-pod] Preflight failed on {cand_id} ({exc}); terminating...", flush=True)
                    try:
                        terminate_pod(api_key, cand_id)
                    except Exception:
                        pass
            if pod_id:
                break
            print("[v4.1-pod] Waiting 30s for right-sized Hopper capacity...", flush=True)
            time.sleep(30)

        if not pod_id:
            raise RuntimeError("Could not boot a healthy right-sized Hopper pod with driver >=580 & MLX-CUDA")

        init_cmd = """set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi
rm -rf /workspace/loopedqwen
git clone --depth 1 https://github.com/jasontitus/loopedqwen.git /workspace/loopedqwen
mkdir -p /workspace/loopedqwen/tests /workspace/loopedqwen/runs/v41_progressive /workspace/loopedqwen/runs/v4_open_channel/eval_6arm /workspace/loopedqwen/data/v3_bugopt /workspace/loopedqwen/data/public_benchmarks
"""
        assert ssh_run(host, port, init_cmd, timeout_s=180) == 0, "Failed cloning base repo on pod"

        files_to_upload = [
            "looped_qwen38.py",
            "train_loop.py",
            "train_drafter.py",
            "scripts/run_mlx.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/__init__.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/layers.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/worker_ext.py",
            "scripts/train_v3_rlvr.py",
            "scripts/vllm_eval_v4_six_arm.py",
            "scripts/verify_zero_contamination.py",
            "tests/test_v4_open_channel_parity.py",
        ]
        for rel in files_to_upload:
            src_p = str(ROOT / rel)
            assert scp_to(host, port, src_p, f"/workspace/loopedqwen/{rel}") == 0, f"Failed scp of {rel}"

        max_secs = int(args.max_hours * 3600)
        mtp_block = f"""
echo "================ STAGE 3: BF16 MTP Speculative Drafter Calibration ({args.steps_mtp} steps) ================"
python3 -u train_drafter.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint "$V41_FINAL_CKPT" \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --code-data data/v3_bugopt/sft_train_2k.jsonl \\
  --seq-len 1536 --mode mtp --depth 3 --steps {args.steps_mtp} \\
  --out runs/v41_progressive/drafter_v41
sync_hf_dir "runs/v41_progressive/drafter_v41" "{args.hf_out_prefix}/runs/drafter_v41"
"""
        train_or_dl_block = f"""
echo "=== Downloading completed v4.1 checkpoints from {args.hf_staging_repo}/{args.hf_out_prefix} ==="
mkdir -p runs/v41_progressive/stage1_sft900 runs/v41_progressive/stage2_rlvr160
python3 -c "
import shutil
from huggingface_hub import hf_hub_download
for sub, stem, dst in [
    ('stage1_sft900', 'ckpt_best', 'runs/v41_progressive/stage1_sft900'),
    ('stage2_rlvr160', 'ckpt_final', 'runs/v41_progressive/stage2_rlvr160'),
]:
    for ext in ('.safetensors', '.json'):
        p = hf_hub_download(repo_id='{args.hf_staging_repo}', filename=f'{args.hf_out_prefix}/runs/{{sub}}/{{stem}}{{ext}}')
        shutil.copy2(p, f'{{dst}}/{{stem}}{{ext}}')
"
/opt/vllm/bin/python -u scripts/verify_zero_contamination.py --scrub-in-place --strict
V41_SFT_BEST="runs/v41_progressive/stage1_sft900/ckpt_best.safetensors"
V41_FINAL_CKPT="runs/v41_progressive/stage2_rlvr160/ckpt_final.safetensors"
""" if args.eval_only else f"""
echo "=== Downloading v4 Stage-1B Open-Channel Warm-Start Checkpoint (|gs|=9.45%, max=38.45%) ==="
mkdir -p runs/v4_open_channel/stage1_phase_b
python3 -c "
import shutil
from huggingface_hub import hf_hub_download
for ext in ('.safetensors', '.json'):
    p = hf_hub_download(repo_id='{args.hf_staging_repo}', filename=f'{args.hf_v4_prefix}/runs/stage1_phase_b/ckpt_best{{ext}}')
    shutil.copy2(p, f'runs/v4_open_channel/stage1_phase_b/ckpt_best{{ext}}')
print('[warmstart] Downloaded v4 Stage-1B open-channel checkpoint!')
"

# Curate 4k dataset (drops <550-char synthetic <think>, keeps all hard coding/math/SWE traces, 2x Direct code)
python3 -c "
import json
from pathlib import Path
src = Path('data/v3_bugopt/sft_train_4k.jsonl')
dst = Path('data/v3_bugopt/sft_train_4k_curated.jsonl')
kept = []
for ln in src.read_text().split('\\n'):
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
/opt/vllm/bin/python -u scripts/verify_zero_contamination.py --scrub-in-place --strict

VRAM_GB=$(python3 -c "import subprocess; print(int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).splitlines()[0])//1024)")
TRAIN_MEM_GB=$(python3 -c "v=$VRAM_GB; print(min(115, max(74, v-6)))")
SFT_SEQ_LEN=$(python3 -c "v=$VRAM_GB; print(4096 if v >= 88 else 3840)")
echo "[gpu-sizing] VRAM_GB=${{VRAM_GB}}GB -> TRAIN_MEM_GB=${{TRAIN_MEM_GB}}GB, SFT_SEQ_LEN=${{SFT_SEQ_LEN}}"

echo "================ STAGE 1: v4.1 Progressive Open-Channel SFT ({args.steps_sft} steps, T=3<T=2<d=1 + CoT Elision, lam_stop=0) ================"
python3 -u train_loop.py \\
  --model Qwen/Qwen3.8-27B \\
  --resume runs/v4_open_channel/stage1_phase_b/ckpt_best.safetensors \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --code-data data/v3_bugopt/sft_train_4k_curated.jsonl \\
  --ext-coding-frac 0.95 --drop-truncated --respect-item-thinking \\
  --kl-on-all --lam-stop 0.0 --match-effort-to-len --t2-prob 0.35 \\
  --delta-rms-match --anchor-dropout 0.20 \\
  --lam-margin 0.35 --state-margin 0.025 \\
  --lam-prog 0.45 --prog-margin 0.012 \\
  --elide-think-prob 0.35 --elide-think-frac 0.20 \\
  --gate-lr 4e-4 --lr 1.2e-4 --lora-lr 1.8e-5 \\
  --coda-lora-layers 12 --lora-rank 16 --coda-lora-rank 16 \\
  --n-coding 100 --n-per-latent-task 100 \\
  --steps {args.steps_sft} --grad-accum 2 --seq-len "$SFT_SEQ_LEN" --delta-chunk-size 128 \\
  --lam-kl 0.16 --lam-mtp 0.12 --lam-dflash 0.0 \\
  --thinking-mix 0.80 --ret-frac 0.22 --max-train-passes 4 \\
  --val-every 180 --val-n 24 \\
  --memory-limit-gb "$TRAIN_MEM_GB" --ckpt-every 300 --auto-resume \\
  --post-ckpt-cmd "python3 scripts/sync_ckpt_hf.py {{ckpt}} {args.hf_staging_repo} {args.hf_out_prefix}/runs/stage1_sft900" \\
  --out runs/v41_progressive/stage1_sft900
sync_hf_dir "runs/v41_progressive/stage1_sft900" "{args.hf_out_prefix}/runs/stage1_sft900"

if [ -f runs/v41_progressive/stage1_sft900/ckpt_best.safetensors ]; then
  V41_SFT_BEST="runs/v41_progressive/stage1_sft900/ckpt_best.safetensors"
else
  V41_SFT_BEST="runs/v41_progressive/stage1_sft900/ckpt_{args.steps_sft}.safetensors"
fi

echo "================ STAGE 2: v4.1 Multi-Domain Progressive Contrastive RLVR ({args.rlvr_prompts} prompts, {args.steps_rlvr} steps) ================"
python3 -u scripts/train_v3_rlvr.py \\
  --phase all \\
  --vllm-python /opt/vllm/bin/python \\
  --model Qwen/Qwen3.8-27B \\
  --resume "$V41_SFT_BEST" \\
  --mtp-weights runs/v2_coder/model-mtp.safetensors \\
  --rlvr-pool data/v3_bugopt/rlvr_pool.jsonl \\
  --num-prompts {args.rlvr_prompts} \\
  --group-size 6 \\
  --t2-prob 0.38 \\
  --multi-domain \\
  --contrast-control-t1 \\
  --contrast-t2 \\
  --steps {args.steps_rlvr} \\
  --seq-len "$SFT_SEQ_LEN" \\
  --gate-lr 6e-5 --lr 3.5e-5 --lora-lr 5e-6 \\
  --lam-kl 0.16 --lam-mtp 0.12 \\
  --memory-limit-gb "$TRAIN_MEM_GB" \\
  --ckpt-every 80 \\
  --out runs/v41_progressive/stage2_rlvr160
sync_hf_dir "runs/v41_progressive/stage2_rlvr160" "{args.hf_out_prefix}/runs/stage2_rlvr160"

V41_FINAL_CKPT="runs/v41_progressive/stage2_rlvr160/ckpt_final.safetensors"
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
  local remote_path="$2"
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
                path_in_repo='$remote_path',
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
  echo "$ec" > /workspace/v41_pipeline.rc
  echo "[v4.1-pod] Exiting ($ec). Uploading final logs/checkpoints & self-terminating pod ${{RUNPOD_POD_ID}}..."
  sync_hf_dir "runs/v41_progressive" "{args.hf_out_prefix}/runs"
  sync_hf_dir "runs/v4_open_channel/eval_6arm" "{args.hf_v4_prefix}/runs/eval_6arm"
  python3 -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    lp = Path('/workspace/v41_pipeline.log')
    if lp.exists():
        HfApi().upload_file(path_or_fileobj=str(lp), path_in_repo='{args.hf_out_prefix}/v41_pipeline.log', repo_id='{args.hf_staging_repo}')
except Exception as e:
    print('log upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation(\\$id: String!) {{ podTerminate(input: {{podId: \\$id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'v41-progressive-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[v4.1-pod] Self-terminated pod', pid)
    except Exception as e:
        print('[v4.1-pod] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

cd /workspace/loopedqwen

echo "=== STAGE 0: Install isolated /opt/vllm (vllm==0.34.0) & run MLX<->PyTorch + v4.1 Unit Gate ==="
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

python3 tests/test_v4_open_channel_parity.py --dump-npz /tmp/v41_parity_ref.npz
/opt/vllm/bin/python tests/test_v4_open_channel_parity.py --verify-npz /tmp/v41_parity_ref.npz
/opt/vllm/bin/python -c "from vllm.plugins import load_general_plugins; from vllm import ModelRegistry; from vllm_looped_qwen38.worker_ext import LoopedWorkerExtension; load_general_plugins(); assert 'LoopedQwen3_5ForCausalLM' in ModelRegistry.get_supported_archs(); print('[VLLM-PLUGIN-AND-WORKER-EXT PASS]')"

echo "=== Pre-fetching Qwen/Qwen3.8-27B + v3.1 reference + training datasets + existing 53 eval summaries ==="
mkdir -p runs/v2_coder data/v3_bugopt runs/v31_ref runs/v4_open_channel/eval_6arm
python3 -c "
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.8-27B')
hf_hub_download(repo_id='{args.hf_staging_repo}', filename='model-mtp.safetensors', local_dir='runs/v2_coder')
for fname in ['sft_train_2k.jsonl', 'sft_train_4k.jsonl', 'rlvr_pool.jsonl', 'gsm8k_train.parquet']:
    hf_hub_download(repo_id='{args.hf_staging_repo}', filename=f'v3_data/{{fname}}', local_dir='data/v3_bugopt')
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='sliderforthewin/Looped-Qwen3.8-27B', filename=f'v3.1/ckpt_200{{ext}}', local_dir='runs/v31_ref')
try:
    dl = Path(snapshot_download(repo_id='{args.hf_staging_repo}', allow_patterns=['{args.hf_v4_prefix}/runs/eval_6arm/*.summary.json', '{args.hf_v4_prefix}/runs/eval_6arm/*.jsonl']))
    se = dl / '{args.hf_v4_prefix}' / 'runs' / 'eval_6arm'
    if se.exists():
        for fp in se.glob('*'):
            if fp.is_file():
                shutil.copy2(fp, Path('runs/v4_open_channel/eval_6arm') / fp.name)
        print('[presync] Restored', len(list(Path('runs/v4_open_channel/eval_6arm').glob('*.summary.json'))), 'cached eval summaries!')
except Exception as e:
    print('[presync warn]', e)
"
mv data/v3_bugopt/v3_data/* data/v3_bugopt/
cp -f data/v3_bugopt/gsm8k_train.parquet data/gsm8k_train.parquet

{train_or_dl_block}

echo "================ STAGE 4: Focused Paired vLLM 0.34.0 Evaluation (v4.1 d=1 vs T=2+CD vs T=3+CD + v3.1 T=3+CD) ================"
export VLLM_EVAL_HF_SYNC_REPO="{args.hf_staging_repo}"
export VLLM_EVAL_HF_SYNC_PREFIX="{args.hf_v4_prefix}"
/opt/vllm/bin/python -u scripts/vllm_eval_v4_six_arm.py \\
  --model Qwen/Qwen3.8-27B \\
  --v31-ckpt runs/v31_ref/v3.1/ckpt_200.safetensors \\
  --v41-sft-ckpt "$V41_SFT_BEST" \\
  --v41-ckpt "$V41_FINAL_CKPT" \\
  --think-cap 28672 \\
  --only-arms "{args.only_arms}" \\
  --worker-order "{args.worker_order}" \\
  --out-dir runs/v4_open_channel/eval_6arm
sync_hf_dir "runs/v4_open_channel/eval_6arm" "{args.hf_v4_prefix}/runs/eval_6arm"
cp -f runs/v4_open_channel/eval_6arm/SCORECARD_V4.md runs/v41_progressive/SCORECARD_V41.md || true
cp -f runs/v4_open_channel/eval_6arm/scorecard_v4.json runs/v41_progressive/scorecard_v41.json || true
{mtp_block}
sync_hf_dir "runs/v41_progressive" "{args.hf_out_prefix}/runs"

echo "================ ALL V4.1 STAGES COMPLETE ================"
"""
        launch_cmd = (
            f"cat <<'EOF_V41_PIPE' > /workspace/run_v41_pipeline.sh\n{remote_script}\nEOF_V41_PIPE\n"
            f"chmod +x /workspace/run_v41_pipeline.sh\n"
            f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_v41_pipeline.sh > /workspace/v41_pipeline.log 2>&1 < /dev/null &\n"
            f"sleep 2 && ps aux | grep run_v41_pipeline.sh | grep -v grep\n"
        )
        assert ssh_run(host, port, launch_cmd, timeout_s=60) == 0, "Failed launching /workspace/run_v41_pipeline.sh"
        print(
            f"[v4.1-pod] Detached v4.1 pipeline running on {chosen_gpu} pod {pod_id} ({host}:{port}, max_hours={args.max_hours})!",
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
                        "if [ -f /workspace/v41_pipeline.rc ]; then echo DONE:$(cat /workspace/v41_pipeline.rc); fi; tail -n 5 /workspace/v41_pipeline.log 2>/dev/null || true",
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

    print(f"[v4.1-pod] Downloading synced artifacts from {args.hf_staging_repo} -> {local_out} ...", flush=True)
    subprocess.call([
        sys.executable, "-c",
        f"from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='{args.hf_staging_repo}', allow_patterns=['{args.hf_out_prefix}/**', '{args.hf_v4_prefix}/runs/eval_6arm/**'], local_dir='{local_out}')"
    ])
    sys.exit(rc)


if __name__ == "__main__":
    main()
