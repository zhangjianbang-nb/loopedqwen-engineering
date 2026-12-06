"""Convert BF16 Qwen3.8-27B to 8-bit MLX while preserving BF16 MTP weights.

Standard ``mlx_lm.convert`` silently drops Qwen3.8's 15 ``mtp.*`` tensors.
This script runs the 8-bit backbone conversion AND extracts ``mtp.*`` in BF16
(with Qwen's ``+1.0`` raw-offset RMSNorm fixup) into ``<dst>/model-mtp.safetensors``.

If ``models/Qwen3.8-27B-8bit`` already exists, pass ``--extract-mtp-only`` to
extract ``model-mtp.safetensors`` in seconds without re-converting the 27B base.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from speculative import extract_mtp_weights

DEFAULT_SRC = os.environ.get(
    "HF_BF16",
    os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    ),
)
DEFAULT_DST = "models/Qwen3.8-27B-8bit"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=DEFAULT_SRC, help="Path to HF BF16 Qwen3.8-27B snapshot")
    ap.add_argument("--dst", default=DEFAULT_DST, help="Output MLX model directory")
    ap.add_argument("--q-bits", type=int, default=8)
    ap.add_argument("--q-group-size", type=int, default=64)
    ap.add_argument("--extract-mtp-only", action="store_true")
    args = ap.parse_args()

    mx.reset_peak_memory()
    t0 = time.time()

    if not args.extract_mtp_only:
        from mlx_lm.convert import convert

        convert(
            args.src,
            args.dst,
            quantize=True,
            q_bits=args.q_bits,
            q_group_size=args.q_group_size,
            dtype="bfloat16",
        )
        print(f"backbone_convert_seconds={time.time() - t0:.1f}")

    mtp_dst = Path(args.dst) / "mtp" / "weights.safetensors"
    mtp_dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        n_mtp = extract_mtp_weights(args.src, mtp_dst, dtype=mx.bfloat16)
        print(f"extracted {n_mtp} BF16 MTP tensors -> {mtp_dst}")
    except FileNotFoundError as exc:
        print(f"warning: {exc} (skipping MTP extraction)")

    print(f"total_seconds={time.time() - t0:.1f}")
    print(f"peak_memory_gb={mx.get_peak_memory() / 1e9:.2f}")


if __name__ == "__main__":
    main()
