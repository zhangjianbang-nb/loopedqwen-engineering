"""Pytest bootstrap: deterministic offline CPU tests.

The upstream suite mixes tight fp32 cache-parity assertions with Metal kernels.
Those comparisons are exact on CPU but device-dependent on GPU, so pytest runs
MLX tests on CPU unless ``LOOPQ_TEST_DEVICE=gpu`` is explicitly set.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

if os.environ.get("LOOPQ_TEST_DEVICE", "cpu").lower() == "cpu":
    try:
        import mlx.core as mx

        mx.set_default_device(mx.cpu)
    except ImportError:
        pass
