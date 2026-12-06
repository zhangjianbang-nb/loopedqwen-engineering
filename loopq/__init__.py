"""Looped Qwen engineering package.

This package is intentionally dependency-light: importing ``loopq`` must not
import MLX, Torch, or model weights.  Heavy modules live in the repository's
top-level modules and ``scripts/``; ``loopq`` provides configuration, shared
evaluation primitives, test orchestration, and a unified CLI.
"""

from .config import RuntimeConfig, doctor

__all__ = ["RuntimeConfig", "doctor"]
__version__ = "3.1.2"
