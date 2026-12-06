"""Looped Qwen engineering package.

This package is intentionally dependency-light: importing ``loopq`` must not
import MLX, Torch, or model weights.  Heavy modules live in the repository's
top-level modules and ``scripts/``; ``loopq`` provides configuration, shared
evaluation primitives, test orchestration, and a unified CLI.
"""

__version__ = "3.1.2"

from .config import RuntimeConfig, doctor  # noqa: F401
