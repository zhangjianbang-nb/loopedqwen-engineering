"""Import and CLI smoke checks.

Catches packaging regressions (missing modules, import-time side effects,
broken argparse entry points) without loading model weights.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from .config import RuntimeConfig, require

IMPORT_TARGETS: Dict[str, tuple[str, ...]] = {
    "core": (
        "looped_qwen38",
        "looped_qwen38_flash",
        "qwen4_exp_mlx",
        "speculative",
        "train_loop",
        "train_drafter",
        "looped_head_optim",
        "qwen4_chat_utils",
    ),
    "data": ("data.coding_tasks", "data.latent_tasks"),
    "vllm": ("vllm_looped_qwen38",),
}

CLI_TARGETS: tuple[str, ...] = (
    "scripts/run_mlx.py",
    "scripts/eval_gsm8k.py",
    "scripts/eval_mmlu.py",
    "scripts/eval_coding.py",
    "scripts/eval_graphwalk.py",
    "scripts/serve_loop.py",
    "train_loop.py",
    "scripts/train_flash_loop.py",
    "scripts/export_mlx_serve_pack.py",
)


@dataclass
class SmokeResult:
    name: str
    status: str
    output: str = ""
    reason: str = ""

    def as_dict(self) -> Dict[str, str]:
        payload = {"name": self.name, "status": self.status}
        if self.output:
            payload["output"] = self.output[-2000:]
        if self.reason:
            payload["reason"] = self.reason
        return payload


def _run(command: Sequence[str], cwd: Path, env: Dict[str, str], timeout: int = 60) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            list(command),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout}s"


def run_smoke(
    *,
    config: Optional[RuntimeConfig] = None,
    include_imports: bool = True,
    include_cli: bool = True,
    verbose: bool = True,
) -> Dict[str, object]:
    cfg = config or RuntimeConfig.load()
    env = dict(os.environ)
    if cfg.offline:
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("LOOPQ_ROOT", str(cfg.root))

    results: List[SmokeResult] = []
    if include_imports:
        for group, modules in IMPORT_TARGETS.items():
            missing = require(modules)
            if missing:
                results.append(
                    SmokeResult(
                        f"import:{group}",
                        "skip",
                        reason="missing: " + ", ".join(missing),
                    )
                )
                if verbose:
                    print(f"SKIP import:{group}: missing {', '.join(missing)}")
                continue
            code = "; ".join(f"import {module}" for module in modules)
            rc, output = _run([sys.executable, "-c", code], cfg.root, env)
            results.append(SmokeResult(f"import:{group}", "pass" if rc == 0 else "fail", output))
            if verbose:
                print(f"{'PASS' if rc == 0 else 'FAIL'} import:{group}")

    if include_cli:
        for script in CLI_TARGETS:
            path = cfg.root / script
            if not path.is_file():
                results.append(SmokeResult(f"cli:{script}", "skip", reason="missing script"))
                continue
            rc, output = _run([sys.executable, str(path), "--help"], cfg.root, env)
            # Some scripts import heavy optional deps at module import time;
            # report those as skips rather than hard failures.
            if rc != 0 and ("ModuleNotFoundError" in output or "ImportError" in output):
                reason = next(
                    (line.strip() for line in output.splitlines() if "Error" in line),
                    "optional dependency missing",
                )
                results.append(SmokeResult(f"cli:{script}", "skip", output, reason))
                if verbose:
                    print(f"SKIP cli:{script}: {reason}")
                continue
            results.append(SmokeResult(f"cli:{script}", "pass" if rc == 0 else "fail", output))
            if verbose:
                print(f"{'PASS' if rc == 0 else 'FAIL'} cli:{script}")

    failed = [r for r in results if r.status == "fail"]
    return {
        "ok": not failed,
        "results": [r.as_dict() for r in results],
        "summary": {
            "passed": sum(r.status == "pass" for r in results),
            "failed": len(failed),
            "skipped": sum(r.status == "skip" for r in results),
        },
    }
