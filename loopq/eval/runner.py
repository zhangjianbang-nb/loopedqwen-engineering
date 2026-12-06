"""Unified evaluation dispatcher.

The historical evaluators remain standalone scripts (they depend on MLX,
pyarrow, checkpoints, and benchmark files).  This module gives them one
consistent entry point, output directory convention, and metadata sidecar
without rewriting their numerics.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..config import RuntimeConfig, _git_sha, _package_version

# task name -> (script relative to repo root, human description)
TASKS: Dict[str, tuple[str, str]] = {
    "gsm8k": ("scripts/eval_gsm8k.py", "GSM8K exact-match"),
    "mmlu": ("scripts/eval_mmlu.py", "MMLU-redux multiple choice"),
    "coding": ("scripts/eval_coding.py", "paired coding + invariant preservation"),
    "public_coding": ("scripts/eval_public_coding.py", "HumanEval+/LiveCodeBench v6"),
    "graphwalk": ("scripts/eval_graphwalk.py", "OpenAI GraphWalks BFS"),
    "synth": ("scripts/eval_synth.py", "synthetic latent tasks"),
    "web_sweep": ("scripts/eval_web_sweep.py", "deep research web sweep"),
    "hard18": ("scripts/eval_hard18_and_bonsai.py", "Hard-18 mixed suite"),
    "m2_depth": ("scripts/eval_m2_depth_grid.py", "M2 depth grid"),
    "lowbit": ("scripts/eval_lowbit_loop_post.py", "low-bit post-training eval"),
    "concurrency": ("scripts/eval_24gb_mini_concurrency.py", "24 GB concurrency"),
}


@dataclass
class EvalRun:
    task: str
    command: List[str]
    returncode: int
    duration_s: float
    log_path: Path
    metadata_path: Path

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def list_tasks() -> List[Dict[str, str]]:
    return [
        {"name": name, "script": script, "description": desc}
        for name, (script, desc) in sorted(TASKS.items())
    ]


def _stream_process(command: Sequence[str], cwd: Path, env: Dict[str, str], log_path: Path) -> int:
    """Run a subprocess, teeing stdout/stderr to the console and a log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        return proc.wait()


def run_task(
    task: str,
    args: Sequence[str] = (),
    *,
    config: Optional[RuntimeConfig] = None,
    dry_run: bool = False,
) -> EvalRun:
    """Dispatch one evaluator with a stable output/metadata convention."""
    cfg = config or RuntimeConfig.load()
    if task not in TASKS:
        raise KeyError(f"unknown eval task {task!r}; choose from {sorted(TASKS)}")
    script, _ = TASKS[task]
    script_path = cfg.root / script
    if not script_path.is_file():
        raise FileNotFoundError(script_path)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = cfg.out_dir / "evals" / task / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    metadata_path = run_dir / "run.json"

    command = [sys.executable, str(script_path), *args]
    env = dict(os.environ)
    if cfg.offline:
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("LOOPQ_ROOT", str(cfg.root))
    if cfg.model:
        env.setdefault("LOOPQ_MODEL", str(cfg.model))

    metadata = {
        "task": task,
        "script": script,
        "args": list(args),
        "command": command,
        "cwd": str(cfg.root),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "git_sha": _git_sha(cfg.root),
        "packages": {
            name: _package_version(name) for name in ("mlx", "mlx-lm", "torch", "numpy", "pyarrow")
        },
        "config": cfg.as_dict(),
        "started_utc": stamp,
    }

    if dry_run:
        print(" ".join(command))
        metadata.update({"returncode": None, "duration_s": 0.0, "dry_run": True})
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return EvalRun(task, command, 0, 0.0, log_path, metadata_path)

    started = time.perf_counter()
    try:
        rc = _stream_process(command, cfg.root, env, log_path)
    except subprocess.TimeoutExpired:
        rc = 124
    duration = time.perf_counter() - started
    metadata.update(
        {
            "returncode": rc,
            "duration_s": round(duration, 3),
            "log": str(log_path),
            "ok": rc == 0,
        }
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return EvalRun(task, command, rc, duration, log_path, metadata_path)
