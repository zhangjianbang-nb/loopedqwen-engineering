"""Deterministic test-suite runner used by ``loopq test`` and CI.

The upstream tests are a mix of plain scripts, ``unittest``, and ``pytest``.
Several compare cached vs uncached GPU kernels with tight fp32 tolerances;
those comparisons are exact on CPU but device-dependent on Metal.  The runner
therefore pins MLX tests to CPU by default (``LOOPQ_TEST_DEVICE=cpu``) and
records the exact interpreter/package environment in a JSON report.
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
from typing import Dict, List, Optional

from .config import RuntimeConfig, _git_sha, _package_version, require


@dataclass(frozen=True)
class TestSpec:
    name: str
    path: str
    suite: str
    needs: tuple[str, ...] = ()
    cpu_default: bool = False
    quality: bool = False
    model_required: bool = False
    timeout_s: int = 600
    description: str = ""


SPECS: tuple[TestSpec, ...] = (
    TestSpec(
        "engineering",
        "tests/test_engineering.py",
        "core",
        description="package/config/eval/CLI unit tests (no MLX/Torch)",
    ),
    TestSpec(
        "flash_invariants",
        "tests/test_flash_loop_invariants.py",
        "mlx",
        needs=("mlx", "mlx_lm"),
        cpu_default=True,
        description="Gate F0-F3 Flash-Next architecture/cache/autograd invariants",
    ),
    TestSpec(
        "export_pack",
        "tests/test_export_mlx_serve_pack.py",
        "mlx",
        needs=("mlx", "mlx_lm"),
        cpu_default=True,
        description="mlx-serve pack export safety tests",
    ),
    TestSpec(
        "loop_guards",
        "tests/test_loop_guards_and_compat.py",
        "torch",
        needs=("torch", "safetensors"),
        cpu_default=False,
        description="CPU-only loop guards, compat, and quantization tests",
    ),
    TestSpec(
        "qwen4_loop",
        "tests/test_qwen4_35b_loop.py",
        "torch",
        needs=("torch", "safetensors"),
        description="Qwen4-35B Open-Channel PyTorch parity tests",
    ),
    TestSpec(
        "mixed_gauges",
        "tests/test_loop_mixed_and_gauges.py",
        "quality",
        needs=("mlx", "mlx_lm"),
        cpu_default=True,
        quality=True,
        description="mixed 4/6/8-bit + G1/G2 gauge quality gate (environment-sensitive)",
    ),
    TestSpec(
        "v2_coding",
        "tests/test_v2_coding_and_speculative.py",
        "pytest",
        needs=("mlx", "mlx_lm", "pytest"),
        cpu_default=True,
        description="pytest suite for v2 coding/MTP/DFlash2/trainer",
    ),
    TestSpec(
        "v4_parity",
        "tests/test_v4_open_channel_parity.py",
        "model",
        needs=("mlx", "mlx_lm"),
        model_required=True,
        description="v4 open-channel parity (requires a checkpoint)",
    ),
    TestSpec(
        "loop_invariants",
        "tests/test_loop_invariants.py",
        "model",
        needs=("mlx", "mlx_lm"),
        model_required=True,
        description="Gate 1/2 invariants (requires a checkpoint)",
    ),
)


def _specs_for(suite: str) -> List[TestSpec]:
    if suite == "all":
        return [s for s in SPECS if not s.quality and not s.model_required]
    return [s for s in SPECS if s.suite == suite]


def _cpu_wrapper(path: Path) -> str:
    return (
        "import runpy, sys\n"
        "import mlx.core as mx\n"
        "mx.set_default_device(mx.cpu)\n"
        "path = sys.argv[1]\n"
        "sys.argv = [path]\n"
        "runpy.run_path(path, run_name='__main__')\n"
    )


def _command(spec: TestSpec, root: Path) -> List[str]:
    target = root / spec.path
    if spec.suite == "pytest":
        return [sys.executable, "-m", "pytest", str(target), "-q"]
    if spec.cpu_default and "mlx" in spec.needs:
        return [sys.executable, "-c", _cpu_wrapper(target), str(target)]
    return [sys.executable, str(target)]


def _missing(spec: TestSpec) -> List[str]:
    missing = require(spec.needs)
    if spec.model_required:
        missing.append("model-checkpoint")
    return missing


@dataclass
class TestResult:
    name: str
    status: str
    duration_s: float = 0.0
    log_path: Optional[Path] = None
    returncode: Optional[int] = None
    reason: str = ""

    def as_dict(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "name": self.name,
            "status": self.status,
            "duration_s": round(self.duration_s, 3),
        }
        if self.log_path is not None:
            payload["log"] = str(self.log_path)
        if self.returncode is not None:
            payload["returncode"] = self.returncode
        if self.reason:
            payload["reason"] = self.reason
        return payload


def run_suite(
    suite: str = "all",
    *,
    config: Optional[RuntimeConfig] = None,
    keep_going: bool = True,
    verbose: bool = True,
) -> Dict[str, object]:
    cfg = config or RuntimeConfig.load()
    specs = _specs_for(suite)
    if not specs:
        raise ValueError(f"unknown suite {suite!r}; choose core/mlx/torch/all/quality/pytest/model")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_dir = cfg.out_dir / "tests" / stamp
    log_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    if cfg.offline:
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    env.setdefault("LOOPQ_TEST_DEVICE", cfg.test_device)
    env.setdefault("LOOPQ_ROOT", str(cfg.root))

    results: List[TestResult] = []
    started = time.perf_counter()
    for spec in specs:
        missing = _missing(spec)
        if missing:
            results.append(TestResult(spec.name, "skip", reason="missing: " + ", ".join(missing)))
            if verbose:
                print(f"SKIP {spec.name}: missing {', '.join(missing)}")
            continue

        command = _command(spec, cfg.root)
        log_path = log_dir / f"{spec.name}.log"
        if verbose:
            print(f"RUN  {spec.name} ({spec.path})")
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                command,
                cwd=str(cfg.root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=spec.timeout_s,
            )
            rc = proc.returncode
            output = proc.stdout
        except subprocess.TimeoutExpired as exc:
            rc = 124
            output = (exc.stdout or "") + f"\nTIMEOUT after {spec.timeout_s}s\n"
        duration = time.perf_counter() - t0
        log_path.write_text(output, encoding="utf-8")
        status = "pass" if rc == 0 else "fail"
        results.append(
            TestResult(spec.name, status, duration_s=duration, log_path=log_path, returncode=rc)
        )
        if verbose:
            print(f"{'PASS' if rc == 0 else 'FAIL'} {spec.name} ({duration:.1f}s) -> {log_path}")
        if rc != 0 and not keep_going:
            break

    failed = [r for r in results if r.status == "fail"]
    skipped = [r for r in results if r.status == "skip"]
    report = {
        "suite": suite,
        "started_utc": stamp,
        "duration_s": round(time.perf_counter() - started, 3),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "git_sha": _git_sha(cfg.root),
        "packages": {
            name: _package_version(name)
            for name in ("mlx", "mlx-lm", "torch", "numpy", "pytest")
        },
        "config": cfg.as_dict(),
        "ok": not failed,
        "results": [r.as_dict() for r in results],
        "summary": {
            "passed": len(results) - len(failed) - len(skipped),
            "failed": len(failed),
            "skipped": len(skipped),
        },
    }
    report_path = log_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return report
