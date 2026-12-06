"""Central runtime configuration for the Looped Qwen project.

Every path and environment switch used by the CLI, test runner, and evaluation
dispatcher is resolved here.  Existing scripts keep their historical defaults,
but new entry points should go through :class:`RuntimeConfig` instead of
reading ``os.environ`` ad hoc.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _expand(value: str | os.PathLike[str], root: Path) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return path if path.is_absolute() else (root / path)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True)
class RuntimeConfig:
    """Resolved project configuration.

    ``LOOPQ_ROOT`` overrides the repository root (useful for installed
    packages); all relative paths are resolved against it.
    """

    root: Path
    model: Optional[Path]
    hf_bf16: Optional[Path]
    out_dir: Path
    data_dir: Path
    offline: bool = True
    test_device: str = "cpu"

    @classmethod
    def load(cls, root: str | os.PathLike[str] | None = None) -> "RuntimeConfig":
        resolved_root = _expand(
            root or os.environ.get("LOOPQ_ROOT") or PROJECT_ROOT, PROJECT_ROOT
        ).resolve()

        model_raw = os.environ.get("LOOPQ_MODEL") or os.environ.get("BASE_MODEL")
        if model_raw:
            model = _expand(model_raw, resolved_root)
        else:
            candidate = resolved_root / "models" / "Qwen3.8-27B-8bit"
            model = candidate if candidate.exists() else None

        hf_raw = os.environ.get("HF_BF16")
        hf_bf16 = _expand(hf_raw, resolved_root) if hf_raw else None

        out_dir = _expand(os.environ.get("LOOPQ_OUT", "runs"), resolved_root)
        data_dir = _expand(os.environ.get("LOOPQ_DATA", "data"), resolved_root)
        return cls(
            root=resolved_root,
            model=model,
            hf_bf16=hf_bf16,
            out_dir=out_dir,
            data_dir=data_dir,
            offline=_env_bool("LOOPQ_OFFLINE", True),
            test_device=os.environ.get("LOOPQ_TEST_DEVICE", "cpu").strip().lower(),
        )

    def apply_offline_env(self) -> None:
        """Apply the offline switches expected by MLX/Transformers loaders."""
        if self.offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    def ensure_output_dir(self) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self.out_dir

    def issues(self) -> List[str]:
        """Non-fatal configuration warnings, suitable for ``loopq doctor``."""
        problems: List[str] = []
        if self.model is None:
            problems.append(
                "No model checkpoint configured. Set LOOPQ_MODEL/BASE_MODEL or "
                "place a checkpoint at models/Qwen3.8-27B-8bit."
            )
        elif not self.model.exists():
            problems.append(f"Configured model path does not exist: {self.model}")
        if not (self.root / "looped_qwen38.py").is_file():
            problems.append(f"Project root does not look like loopedqwen: {self.root}")
        return problems

    def as_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["root"] = str(self.root)
        payload["model"] = str(self.model) if self.model else None
        payload["hf_bf16"] = str(self.hf_bf16) if self.hf_bf16 else None
        payload["out_dir"] = str(self.out_dir)
        payload["data_dir"] = str(self.data_dir)
        return payload


def _git_sha(root: Path) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def doctor(config: Optional[RuntimeConfig] = None) -> Dict[str, Any]:
    """Collect environment, dependency, and repository health information."""
    cfg = config or RuntimeConfig.load()
    packages = {
        name: _package_version(name)
        for name in ("mlx", "mlx-lm", "torch", "numpy", "transformers", "safetensors", "pyarrow", "pytest")
    }
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_sha": _git_sha(cfg.root),
        "packages": packages,
        "config": cfg.as_dict(),
        "issues": cfg.issues(),
    }


def require(modules: Iterable[str]) -> List[str]:
    """Return the subset of ``modules`` that cannot be imported."""
    import importlib.util

    missing = []
    for name in modules:
        try:
            if importlib.util.find_spec(name) is None:
                missing.append(name)
        except (ImportError, ValueError):
            missing.append(name)
    return missing


def dumps(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)
