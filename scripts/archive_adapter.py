"""Snapshot any local adapter checkpoint + runtime provenance into a self-contained archive.

Use this on your Mac before starting a new experiment (or when promoting a new
winning checkpoint) so weights, sibling JSON config, training logs, SHA-256
checksums, git state, and exact launch commands are frozen together.

Examples:
    # Archive a local checkpoint into archive/local_<name>/ (kept local by .gitignore):
    python scripts/archive_adapter.py \\
      --checkpoint runs/gate4_cotret/ckpt_300.safetensors \\
      --name gate4_local_backup

    # Also publish weights + metadata JSON to a GitHub Release tag via gh:
    python scripts/archive_adapter.py \\
      --checkpoint runs/v2_coder/ckpt_2000.safetensors \\
      --name v2_coder_2000 \\
      --upload-release v2-coder-2000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_capture(*args: str) -> str:
    try:
        out = subprocess.check_output(
            ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8", errors="replace").strip()
    except Exception as exc:
        LOGGER.debug("git %s unavailable: %s", " ".join(args), exc)
        return "unknown"


def detect_versions() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in ("mlx", "mlx_lm", "pyarrow"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            info[pkg] = "not_installed"
    return info


def inspect_safetensors(path: Path) -> dict:
    try:
        import mlx.core as mx

        w = mx.load(str(path))
        return {
            "num_tensors": len(w),
            "num_parameters": int(sum(v.size for v in w.values())),
        }
    except Exception:
        return {"num_tensors": None, "num_parameters": None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to ckpt_<step>.safetensors to archive",
    )
    ap.add_argument(
        "--name",
        type=str,
        required=True,
        help="Short archive slug (written under archive/local_<name>/ by default)",
    )
    ap.add_argument(
        "--dest-dir",
        type=Path,
        default=None,
        help="Optional explicit archive destination directory",
    )
    ap.add_argument(
        "--notes",
        type=str,
        default="",
        help="Optional notes on benchmark scores or why this adapter won",
    )
    ap.add_argument(
        "--upload-release",
        type=str,
        default=None,
        metavar="TAG",
        help="Optional GitHub Release tag to create and upload .safetensors + .json via gh",
    )
    ap.add_argument(
        "--repo",
        type=str,
        default="jasontitus/loopedqwen",
        help="GitHub owner/repo when using --upload-release",
    )
    args = ap.parse_args()

    ckpt = args.checkpoint.resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    meta_src = ckpt.with_suffix(".json")
    if not meta_src.exists():
        raise FileNotFoundError(f"Sibling metadata JSON not found: {meta_src}")

    slug = args.name.removeprefix("local_")
    dest = (
        args.dest_dir.resolve()
        if args.dest_dir is not None
        else (ROOT / "archive" / f"local_{slug}")
    )
    dest.mkdir(parents=True, exist_ok=True)

    ckpt_dst = dest / ckpt.name
    meta_dst = dest / meta_src.name
    shutil.copy2(ckpt, ckpt_dst)
    shutil.copy2(meta_src, meta_dst)

    copied_extras = []
    for extra_name in ("train.jsonl", "model-mtp.safetensors", "drafter_train.jsonl"):
        cand = ckpt.parent / extra_name
        if cand.exists():
            shutil.copy2(cand, dest / extra_name)
            copied_extras.append(extra_name)

    diff_txt = git_capture("diff", "HEAD")
    if diff_txt:
        (dest / "working_tree.patch").write_text(diff_txt + "\n")

    ckpt_sha = sha256_file(ckpt_dst)
    meta_sha = sha256_file(meta_dst)
    checksum_lines = [
        f"{ckpt_sha}  {ckpt_dst.name}",
        f"{meta_sha}  {meta_dst.name}",
    ]
    for extra_name in copied_extras:
        checksum_lines.append(f"{sha256_file(dest / extra_name)}  {extra_name}")
    (dest / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n")

    meta = json.loads(meta_dst.read_text())
    schema_version = int(meta.get("version", 1))
    lc = meta.get("loop_config", {})
    default_depth = min(2, int(meta.get("T_max", lc.get("num_passes", 2))))
    tensor_stats = inspect_safetensors(ckpt_dst)
    git_head = git_capture("rev-parse", "HEAD")
    git_branch = git_capture("rev-parse", "--abbrev-ref", "HEAD")
    versions = detect_versions()
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest = {
        "name": args.name,
        "created_at_utc": created_at,
        "source_checkpoint": str(ckpt),
        "schema_version": schema_version,
        "loop_config": lc,
        "step": meta.get("step"),
        "T_max": meta.get("T_max"),
        "sha256": {ckpt_dst.name: ckpt_sha, meta_dst.name: meta_sha},
        "size_bytes": ckpt_dst.stat().st_size,
        **tensor_stats,
        "git": {
            "commit": git_head,
            "branch": git_branch,
            "dirty": bool(diff_txt),
        },
        "environment": versions,
        "notes": args.notes,
        "release_tag": args.upload_release,
    }
    (dest / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

    rel_dest = (
        dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest
    )
    default_mode_suffix = "off" if schema_version < 2 else "xhigh"
    runbook = f"""# Archived Adapter: `{args.name}`

- **Archived UTC:** `{created_at}`
- **Original path:** `{ckpt}`
- **Schema version:** `v{schema_version}` (`mode={lc.get("mode", "unknown")}`, `T_max={meta.get("T_max", "?")}`)
- **Size / params:** `{ckpt_dst.stat().st_size:,}` bytes / `{tensor_stats.get("num_parameters")}` params (`{tensor_stats.get("num_tensors")}` tensors)
- **Adapter SHA-256:** `{ckpt_sha}`
- **Metadata SHA-256:** `{meta_sha}`
- **Git commit:** `{git_head}` (branch `{git_branch}`, dirty={bool(diff_txt)})
- **Runtime:** Python `{versions["python"]}`, `mlx={versions["mlx"]}`, `mlx_lm={versions["mlx_lm"]}`
{f"- **Notes:** {args.notes}" if args.notes else ""}

## Verify Integrity

```bash
(cd "{rel_dest}" && shasum -a 256 -c SHA256SUMS)
```

## Serve Directly on `main`

```bash
MLX_MPI_LIBNAME=/nonexistent "${{LOOPQ_PY:-.mlx-venv/bin/python}}" scripts/serve_loop.py \\
  --depth {default_depth} \\
  --checkpoint "{rel_dest}/{ckpt_dst.name}" \\
  --port 9128
# Default advertised model ID: qwen38-t{default_depth}-{default_mode_suffix}
```

## Exact Code Rollback (Optional Side-by-Side Worktree)

```bash
git worktree add ../loopedqwen-{slug} {git_head}
```
"""
    (dest / "RUNBOOK.md").write_text(runbook)

    print(f"[archive] Saved self-contained bundle to {dest}")
    print(f"          {ckpt_dst.name}  sha256={ckpt_sha}")
    print(f"          {meta_dst.name}  sha256={meta_sha}")

    if args.upload_release:
        title = f"Archived adapter: {args.name} (step {meta.get('step', '?')})"
        notes = (
            f"Archived from `{ckpt.name}` at commit `{git_head[:12]}` "
            f"(schema `v{schema_version}`, `mode={lc.get('mode')}`).\n\n"
            f"- `{ckpt_dst.name}` SHA-256: `{ckpt_sha}`\n"
            f"- `{meta_dst.name}` SHA-256: `{meta_sha}`\n"
        )
        if args.notes:
            notes += f"\nNotes: {args.notes}\n"
        cmd = [
            "gh",
            "release",
            "create",
            args.upload_release,
            str(ckpt_dst),
            str(meta_dst),
            "--repo",
            args.repo,
            "--title",
            title,
            "--notes",
            notes,
        ]
        print(f"[archive] Publishing GitHub Release {args.upload_release} on {args.repo}...")
        subprocess.check_call(cmd, cwd=ROOT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
