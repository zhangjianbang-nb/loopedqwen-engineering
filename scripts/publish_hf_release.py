#!/usr/bin/env python3
"""Create and populate the public HuggingFace repository `sliderforthewin/Looped-Qwen3.8-27B`."""
from __future__ import annotations

import hashlib
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "sliderforthewin/Looped-Qwen3.8-27B"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    api = HfApi()
    url = api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)
    print(f"Repo ready: {url}", flush=True)

    uploads: list[tuple[Path, str]] = [
        (ROOT / "release/HUGGINGFACE_MODEL_CARD.md", "README.md"),
        (ROOT / "runs/v3_bugopt/stage2_rlvr/ckpt_final.safetensors", "ckpt_final.safetensors"),
        (ROOT / "runs/v3_bugopt/stage2_rlvr/ckpt_final.json", "ckpt_final.json"),
        (ROOT / "runs/v3_bugopt/drafter_final/model-mtp.safetensors", "model-mtp.safetensors"),
        (ROOT / "runs/v31_recovery/ckpt_200.safetensors", "v3.1/ckpt_200.safetensors"),
        (ROOT / "runs/v31_recovery/ckpt_200.json", "v3.1/ckpt_200.json"),
        (ROOT / "plugins/looped_qwen38/zig-out/lib/liblooped_qwen38.dylib", "liblooped_qwen38.dylib"),
        (ROOT / "plugins/looped_qwen38/README.md", "mlx-serve-plugin/README.md"),
        (ROOT / "scripts/export_mlx_serve_pack.py", "export_mlx_serve_pack.py"),
    ]
    for chart in sorted((ROOT / "assets/charts").glob("0*.png")):
        uploads.append((chart, f"assets/charts/{chart.name}"))

    # Fetch existing remote hashes so unchanged multi-100MB safetensors shards aren't re-uploaded
    remote_sha: dict[str, str] = {}
    try:
        info = api.model_info(repo_id=REPO_ID, files_metadata=True)
        for sib in info.siblings or []:
            if sib.lfs and sib.lfs.get("sha256"):
                remote_sha[sib.rfilename] = sib.lfs["sha256"]
    except Exception:
        pass

    # Build SHA256SUMS
    local_sha: dict[str, str] = {}
    sums = []
    for local_p, repo_p in uploads:
        if local_p.suffix in (".safetensors", ".json", ".dylib"):
            digest = sha256_file(local_p)
            local_sha[repo_p] = digest
            sums.append(f"{digest}  {repo_p}")
    sums_path = ROOT / "runs/v3_bugopt/SHA256SUMS.hf"
    sums_path.write_text("\n".join(sums) + "\n")
    uploads.append((sums_path, "SHA256SUMS"))

    for local_p, repo_p in uploads:
        assert local_p.is_file(), f"Missing {local_p}"
        if repo_p in remote_sha and local_sha.get(repo_p) == remote_sha[repo_p]:
            print(f"Skipping {repo_p} (already up-to-date on HF, sha256={remote_sha[repo_p][:12]}...)", flush=True)
            continue
        print(f"Uploading {repo_p} ({local_p.stat().st_size / 1e6:.2f} MB)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=repo_p,
            repo_id=REPO_ID,
            repo_type="model",
        )
    print(f"SUCCESS: Published https://huggingface.co/{REPO_ID}", flush=True)


if __name__ == "__main__":
    main()
