#!/usr/bin/env python3
"""Upload a saved checkpoint (.safetensors + .json + train.jsonl) to a private HF repo."""
from __future__ import annotations

import sys
from pathlib import Path
from huggingface_hub import HfApi


def main() -> None:
    if len(sys.argv) < 4:
        print("usage: sync_ckpt_hf.py <ckpt_path> <hf_repo> <repo_prefix>", file=sys.stderr)
        sys.exit(2)
    ckpt = Path(sys.argv[1])
    hf_repo = sys.argv[2]
    prefix = sys.argv[3].strip("/")

    api = HfApi()
    for p in (ckpt, ckpt.with_suffix(".json"), ckpt.parent / "train.jsonl"):
        if p.exists() and p.is_file():
            dst = f"{prefix}/{p.name}"
            api.upload_file(path_or_fileobj=str(p), path_in_repo=dst, repo_id=hf_repo)
            print(f"[sync] Uploaded {p.name} -> {hf_repo}/{dst}", flush=True)


if __name__ == "__main__":
    main()
