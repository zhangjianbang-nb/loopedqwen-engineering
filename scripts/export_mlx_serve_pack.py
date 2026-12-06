"""Create a zero-copy symlinked mlx-serve pack for Looped Qwen3.8-27B.

Works with:
  * Already-pulled `mlx-serve` packs in `~/.mlx-serve/models/` (e.g.
    `ddalcu/Qwen3.8-27B-MLX-Serve-4bit`, `-6bit`, `-8bit`, or `mlx-community/...`)
  * Already-cached HuggingFace Hub snapshots in `~/.cache/huggingface/hub/`
  * Any explicit local directory OR HuggingFace repo ID passed via `--base-model`

Uses ONLY the Python 3 standard library when wrapping a local directory with
local adapter files (so `install_mac.sh` never needs `pip` in `mlx-serve` mode),
and uses `huggingface_hub` automatically when resolving remote repo IDs.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Optional

DEFAULT_HF_ADAPTER_REPO = "sliderforthewin/Looped-Qwen3.8-27B"
VARIANT_FILES = {
    "v3.1": ("v3.1/ckpt_200.safetensors", "v3.1/ckpt_200.json"),
    "v3": ("ckpt_final.safetensors", "ckpt_final.json"),
}
DEFAULT_LOOP_CONFIG = {
    "core_start": 24,
    "core_end": 40,
    "lora_alpha": 32.0,
    "coda_lora_layers": 12,
}


def write_pack_file(path: Path, text: str) -> None:
    """Write a pack-owned file, replacing any symlink left by an older export.

    Path.write_text follows symlinks, so writing to a stale link would overwrite
    the base model's own file instead of creating the pack's copy.
    """
    if path.is_symlink():
        path.unlink()
    path.write_text(text)


def check_out_dir(out: Path, base: Path) -> None:
    """Refuse a pack dir that is, contains, or sits inside the base model dir.

    The export unlinks and relinks entries in `out`; with `out` resolving to the
    base, that deletes the base model's own weight files.
    """
    base = base.resolve()
    if out == base or base in out.parents or out in base.parents:
        raise SystemExit(
            f"Refusing to export: pack dir {out} overlaps the base model dir {base}. "
            "Pass --out (or LOOPED_QWEN_PACK_DIR) pointing at a separate directory."
        )


def remove_base_links(out: Path, base: Path) -> None:
    """Drop symlinks an earlier export made into the base dir.

    The link loop below only refreshes names the base has now and does not skip,
    so links to removed base files, or to names later added to the skip list
    (a stock `mtp`, a `drafter/`), would otherwise stay in the pack.
    """
    if not out.is_dir():
        return
    base_real = os.path.realpath(base)
    for entry in out.iterdir():
        if not entry.is_symlink():
            continue
        target = os.path.join(out, os.readlink(entry))
        # Resolve the directory part only: base entries can themselves be links (HF blobs).
        where = os.path.realpath(os.path.dirname(target))
        if os.path.realpath(target) == base_real or where == base_real or where.startswith(base_real + os.sep):
            entry.unlink()


def safetensors_keys(path: Path) -> list[str]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return sorted(k for k in hdr if k != "__metadata__")


def _mac_ram_gb() -> int:
    try:
        out = os.popen("sysctl -n hw.memsize 2>/dev/null").read().strip()
        if out:
            return int(out) // (1024**3)
    except Exception:
        pass
    return 64


def _inspect_qwen38_pack(d: Path) -> Optional[int]:
    """Return quantization bits (4, 6, 8, or 16 for bf16/fp16) if `d` is a complete,
    compatible 64-layer dense `Qwen3.8-27B` MLX directory; otherwise None.
    """
    if not d.is_dir():
        return None
    low = d.name.lower()
    if "looped" in low or "dflash" in low or "flash-next" in low or "flash_next" in low:
        return None
    cfg_path = d / "config.json"
    if not cfg_path.is_file():
        return None
    # Skip incomplete mlx-serve downloads (.partial files)
    try:
        if any(p.name.endswith(".partial") for p in d.iterdir()):
            return None
        cfg = json.loads(cfg_path.read_text())
    except Exception:
        return None

    if cfg.get("model_type") != "qwen3_5":
        return None
    if "looped_qwen" in cfg or (d / "loop_adapter.safetensors").exists():
        return None
    tc = cfg.get("text_config", cfg)
    if int(tc.get("num_hidden_layers", 0)) != 64 or int(tc.get("hidden_size", 0)) != 5120:
        return None
    if int(tc.get("num_experts", 0) or 0) > 0:
        return None

    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    if isinstance(q, dict) and q:
        mode = str(q.get("mode", "affine"))
        if mode not in ("affine", "nvfp4", "mxfp4", "mxfp8"):
            return None
        bits = int(q.get("bits", 16) or 16)
    else:
        bits = 16

    # Ensure weight shards actually exist on disk
    idx_file = d / "model.safetensors.index.json"
    if idx_file.is_file():
        try:
            idx = json.loads(idx_file.read_text())
            shards = {
                v for k, v in idx.get("weight_map", {}).items()
                if not (k == "mtp" or k.startswith("mtp.") or ".mtp." in k)
            }
            if not shards or not all((d / s).is_file() for s in shards):
                return None
        except Exception:
            return None
    elif not any(d.glob("*.safetensors")):
        return None

    return bits


def find_local_qwen38_base(preferred_bits: Optional[int] = None) -> Optional[Path]:
    """Search `~/.mlx-serve/models` and HuggingFace Hub cache for an already-installed
    Qwen3.8-27B MLX pack so existing `mlx-serve` and `mlx-lm` users download 0 GB of base weights.
    """
    candidates: list[tuple[int, int, Path]] = []  # (source_prio, bits, path)
    mlx_models = Path.home() / ".mlx-serve" / "models"
    if mlx_models.is_dir():
        for d1 in sorted(mlx_models.iterdir()):
            if not d1.is_dir():
                continue
            b1 = _inspect_qwen38_pack(d1)
            if b1 is not None:
                candidates.append((0, b1, d1.resolve()))
                continue
            for d2 in sorted(d1.iterdir()):
                b2 = _inspect_qwen38_pack(d2)
                if b2 is not None:
                    candidates.append((0, b2, d2.resolve()))

    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    hf_hub = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub")))
    if hf_hub.is_dir():
        for repo_dir in sorted(hf_hub.glob("models--*")):
            rlow = repo_dir.name.lower()
            if "qwen3.8-27b" not in rlow or "looped" in rlow or "dflash" in rlow:
                continue
            snaps = repo_dir / "snapshots"
            if not snaps.is_dir():
                continue
            for snap in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                b = _inspect_qwen38_pack(snap)
                if b is not None:
                    candidates.append((1, b, snap.resolve()))
                    break

    if not candidates:
        return None

    if preferred_bits is not None:
        exact = [c for c in candidates if c[1] == preferred_bits]
        if exact:
            exact.sort(key=lambda c: c[0])
            return exact[0][2]
        return None

    ram_gb = _mac_ram_gb()
    if ram_gb < 36:
        order = {4: 0, 6: 1, 8: 2, 16: 3}
    elif ram_gb < 48:
        order = {6: 0, 4: 1, 8: 2, 16: 3}
    else:
        order = {8: 0, 6: 1, 4: 2, 16: 3}
    candidates.sort(key=lambda c: (order.get(c[1], 9), c[0]))
    return candidates[0][2]


def default_hf_repo_for_ram(preferred_bits: Optional[int] = None) -> str:
    bits = preferred_bits
    if bits is None:
        ram_gb = _mac_ram_gb()
        bits = 4 if ram_gb < 36 else (6 if ram_gb < 48 else 8)
    if bits == 4:
        return "ddalcu/Qwen3.8-27B-MLX-Serve-4bit"
    if bits == 6:
        return "ddalcu/Qwen3.8-27B-MLX-Serve-6bit"
    return "ddalcu/Qwen3.8-27B-MLX-Serve-8bit"


def _download_hf_file(repo_id: str, filename: str, cache_dir: Optional[Path] = None) -> Path:
    try:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
        return Path(local).resolve()
    except ImportError:
        dest_root = cache_dir or (Path.home() / ".cache" / "looped-qwen" / repo_id.replace("/", "--"))
        dest = dest_root / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file():
            url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
            print(f"Downloading {url} -> {dest} ...")
            urllib.request.urlretrieve(url, dest)
        return dest.resolve()


def _resolve_base_model(spec: str, preferred_bits: Optional[int] = None) -> Path:
    if spec == "auto":
        found = find_local_qwen38_base(preferred_bits=preferred_bits)
        if found is not None:
            print(f"Reusing existing local Qwen3.8-27B install: {found}")
            return found
        spec = default_hf_repo_for_ram(preferred_bits=preferred_bits)

    cand = Path(spec).expanduser()
    if cand.is_dir() and (cand / "config.json").is_file():
        return cand.resolve()

    # Check ~/.mlx-serve/models/<org>/<repo> directly before hitting HuggingFace Hub!
    mlx_cand = Path.home() / ".mlx-serve" / "models" / spec
    if mlx_cand.is_dir() and (mlx_cand / "config.json").is_file():
        print(f"Reusing mlx-serve pulled model: {mlx_cand}")
        return mlx_cand.resolve()

    if "/" in spec and not cand.exists():
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise SystemExit(
                f"Base model '{spec}' is not yet downloaded locally, and `huggingface_hub` "
                "is not installed.\nEither pull it first with:\n"
                f"  mlx-serve pull {spec}\n"
                "or install huggingface_hub:\n"
                "  pip install huggingface_hub hf_transfer"
            ) from exc
        print(f"Resolving base model '{spec}' from HuggingFace Hub...")
        snap = snapshot_download(repo_id=spec)
        return Path(snap).resolve()

    raise FileNotFoundError(
        f"Base model directory not found (or missing config.json): {cand}\n"
        "Pass 'auto', a local MLX model directory, or a HuggingFace repo ID such as "
        "'ddalcu/Qwen3.8-27B-MLX-Serve-4bit' or 'mlx-community/Qwen3.8-27B-8bit'."
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--base-model",
        default="auto",
        help="Local MLX dir, HuggingFace repo ID, or 'auto' to reuse ~/.mlx-serve/models or HF cache (default: auto)",
    )
    ap.add_argument(
        "--bits",
        type=int,
        choices=(4, 6, 8),
        default=None,
        help="Preferred quantization bit-width when --base-model=auto (4, 6, or 8)",
    )
    ap.add_argument(
        "--probe-local",
        action="store_true",
        help="Print path to an already-installed local Qwen3.8-27B pack if found (exit 0) or exit 1",
    )
    ap.add_argument(
        "--checkpoint",
        "--adapter",
        dest="checkpoint",
        default=None,
        help="Path to adapter .safetensors (if omitted, auto-downloads --variant from --adapter-repo)",
    )
    ap.add_argument(
        "--variant",
        choices=sorted(VARIANT_FILES.keys()),
        default="v3.1",
        help="Public adapter variant to auto-download when --checkpoint is omitted (default: v3.1)",
    )
    ap.add_argument(
        "--adapter-repo",
        default=DEFAULT_HF_ADAPTER_REPO,
        help=f"HuggingFace adapter repository (default: {DEFAULT_HF_ADAPTER_REPO})",
    )
    ap.add_argument(
        "--mtp",
        default=None,
        help="Path to calibrated BF16 model-mtp.safetensors (auto-downloaded unless --no-mtp)",
    )
    ap.add_argument(
        "--no-mtp",
        action="store_true",
        help="Skip attaching the calibrated BF16 MTP speculative drafter",
    )
    ap.add_argument(
        "--num-passes",
        type=int,
        default=3,
        help="Default recurrent core passes T in config.json (1..8; default: 3 with LoopCD=0.15)",
    )
    ap.add_argument(
        "--mtp-pre-norm",
        dest="mtp_pre_norm",
        action="store_true",
        default=None,
        help="Set looped_qwen.mtp_pre_norm=True in exported config.json",
    )
    ap.add_argument(
        "--no-mtp-pre-norm",
        dest="mtp_pre_norm",
        action="store_false",
        help="Set looped_qwen.mtp_pre_norm=False in exported config.json",
    )
    ap.add_argument(
        "--loop-cd-omega",
        type=float,
        default=None,
        help="LoopCD-Hidden extrapolation weight (default: 0.15 when num_passes >= 3, else 0.0)",
    )
    ap.add_argument(
        "--loop-cd-ref",
        choices=("prev", "first"),
        default="prev",
        help="LoopCD-Hidden reference pass ('prev' = m_{T-2}, 'first' = m_0; default: prev)",
    )
    ap.add_argument(
        "--out",
        default=str(Path.home() / ".mlx-serve" / "models" / "Looped-Qwen3.8-27B"),
        help="Output zero-copy pack directory (default: ~/.mlx-serve/models/Looped-Qwen3.8-27B)",
    )
    args = ap.parse_args()

    if not (1 <= int(args.num_passes) <= 8):
        ap.error(f"--num-passes must be in 1..8, got {args.num_passes}")

    if args.probe_local:
        found = find_local_qwen38_base(preferred_bits=args.bits)
        if found is not None:
            print(found)
            sys.exit(0)
        sys.exit(1)

    base = _resolve_base_model(args.base_model, preferred_bits=args.bits)
    out = Path(args.out).expanduser().resolve()
    check_out_dir(out, base)
    out.mkdir(parents=True, exist_ok=True)

    if args.checkpoint:
        ckpt = Path(args.checkpoint).expanduser().resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Adapter checkpoint not found: {ckpt}")
        meta_path = ckpt.with_suffix(".json")
    else:
        ckpt_rel, meta_rel = VARIANT_FILES[args.variant]
        print(f"Fetching {args.variant} adapter ({ckpt_rel}) from {args.adapter_repo}...")
        ckpt = _download_hf_file(args.adapter_repo, ckpt_rel)
        meta_path = _download_hf_file(args.adapter_repo, meta_rel)

    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        lc = meta.get("loop_config", meta)
    else:
        lc = dict(DEFAULT_LOOP_CONFIG)

    mtp_path: Optional[Path] = None
    if not args.no_mtp:
        if args.mtp:
            cand_mtp = Path(args.mtp).expanduser().resolve()
            if cand_mtp.is_file():
                mtp_path = cand_mtp
            else:
                print(f"Warning: --mtp file '{cand_mtp}' not found; skipping MTP sidecar.")
        elif args.checkpoint is None:
            print(f"Fetching calibrated BF16 MTP drafter (model-mtp.safetensors) from {args.adapter_repo}...")
            mtp_path = _download_hf_file(args.adapter_repo, "model-mtp.safetensors")

    # Symlink all base files except config.json, generation_config.json, index, and stock mtp/drafter dirs
    skip = {
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "model-mtp.safetensors",
        "mtp.safetensors",
        "mtp",
        "drafter",
        ".DS_Store",
    }
    remove_base_links(out, base)
    for item in sorted(base.iterdir()):
        if item.name in skip or item.name.endswith(".partial"):
            continue
        dst = out / item.name
        if dst.is_symlink() or dst.exists():
            if dst.is_dir() and not dst.is_symlink():
                continue
            dst.unlink()
        os.symlink(item, dst)

    # Write generation_config.json with Qwen3.8 thinking-mode sampler (temperature=0.6 instead of 1.0)
    base_gen = base / "generation_config.json"
    dst_gen = out / "generation_config.json"
    if base_gen.is_file():
        gen_cfg = json.loads(base_gen.read_text())
        if float(gen_cfg.get("temperature", 0.6)) >= 0.99:
            gen_cfg["temperature"] = 0.6
        write_pack_file(dst_gen, json.dumps(gen_cfg, indent=2) + "\n")
    elif dst_gen.is_symlink():
        # A link from an older export would keep serving the base sampler.
        dst_gen.unlink()

    # Symlink adapter checkpoint
    adapter_name = "loop_adapter.safetensors"
    dst_adapter = out / adapter_name
    if dst_adapter.is_symlink() or dst_adapter.exists():
        dst_adapter.unlink()
    os.symlink(ckpt, dst_adapter)

    # Symlink calibrated MTP drafter if present
    dst_mtp = out / "model-mtp.safetensors"
    has_calibrated_mtp = mtp_path is not None and mtp_path.is_file()
    if has_calibrated_mtp:
        if dst_mtp.is_symlink() or dst_mtp.exists():
            dst_mtp.unlink()
        os.symlink(mtp_path, dst_mtp)
        print(f"Linked MTP sidecar: {dst_mtp} -> {mtp_path}")
    elif dst_mtp.is_symlink() or dst_mtp.exists():
        dst_mtp.unlink()

    def _skip_weight_key(k: str) -> bool:
        if k.startswith("vision_tower.") or k.startswith("visual.") or k.startswith("model.visual."):
            return True
        if has_calibrated_mtp and (k == "mtp" or k.startswith("mtp.") or ".mtp." in k):
            return True
        return False

    # Merge model.safetensors.index.json (stripping un-loaded vision_tower.* and stock mtp.* keys)
    base_idx_path = base / "model.safetensors.index.json"
    if base_idx_path.is_file():
        idx = json.loads(base_idx_path.read_text())
        weight_map = {
            k: v
            for k, v in idx.get("weight_map", {}).items()
            if not _skip_weight_key(k)
        }
    else:
        weight_map = {}
        for sf in sorted(base.glob("*.safetensors")):
            for k in safetensors_keys(sf):
                if _skip_weight_key(k):
                    continue
                weight_map[k] = sf.name
        idx = {"metadata": {}, "weight_map": weight_map}

    adapter_keys = safetensors_keys(ckpt)
    for k in adapter_keys:
        weight_map[k] = adapter_name
    idx["weight_map"] = weight_map
    write_pack_file(out / "model.safetensors.index.json", json.dumps(idx, indent=2) + "\n")

    omega = (
        float(args.loop_cd_omega)
        if args.loop_cd_omega is not None
        else (0.15 if int(args.num_passes) >= 3 else 0.0)
    )

    mtp_pre_norm = (
        bool(args.mtp_pre_norm)
        if args.mtp_pre_norm is not None
        else bool(lc.get("mtp_pre_norm", has_calibrated_mtp))
    )

    # Write config.json with looped_qwen block (and strip vision_config so mlx-serve bills text trunk only)
    cfg = json.loads((base / "config.json").read_text())
    cfg.pop("vision_config", None)
    if isinstance(cfg.get("generation_config"), dict) and float(cfg["generation_config"].get("temperature", 0.6)) >= 0.99:
        cfg["generation_config"]["temperature"] = 0.6
    if float(cfg.get("temperature", 0.6)) >= 0.99:
        cfg["temperature"] = 0.6
    cfg["looped_qwen"] = {
        "core_start": int(lc.get("core_start", 24)),
        "core_end": int(lc.get("core_end", 40)),
        "num_passes": int(args.num_passes),
        "trained_t_max": int(lc.get("num_passes", 4)),
        "mode": str(lc.get("mode", "gated_workspace")),
        "entry_rank": int(lc.get("entry_rank", 256)),
        "mixer_rank": int(lc.get("mixer_rank", 256)),
        "per_pass_conditioning": bool(lc.get("per_pass_conditioning", True)),
        "lora_alpha": float(lc.get("lora_alpha", 32.0)),
        "coda_lora_layers": int(lc.get("coda_lora_layers", 12)),
        "mtp_pre_norm": mtp_pre_norm,
        "loop_cd_omega": omega,
        "loop_cd_ref": str(args.loop_cd_ref),
        "loop_cd_rms_match": True,
    }
    write_pack_file(out / "config.json", json.dumps(cfg, indent=2) + "\n")
    print(
        f"Exported mlx-serve pack -> {out} "
        f"(base={base.name}, {len(adapter_keys)} adapter tensors, T={args.num_passes}, cd_omega={omega}, mtp={has_calibrated_mtp})"
    )


if __name__ == "__main__":
    main()
