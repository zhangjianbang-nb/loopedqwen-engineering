"""Regression tests for `scripts/export_mlx_serve_pack.py` (stdlib only, no model download).

Re-exporting over a pack made by an older exporter must not write through the
symlinks that export left behind. Older packs linked `generation_config.json`
to the base model, and `Path.write_text` follows the link, so the new
temperature=0.6 config overwrote the base model's own file.
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORTER = ROOT / "scripts" / "export_mlx_serve_pack.py"

BASE_GEN = {"do_sample": True, "temperature": 1.0, "top_k": 20, "top_p": 0.95}


def _write_safetensors(path: Path, name: str) -> None:
    header = json.dumps({name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)


def _make_base(root: Path) -> Path:
    base = root / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "temperature": 1.0}))
    (base / "generation_config.json").write_text(json.dumps(BASE_GEN))
    _write_safetensors(base / "model-00001-of-00001.safetensors", "lm_head.weight")
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}})
    )
    (base / "tokenizer.json").write_text("{}")
    return base


def _export(base: Path, ckpt: Path, out: Path) -> None:
    subprocess.run(
        [sys.executable, str(EXPORTER), "--base-model", str(base), "--checkpoint", str(ckpt),
         "--no-mtp", "--out", str(out)],
        check=True, capture_output=True, text=True,
    )


class ExportOverOldPackTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.base = _make_base(root)
        self.ckpt = root / "ckpt.safetensors"
        _write_safetensors(self.ckpt, "core_steps.0.mixer.gamma")
        self.out = root / "pack"
        self.out.mkdir()
        # What an older export left behind: generation_config.json linked to the base model.
        (self.out / "generation_config.json").symlink_to(self.base / "generation_config.json")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_base_files_untouched(self) -> None:
        before = {p.name: p.read_bytes() for p in self.base.iterdir()}
        _export(self.base, self.ckpt, self.out)
        after = {p.name: p.read_bytes() for p in self.base.iterdir()}
        self.assertEqual(before, after)

    def test_pack_files_are_real_and_tuned(self) -> None:
        _export(self.base, self.ckpt, self.out)
        for name in ("generation_config.json", "config.json", "model.safetensors.index.json"):
            self.assertFalse((self.out / name).is_symlink(), name)
        gen = json.loads((self.out / "generation_config.json").read_text())
        self.assertEqual(gen["temperature"], 0.6)
        cfg = json.loads((self.out / "config.json").read_text())
        self.assertIn("looped_qwen", cfg)
        self.assertNotIn("looped_qwen", json.loads((self.base / "config.json").read_text()))

    def test_second_export_is_stable(self) -> None:
        _export(self.base, self.ckpt, self.out)
        first = {p.name: p.read_bytes() for p in self.out.iterdir() if not p.is_symlink()}
        _export(self.base, self.ckpt, self.out)
        second = {p.name: p.read_bytes() for p in self.out.iterdir() if not p.is_symlink()}
        self.assertEqual(first, second)

    def test_stale_links_into_base_are_removed(self) -> None:
        # A drafter/ dir an older export linked before it was added to the skip list.
        (self.base / "drafter").mkdir()
        (self.out / "drafter").symlink_to(self.base / "drafter")
        # A link to a base file that no longer exists.
        (self.out / "old-shard.safetensors").symlink_to(self.base / "old-shard.safetensors")
        _export(self.base, self.ckpt, self.out)
        self.assertFalse((self.out / "drafter").is_symlink())
        self.assertFalse((self.out / "old-shard.safetensors").is_symlink())
        self.assertTrue((self.out / "tokenizer.json").is_symlink())

    def test_base_without_generation_config_drops_stale_link(self) -> None:
        (self.base / "generation_config.json").unlink()
        _export(self.base, self.ckpt, self.out)
        self.assertFalse((self.out / "generation_config.json").is_symlink())


class OutDirGuardTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base = _make_base(self.root)
        self.ckpt = self.root / "ckpt.safetensors"
        _write_safetensors(self.ckpt, "core_steps.0.mixer.gamma")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _assert_refused(self, out: Path) -> None:
        before = {p.name: p.read_bytes() for p in self.base.iterdir()}
        with self.assertRaises(subprocess.CalledProcessError) as ctx:
            _export(self.base, self.ckpt, out)
        self.assertIn("overlaps the base model dir", ctx.exception.stderr)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.base.iterdir()})
        for p in self.base.iterdir():
            self.assertFalse(p.is_symlink(), p.name)

    def test_out_is_base(self) -> None:
        self._assert_refused(self.base)

    def test_out_links_to_base(self) -> None:
        link = self.root / "pack"
        link.symlink_to(self.base)
        self._assert_refused(link)

    def test_out_inside_base(self) -> None:
        self._assert_refused(self.base / "pack")


if __name__ == "__main__":
    unittest.main()
