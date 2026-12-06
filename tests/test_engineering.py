"""Unit tests for the engineering layer (no MLX/Torch required)."""
from __future__ import annotations

# ruff: noqa: E402

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loopq.cli import main as cli_main  # noqa: E402
from loopq.config import PROJECT_ROOT, RuntimeConfig  # noqa: E402
from loopq.eval import common  # noqa: E402
from loopq.eval.runner import list_tasks, run_task  # noqa: E402


class ConfigTests(unittest.TestCase):
    def test_explicit_config_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = RuntimeConfig(
                root=Path(td),
                model=None,
                hf_bf16=None,
                out_dir=Path(td) / "runs",
                data_dir=Path(td) / "data",
                offline=True,
                test_device="cpu",
            )
            payload = cfg.as_dict()
            self.assertEqual(payload["root"], td)
            self.assertEqual(payload["test_device"], "cpu")
            self.assertTrue(cfg.issues())  # empty temp root is not a project root

    def test_relative_paths_resolve_against_root(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {}, clear=True):
                os.environ["LOOPQ_ROOT"] = td
                cfg = RuntimeConfig.load()
            self.assertEqual(cfg.root, Path(td).resolve())
            self.assertEqual(cfg.out_dir, Path(td).resolve() / "runs")

    def test_project_root_detected(self):
        self.assertTrue((PROJECT_ROOT / "looped_qwen38.py").is_file())


class EvalCommonTests(unittest.TestCase):
    def test_code_extraction_variants(self):
        fenced = "reasoning\n```python\nprint('hi')\n```\n"
        self.assertEqual(common.extract_code_block(fenced, thinking=False), "print('hi')")
        self.assertIsNone(common.extract_code_block("no close  thinking\ncode", thinking=True))
        self.assertEqual(
            common.extract_code_block("def solve():\n    return 1", thinking=False),
            "def solve():\n    return 1",
        )
        self.assertIsNone(
            common.extract_code_block("class Solution: pass", thinking=False, match="startswith")
        )
        self.assertEqual(
            common.extract_code_block(
                "class Solution: pass",
                thinking=False,
                accept=("def ", "class Solution"),
                match="contains",
            ),
            "class Solution: pass",
        )

    def test_number_canonicalisation(self):
        cases = {
            "1,234.500": "1234.5",
            "007": "7",
            "-0": "0",
            "-1.50": "-1.5",
            "+12": "12",
            "0.0": "0",
        }
        for raw, expected in cases.items():
            self.assertEqual(common.canonical_number(raw), expected, raw)

    def test_final_number_extraction(self):
        self.assertEqual(common.extract_final_number("42", style="direct"), "42")
        self.assertEqual(
            common.extract_final_number("work\n#### 1,234\n", style="cot"), "1234"
        )
        self.assertIsNone(common.extract_final_number("unclosed  thinking 42", thinking=True))
        self.assertEqual(common.gold_number("steps\n#### 42"), "42")

    def test_choice_and_graph_answers(self):
        self.assertEqual(common.extract_choice("Answer: C"), "C")
        self.assertIsNone(common.extract_choice("no letter"))
        parsed = common.parse_graph_answer("work\nFinal Answer: [a, b, c]")
        self.assertEqual(parsed, {"a", "b", "c"})
        self.assertEqual(common.score_graph_answer({"a", "b"}, {"a", "b"}), (1.0, 1.0, 1.0))
        self.assertEqual(common.score_graph_answer(None, {"a"}), (0.0, 0.0, 0.0))
        precision, recall, f1 = common.score_graph_answer({"a"}, {"a", "b"})
        self.assertAlmostEqual(precision, 1.0)
        self.assertAlmostEqual(recall, 0.5)
        self.assertAlmostEqual(f1, 2 / 3)

    def test_pass_at_k(self):
        self.assertAlmostEqual(common.pass_at_k(10, 2, 1), 0.2)
        self.assertEqual(common.pass_at_k(10, 0, 1), 0.0)
        self.assertEqual(common.pass_at_k(1, 1, 1), 1.0)
        self.assertGreaterEqual(common.pass_at_k(10, 2, 5), common.pass_at_k(10, 2, 1))

    def test_bootstrap_ci_is_deterministic(self):
        values = [0.0, 1.0, 1.0, 1.0, 0.0]
        first = common.bootstrap_ci(values, n_boot=200, seed=7)
        second = common.bootstrap_ci(values, n_boot=200, seed=7)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])
        self.assertTrue(0.0 <= first[0] <= 1.0 and 0.0 <= first[1] <= 1.0)

    def test_jsonl_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rows.jsonl"
            rows = [{"i": 1, "ok": True}, {"i": 2, "ok": False}]
            self.assertEqual(common.write_jsonl(path, rows), 2)
            self.assertEqual(list(common.read_jsonl(path)), rows)
            summary = common.summarize(rows)
            self.assertEqual(summary["n"], 2)
            self.assertAlmostEqual(summary["mean"], 0.5)


class CliTests(unittest.TestCase):
    def test_doctor_json(self):
        self.assertEqual(cli_main(["doctor", "--json"]), 0)

    def test_config_json(self):
        self.assertEqual(cli_main(["config", "--json"]), 0)

    def test_eval_list(self):
        self.assertEqual(cli_main(["eval", "list"]), 0)
        names = {task["name"] for task in list_tasks()}
        self.assertIn("gsm8k", names)
        self.assertIn("mmlu", names)


class RunnerTests(unittest.TestCase):
    def test_dry_run_writes_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = RuntimeConfig(
                root=PROJECT_ROOT,
                model=None,
                hf_bf16=None,
                out_dir=Path(td),
                data_dir=PROJECT_ROOT / "data",
                offline=True,
                test_device="cpu",
            )
            run = run_task("gsm8k", ["--help"], config=cfg, dry_run=True)
            self.assertTrue(run.metadata_path.is_file())
            metadata = json.loads(run.metadata_path.read_text())
            self.assertEqual(metadata["task"], "gsm8k")
            self.assertEqual(metadata["args"], ["--help"])
            self.assertTrue(metadata["dry_run"])


if __name__ == "__main__":
    unittest.main()
