"""``loopq`` command line interface.

Subcommands:
  doctor   environment/dependency/path health report
  config   resolved runtime configuration
  test     deterministic offline test suites
  smoke    import and ``--help`` smoke checks
  eval     unified evaluator dispatch
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from . import __version__
from .config import RuntimeConfig, doctor, dumps
from .eval.runner import TASKS, list_tasks, run_task
from .smoke import run_smoke
from .testing import run_suite


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loopq",
        description="Engineering entry point for the Looped Qwen project.",
    )
    parser.add_argument("--version", action="version", version=f"loopq {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="check Python, packages, paths, and git state")
    p_doctor.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    p_config = sub.add_parser("config", help="print resolved runtime configuration")
    p_config.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    p_test = sub.add_parser("test", help="run deterministic offline tests")
    p_test.add_argument(
        "--suite",
        default="all",
        choices=["core", "mlx", "torch", "pytest", "quality", "model", "all"],
        help="test suite to run (default: all deterministic non-quality suites)",
    )
    p_test.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_test.add_argument("--fail-fast", action="store_true", help="stop at first failure")

    p_smoke = sub.add_parser("smoke", help="import and CLI --help smoke checks")
    p_smoke.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_smoke.add_argument("--imports-only", action="store_true")
    p_smoke.add_argument("--cli-only", action="store_true")

    p_eval = sub.add_parser("eval", help="dispatch an evaluator")
    eval_sub = p_eval.add_subparsers(dest="eval_command", required=True)
    eval_sub.add_parser("list", help="list evaluator tasks")
    p_run = eval_sub.add_parser("run", help="run an evaluator")
    p_run.add_argument("task", choices=sorted(TASKS))
    p_run.add_argument("args", nargs=argparse.REMAINDER, help="arguments passed to the evaluator")
    p_run.add_argument("--dry-run", action="store_true", help="print the command without running")

    return parser


def _print_report(report: dict, as_json: bool) -> int:
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for key in ("suite", "ok", "summary", "report_path"):
            if key in report:
                print(f"{key}: {report[key]}")
        for result in report.get("results", []):
            print(f"  {result['status']:4s} {result['name']} {result.get('reason', '')}")
    return 0 if report.get("ok") else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    cfg = RuntimeConfig.load()

    if args.command == "doctor":
        report = doctor(cfg)
        if args.json:
            print(dumps(report))
        else:
            print(f"Python      : {report['python']} ({report['executable']})")
            print(f"Platform    : {report['platform']} [{report['machine']}]")
            print(f"Git SHA     : {report['git_sha'] or 'n/a'}")
            print("Packages    :")
            for name, version in report["packages"].items():
                print(f"  {name:12s} {version or 'not installed'}")
            print("Paths       :")
            for key in ("root", "model", "out_dir", "data_dir"):
                print(f"  {key:12s} {report['config'][key]}")
            if report["issues"]:
                print("Issues      :")
                for issue in report["issues"]:
                    print(f"  - {issue}")
            else:
                print("Issues      : none")
        return 0

    if args.command == "config":
        payload = cfg.as_dict()
        print(dumps(payload) if args.json else "\n".join(f"{k}: {v}" for k, v in payload.items()))
        return 0

    if args.command == "test":
        report = run_suite(
            args.suite,
            config=cfg,
            keep_going=not args.fail_fast,
            verbose=not args.json,
        )
        return _print_report(report, args.json)

    if args.command == "smoke":
        report = run_smoke(
            config=cfg,
            include_imports=not args.cli_only,
            include_cli=not args.imports_only,
            verbose=not args.json,
        )
        return _print_report(report, args.json)

    if args.command == "eval":
        if args.eval_command == "list":
            for task in list_tasks():
                print(f"{task['name']:14s} {task['script']:36s} {task['description']}")
            return 0
        run = run_task(
            args.task,
            args.args[1:] if args.args and args.args[0] == "--" else args.args,
            config=cfg,
            dry_run=args.dry_run,
        )
        print(f"\n{run.task}: rc={run.returncode} duration={run.duration_s:.1f}s")
        print(f"log: {run.log_path}")
        print(f"metadata: {run.metadata_path}")
        return 0 if run.ok else run.returncode

    parser.error("unhandled command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
