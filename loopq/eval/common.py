"""Shared, dependency-free evaluation primitives.

Historically every ``scripts/eval_*.py`` reimplemented answer extraction,
normalisation, JSONL writing, and confidence intervals.  Keeping those
routines in one module makes the evaluators comparable and unit-testable
without loading MLX or a 27B checkpoint.
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code_block(
    text: str,
    thinking: bool,
    *,
    accept: Sequence[str] = ("def ",),
    match: str = "startswith",
) -> Optional[str]:
    """Extract the last fenced Python block, else a plausible bare snippet.

    ``match`` controls the bare-snippet acceptance rule:
      * ``startswith`` – snippet must start with one of ``accept`` (legacy
        ``eval_coding.py`` behaviour);
      * ``contains`` – snippet must contain one of ``accept`` (legacy
        ``eval_public_coding.py`` behaviour).
    """
    if "</think>" in text:
        _, _, body = text.rpartition("</think>")
    elif thinking or "</think>" in text:
        return None
    else:
        body = text

    blocks = CODE_BLOCK_RE.findall(body)
    if blocks:
        return blocks[-1].strip()

    stripped = body.strip()
    if match == "startswith":
        return stripped if stripped.startswith(tuple(accept)) else None
    if match == "contains":
        return stripped if any(token in stripped for token in accept) else None
    raise ValueError(f"unknown match mode: {match!r}")


# ---------------------------------------------------------------------------
# Numeric answers (GSM8K-style)
# ---------------------------------------------------------------------------

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUM_RE = re.compile(NUMBER)
COT_ANSWER = re.compile(rf"^[ \t]*####[ \t]+({NUMBER})[ \t]*$", re.MULTILINE)


def canonical_number(text: str) -> str:
    """Normalise ``1,234.500`` / ``007`` / ``-0`` to a stable answer string."""
    whole, _, fraction = text.replace(",", "").lstrip("+-").partition(".")
    whole = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    if fraction:
        whole += "." + fraction
    return "-" + whole if text.startswith("-") and whole != "0" else whole


def extract_final_number(
    text: str,
    *,
    style: str = "direct",
    thinking: bool = False,
    capped: bool = False,
) -> Optional[str]:
    """Extract a GSM8K answer from a decoded completion."""
    _, close, answer = text.rpartition("</think>")
    if not close:
        if thinking or " thinking" in text:
            return None
        answer = text
    if " thinking" in answer:
        return None
    if capped and not answer.endswith("\n"):
        answer = answer.rpartition("\n")[0]
    if style == "direct":
        match = NUM_RE.fullmatch(answer.strip())
        return canonical_number(match.group()) if match else None
    matches = COT_ANSWER.findall(answer)
    return canonical_number(matches[-1]) if matches else None


def gold_number(answer: str) -> str:
    return canonical_number(answer.split("####")[-1].strip())


# ---------------------------------------------------------------------------
# Multiple-choice answers (MMLU-style)
# ---------------------------------------------------------------------------

LETTER_RE = re.compile(r"\b([ABCD])\b")


def extract_choice(text: str, letters: str = "ABCD") -> Optional[str]:
    pattern = re.compile(rf"\b([{re.escape(letters)}])\b")
    match = pattern.search(text.upper())
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# Set answers (GraphWalks-style)
# ---------------------------------------------------------------------------


def parse_graph_answer(response: str) -> Optional[set[str]]:
    line = response.rsplit("\n", 1)[-1]
    if "Final Answer:" not in line:
        return None
    match = re.search(r"\[.*\]", line)
    if not match:
        return None
    return {part.strip() for part in match.group(0)[1:-1].split(",") if part.strip()}


def score_graph_answer(
    predicted: Optional[set[str]], gold: set[str]
) -> Tuple[float, float, float]:
    if predicted is None:
        return 0.0, 0.0, 0.0
    if not predicted and not gold:
        return 1.0, 1.0, 1.0
    overlap = len(predicted & gold)
    precision = overlap / len(predicted) if predicted else 0.0
    recall = overlap / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if overlap else 0.0
    return precision, recall, f1


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021).

    ``n`` samples, ``c`` correct, ``k`` draws.  Returns 1.0 when there are not
    enough incorrect samples to fill the draw.
    """
    if n < 1 or k < 1 or c < 0:
        raise ValueError("n, k must be positive and c non-negative")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = []
    n = len(values)
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[max(0, int((alpha / 2) * n_boot) - 1)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


# ---------------------------------------------------------------------------
# JSONL helpers
# ---------------------------------------------------------------------------


def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def append_jsonl(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(rows: Iterable[Dict[str, Any]], *, key: str = "ok") -> Dict[str, Any]:
    """Aggregate per-item rows into a compact result payload."""
    materialised: List[Dict[str, Any]] = [
        row for row in rows if not row.get("summary")
    ]
    values = [1.0 if row.get(key) else 0.0 for row in materialised]
    lo, hi = bootstrap_ci(values)
    return {
        "n": len(values),
        "mean": sum(values) / len(values) if values else 0.0,
        "ci95": [lo, hi],
    }
