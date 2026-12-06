"""Verified coding, invariant-preserving bug-fix, and agentic tool-use dataset
builder for Looped Qwen3.8-27B.

Every programmatic coding item executes its test suite at build time to verify:
  1. ``buggy_code`` genuinely fails at least one test case.
  2. ``gold_code`` passes 100% of the test suite (both the newly targeted bug
     AND existing invariants, directly preventing regressions like
     ``pallets__flask-5014`` where fixing empty names broke dotted-name checks).

Each item includes:
  * ``prompt``: user coding prompt
  * ``reasoning``: concise structured ``<think>`` trace (for ``enable_thinking=True``)
  * ``answer``: clean code block or unified patch response
  * ``tests``: executable Python assertion suite for ``scripts/eval_coding.py``
  * ``entry_fn``: target callable name

Also provides ``load_external_coding_dataset(path)`` to ingest self-distilled
Qwen3.8-27B coding trajectories (from ``scripts/distill_coding_traces.py``) or
standard JSONL/Parquet coding corpora (SWE-smith, OpenCodeReasoning, KodCode).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

SPLIT_SEED = {"train": 10_000, "val": 1_010_000, "test": 2_010_000}

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "Exception": Exception,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "ord": ord,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "TypeError": TypeError,
    "zip": zip,
}


def run_code_tests(code: str, tests: str) -> bool:
    """Execute ``code`` followed by ``tests`` in a restricted namespace."""
    ns: Dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS)}
    try:
        exec(code, ns, ns)
        exec(tests, ns, ns)
        return True
    except Exception:
        return False


def _verify_pair(buggy: str, gold: str, tests: str) -> None:
    if run_code_tests(buggy, tests):
        raise AssertionError("Buggy code unexpectedly passed tests")
    if not run_code_tests(gold, tests):
        raise AssertionError("Gold code failed tests")


# ---------------------------------------------------------------------------
# Family 1: Multi-Invariant Identifier / Config Validation (Flask-5014 family)
# ---------------------------------------------------------------------------
def _gen_invariant_validator(rng: random.Random) -> dict:
    fn = rng.choice([" validate_route_name", "validate_plugin_id", "validate_namespace", "validate_metric_key"]).strip()
    forbid_char = rng.choice([".", "/", ":", "@"])
    max_len = rng.choice([16, 24, 32, 48])
    allow_dash = rng.choice([True, False])

    bug_mode = rng.choice(["missing_empty_check", "dropped_forbid_char", "off_by_one_len"])
    dash_rule = (
        f"ASCII letters, digits, or punctuation `_-./:@` EXCEPT `{forbid_char}`"
        if allow_dash
        else f"ASCII letters, digits, or punctuation `_./:@` EXCEPT `{forbid_char}` (no hyphens `-`)"
    )
    allowed_extra = "_-./:@" if allow_dash else "_./:@"

    gold_code = (
        f"def {fn}(name: str) -> str:\n"
        f"    if not isinstance(name, str):\n"
        f"        raise TypeError('name must be a str')\n"
        f"    if not name:\n"
        f"        raise ValueError('name must not be empty')\n"
        f"    if {forbid_char!r} in name:\n"
        f'        raise ValueError("name must not contain {forbid_char!r}")\n'
        f"    if len(name) > {max_len}:\n"
        f"        raise ValueError('name exceeds maximum length {max_len}')\n"
        f"    if name[0].isdigit():\n"
        f"        raise ValueError('name must not start with a digit')\n"
        f"    if not all(ch.isalnum() or ch in {allowed_extra!r} for ch in name):\n"
        f"        raise ValueError('name contains invalid characters')\n"
        f"    return name\n"
    )

    if bug_mode == "missing_empty_check":
        # Classic Flask-5014 trap: empty string crashes with IndexError on name[0]
        # or slips through; naive fix often overwrites the forbid_char guard!
        buggy_code = gold_code.replace(
            "    if not name:\n        raise ValueError('name must not be empty')\n",
            "",
        )
        issue = (
            f"Calling `{fn}('')` raises an unhandled `IndexError` instead of `ValueError`. "
            f"Fix empty-name handling without breaking any existing character, `{forbid_char}`, "
            f"leading-digit, type, or length (<= {max_len}) invariants."
        )
        thought = (
            f"1. Inspect `{fn}`: `name[0].isdigit()` is reached when `name == ''` because there is no empty-string guard.\n"
            f"2. Existing invariants to preserve: `TypeError` for non-`str`, `ValueError` if `{forbid_char!r} in name`, "
            f"`len(name) > {max_len}`, `name[0].isdigit()`, and character allowlist `{allowed_extra}`.\n"
            f"3. Add `if not name: raise ValueError(...)` right after `isinstance(name, str)` and keep all other checks intact."
        )
    elif bug_mode == "dropped_forbid_char":
        buggy_code = gold_code.replace(
            f'    if {forbid_char!r} in name:\n        raise ValueError("name must not contain {forbid_char!r}")\n',
            f'    if name.startswith({forbid_char!r}):\n        raise ValueError("name must not start with {forbid_char!r}")\n',
        )
        issue = (
            f"`{fn}` currently only rejects `{forbid_char}` at index 0, allowing internal `{forbid_char}` "
            f"characters such as `'alpha{forbid_char}beta'`. Reject `{forbid_char}` anywhere in `name` while "
            f"preserving empty-string, type, leading-digit, length (<= {max_len}), and allowlist checks."
        )
        thought = (
            f"1. The current check `name.startswith({forbid_char!r})` misses internal `{forbid_char}`.\n"
            f"2. Replace `startswith` with `{forbid_char!r} in name` while keeping empty, type, length <= {max_len}, "
            f"leading-digit, and `{allowed_extra}` allowlist checks unchanged."
        )
    else:
        buggy_code = gold_code.replace(f"len(name) > {max_len}", f"len(name) >= {max_len}")
        issue = (
            f"`{fn}` rejects valid names of exact length {max_len}. Fix the boundary condition "
            f"so length {max_len} succeeds and {max_len + 1} raises `ValueError`, preserving all other invariants."
        )
        thought = (
            f"1. `len(name) >= {max_len}` rejects names of length `{max_len}`.\n"
            f"2. Change `>=` to `>` and verify empty, `{forbid_char}`, leading-digit, type, and character rules stay intact."
        )

    dash_test = (
        f"assert {fn}('valid-item_1') == 'valid-item_1'\n"
        if allow_dash
        else f"try:\n    {fn}('bad-dash')\n    assert False\nexcept ValueError:\n    pass\n"
    )
    tests = (
        f"assert {fn}('alpha_1') == 'alpha_1'\n"
        f"assert {fn}('a' * {max_len}) == 'a' * {max_len}\n"
        f"{dash_test}"
        f"for bad in ['', 'a{forbid_char}b', '{forbid_char}abc', '9start', 'a' * {max_len + 1}, 'bad$char']:\n"
        f"    try:\n"
        f"        {fn}(bad)\n"
        f"        assert False, f'expected ValueError for {{bad!r}}'\n"
        f"    except ValueError:\n"
        f"        pass\n"
        f"try:\n"
        f"    {fn}(None)\n"
        f"    assert False\n"
        f"except TypeError:\n"
        f"    pass\n"
    )
    _verify_pair(buggy_code, gold_code, tests)
    prompt = (
        f"Fix the bug in `{fn}` described below. Preserve all existing invariants.\n\n"
        f"Issue: {issue}\n"
        f"Allowed characters: {dash_rule}.\n\n"
        f"```python\n{buggy_code}```\n\n"
        f"Return the complete corrected function inside a ```python``` block."
    )
    return {
        "task": "code_bugfix",
        "subtask": "invariant_validator",
        "entry_fn": fn,
        "prompt": prompt,
        "reasoning": thought,
        "answer": f"```python\n{gold_code}```",
        "buggy_code": buggy_code,
        "gold_code": gold_code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# Family 2: Interval Merging & Sweep-Line Boundary Bugs
# ---------------------------------------------------------------------------
def _gen_interval_bugfix(rng: random.Random) -> dict:
    touch_merges = rng.choice([True, False])
    gap = rng.choice([0, 1]) if touch_merges else -1
    fn = "merge_ranges"

    if gap >= 0:
        cond_gold = f"start <= cur_end + {gap}" if gap > 0 else "start <= cur_end"
        cond_bug = f"start < cur_end" if gap == 0 else f"start <= cur_end"
        rule_desc = (
            "touching or overlapping closed intervals `[start, end]` (`start <= prev_end`)"
            if gap == 0
            else "overlapping or adjacent integer intervals `[start, end]` where `start <= prev_end + 1`"
        )
    else:
        cond_gold = "start < cur_end"
        cond_bug = "start <= cur_end"
        rule_desc = (
            "strictly overlapping half-open intervals `[start, end)` — intervals that merely "
            "touch at `start == prev_end` MUST stay separate in this variant"
        )

    mutation_bug = rng.choice([True, False])
    gold_code = (
        f"def {fn}(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        f"    if not intervals:\n"
        f"        return []\n"
        f"    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
        f"    out: list[tuple[int, int]] = [ordered[0]]\n"
        f"    for start, end in ordered[1:]:\n"
        f"        cur_start, cur_end = out[-1]\n"
        f"        if {cond_gold}:\n"
        f"            out[-1] = (cur_start, max(cur_end, end))\n"
        f"        else:\n"
        f"            out.append((start, end))\n"
        f"    return out\n"
    )

    if mutation_bug:
        buggy_code = gold_code.replace("max(cur_end, end)", "end").replace(cond_gold, cond_bug)
        thought = (
            f"1. Two bugs exist: `{cond_bug}` violates the boundary rule ({rule_desc}; need `{cond_gold}`), "
            f"and `out[-1] = (cur_start, end)` shrinks `cur_end` when a shorter interval is nested inside `[cur_start, cur_end]`.\n"
            f"2. Use `{cond_gold}` and `max(cur_end, end)` without mutating the caller's input list."
        )
    else:
        buggy_code = gold_code.replace(cond_gold, cond_bug)
        thought = (
            f"1. Check merge predicate: rule specifies {rule_desc}, which requires `{cond_gold}` rather than `{cond_bug}`.\n"
            f"2. Ensure nested intervals `[1, 10]` + `[2, 5]` keep `max(cur_end, end) == 10` and empty input returns `[]`."
        )

    if gap == 0:
        case_specific = f"assert {fn}([(1, 3), (3, 5), (7, 9)]) == [(1, 5), (7, 9)]\n"
    elif gap == 1:
        case_specific = f"assert {fn}([(1, 3), (4, 6), (8, 9)]) == [(1, 6), (8, 9)]\n"
    else:
        case_specific = f"assert {fn}([(1, 3), (3, 5), (4, 8)]) == [(1, 3), (3, 8)]\n"

    tests = (
        f"orig = [(5, 7), (1, 10), (2, 4)]\n"
        f"snap = list(orig)\n"
        f"assert {fn}(orig) == [(1, 10)]\n"
        f"assert orig == snap\n"
        f"assert {fn}([]) == []\n"
        f"{case_specific}"
    )
    _verify_pair(buggy_code, gold_code, tests)
    prompt = (
        f"Fix `{fn}` so it merges {rule_desc}, does not mutate the caller's list, "
        f"and handles nested intervals properly.\n\n"
        f"```python\n{buggy_code}```\n\n"
        f"Return the complete corrected function inside a ```python``` block."
    )
    return {
        "task": "code_bugfix",
        "subtask": "interval_merge",
        "entry_fn": fn,
        "prompt": prompt,
        "reasoning": thought,
        "answer": f"```python\n{gold_code}```",
        "buggy_code": buggy_code,
        "gold_code": gold_code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# Family 3: Graph Topological Sort with Cycle Detection & Deterministic Order
# ---------------------------------------------------------------------------
def _gen_toposort_bugfix(rng: random.Random) -> dict:
    reverse_tie = rng.choice([False, True])
    tie_desc = "largest-first" if reverse_tie else "smallest-first"
    pick_expr = "max(ready)" if reverse_tie else "min(ready)"
    fn = " dependency_order".strip()

    gold_code = (
        f"def {fn}(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:\n"
        f"    \"\"\"Return topological order where (u, v) means u must come before v.\n"
        f"    Break ties {tie_desc} lexicographically. Raise ValueError on cycles or unknown nodes.\"\"\"\n"
        f"    node_set = set(nodes)\n"
        f"    adj: dict[str, set[str]] = {{u: set() for u in node_set}}\n"
        f"    indeg: dict[str, int] = {{u: 0 for u in node_set}}\n"
        f"    for u, v in edges:\n"
        f"        if u not in node_set or v not in node_set:\n"
        f"            raise ValueError('edge references unknown node')\n"
        f"        if v not in adj[u]:\n"
        f"            adj[u].add(v)\n"
        f"            indeg[v] += 1\n"
        f"    ready = {{u for u, d in indeg.items() if d == 0}}\n"
        f"    order: list[str] = []\n"
        f"    while ready:\n"
        f"        u = {pick_expr}\n"
        f"        ready.remove(u)\n"
        f"        order.append(u)\n"
        f"        for v in adj[u]:\n"
        f"            indeg[v] -= 1\n"
        f"            if indeg[v] == 0:\n"
        f"                ready.add(v)\n"
        f"    if len(order) != len(node_set):\n"
        f"        raise ValueError('cycle detected')\n"
        f"    return order\n"
    )

    bug_kind = rng.choice(["duplicate_edge_indeg", "missing_cycle_raise", "self_loop_miss"])
    if bug_kind == "duplicate_edge_indeg":
        # Duplicate (u, v) increments indeg[v] twice while adj[u] is a set (only decrements once!)
        buggy_code = gold_code.replace(
            "        if v not in adj[u]:\n            adj[u].add(v)\n            indeg[v] += 1\n",
            "        adj[u].add(v)\n        indeg[v] += 1\n",
        )
        thought = (
            "1. `adj[u]` is a `set`, so duplicate `(u, v)` edges are stored once in `adj[u]` "
            "but increment `indeg[v]` multiple times.\n"
            "2. During Kahn's loop, `indeg[v]` is only decremented once, never reaching 0 and falsely triggering `ValueError('cycle detected')`.\n"
            "3. Guard `indeg[v] += 1` inside `if v not in adj[u]:`, preserving unknown-node, cycle, and tie-break checks."
        )
    elif bug_kind == "missing_cycle_raise":
        buggy_code = gold_code.replace(
            "    if len(order) != len(node_set):\n        raise ValueError('cycle detected')\n",
            "",
        )
        thought = (
            "1. When a cycle exists (including self-loops `(a, a)`), `ready` empties early and `order` silently omits cycle nodes.\n"
            "2. Check `if len(order) != len(node_set): raise ValueError('cycle detected')` before returning."
        )
    else:
        wrong_pick = "min(ready)" if reverse_tie else "max(ready)"
        buggy_code = gold_code.replace(pick_expr, wrong_pick)
        thought = (
            f"1. Specification requires {tie_desc} lexicographic tie-breaking among zero-indegree nodes.\n"
            f"2. Replace `{wrong_pick}` with `{pick_expr}` while keeping duplicate-edge dedup, unknown-node check, and cycle detection."
        )

    expected_tie = "['c', 'b', 'a']" if reverse_tie else "['a', 'b', 'c']"
    expected_dag = "['a', 'c', 'b', 'd']" if reverse_tie else "['a', 'b', 'c', 'd']"
    tests = (
        f"assert {fn}(['a', 'b', 'c'], []) == {expected_tie}\n"
        f"assert {fn}(['a', 'b', 'c', 'd'], [('a', 'b'), ('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'd')]) == {expected_dag}\n"
        f"for bad_nodes, bad_edges in [(['a', 'b'], [('a', 'b'), ('b', 'a')]), (['a'], [('a', 'a')]), (['a'], [('a', 'z')])]:\n"
        f"    try:\n"
        f"        {fn}(bad_nodes, bad_edges)\n"
        f"        assert False\n"
        f"    except ValueError:\n"
        f"        pass\n"
    )
    _verify_pair(buggy_code, gold_code, tests)
    prompt = (
        f"Fix `{fn}` so it satisfies its docstring specification on duplicate edges, "
        f"cycles, unknown nodes, and {tie_desc} lexicographic tie-breaking.\n\n"
        f"```python\n{buggy_code}```\n\n"
        f"Return the complete corrected function inside a ```python``` block."
    )
    return {
        "task": "code_bugfix",
        "subtask": "toposort",
        "entry_fn": fn,
        "prompt": prompt,
        "reasoning": thought,
        "answer": f"```python\n{gold_code}```",
        "buggy_code": buggy_code,
        "gold_code": gold_code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# Family 4: Stateful Snapshot / Nested Config Aliasing Bugs
# ---------------------------------------------------------------------------
def _gen_aliasing_bugfix(rng: random.Random) -> dict:
    fn = "apply_overrides"
    sep = rng.choice([".", "/"])
    gold_code = (
        f"def {fn}(base_cfg: dict, overrides: dict[str, object]) -> dict:\n"
        f"    \"\"\"Return a new nested config dict with `{sep}`-separated path overrides applied,\n"
        f"    without mutating `base_cfg` or any nested dicts/lists inside `base_cfg`.\"\"\"\n"
        f"    def _clone(val):\n"
        f"        if isinstance(val, dict):\n"
        f"            return {{k: _clone(v) for k, v in val.items()}}\n"
        f"        if isinstance(val, list):\n"
        f"            return [_clone(x) for x in val]\n"
        f"        return val\n"
        f"\n"
        f"    out = _clone(base_cfg)\n"
        f"    for path, raw_val in overrides.items():\n"
        f"        parts = [p for p in path.split({sep!r}) if p]\n"
        f"        if not parts:\n"
        f"            raise ValueError('empty override path')\n"
        f"        cur = out\n"
        f"        for key in parts[:-1]:\n"
        f"            nxt = cur.get(key)\n"
        f"            if not isinstance(nxt, dict):\n"
        f"                nxt = {{}}\n"
        f"                cur[key] = nxt\n"
        f"            cur = nxt\n"
        f"        cur[parts[-1]] = _clone(raw_val)\n"
        f"    return out\n"
    )

    bug_type = rng.choice(["shallow_copy", "scalar_intermediate"])
    if bug_type == "shallow_copy":
        buggy_code = (
            f"def {fn}(base_cfg: dict, overrides: dict[str, object]) -> dict:\n"
            f"    \"\"\"Return a new nested config dict with `{sep}`-separated path overrides applied,\n"
            f"    without mutating `base_cfg` or any nested dicts/lists inside `base_cfg`.\"\"\"\n"
            f"    out = dict(base_cfg)\n"
            f"    for path, raw_val in overrides.items():\n"
            f"        parts = [p for p in path.split({sep!r}) if p]\n"
            f"        if not parts:\n"
            f"            raise ValueError('empty override path')\n"
            f"        cur = out\n"
            f"        for key in parts[:-1]:\n"
            f"            nxt = cur.get(key)\n"
            f"            if not isinstance(nxt, dict):\n"
            f"                nxt = {{}}\n"
            f"                cur[key] = nxt\n"
            f"            cur = nxt\n"
            f"        cur[parts[-1]] = raw_val\n"
            f"    return out\n"
        )
        thought = (
            "1. `dict(base_cfg)` only performs a shallow top-level copy, so mutating `cur[parts[-1]]` "
            "mutates nested dicts inside `base_cfg`, and assigning `raw_val` directly aliases mutable override lists/dicts.\n"
            "2. Recursively clone nested `dict` and `list` containers on both `base_cfg` and `raw_val`."
        )
    else:
        buggy_code = gold_code.replace(
            "            if not isinstance(nxt, dict):\n                nxt = {}\n                cur[key] = nxt\n",
            "            if nxt is None:\n                nxt = {}\n                cur[key] = nxt\n",
        )
        thought = (
            "1. When an existing intermediate key holds a scalar (e.g. `db: 'sqlite'`) and an override specifies "
            f"`'db{sep}port': 5432`, `nxt` is `'sqlite'` (`not None`), causing `cur[parts[-1]]` to raise `TypeError`.\n"
            "2. Check `if not isinstance(nxt, dict):` so non-dict intermediates are replaced with a fresh dict on the cloned tree."
        )

    tests = (
        f"src = {{'db': {{'host': 'localhost', 'tags': ['r1']}}, 'mode': 'fast'}}\n"
        f"ov_list = ['r2', 'r3']\n"
        f"res = {fn}(src, {{'db{sep}port': 5432, 'db{sep}tags': ov_list, 'mode{sep}sub': True}})\n"
        f"ov_list.append('mutated')\n"
        f"res['db']['host'] = 'changed'\n"
        f"assert src == {{'db': {{'host': 'localhost', 'tags': ['r1']}}, 'mode': 'fast'}}\n"
        f"assert res['db']['port'] == 5432\n"
        f"assert res['db']['tags'] == ['r2', 'r3']\n"
        f"assert res['mode'] == {{'sub': True}}\n"
        f"try:\n"
        f"    {fn}(src, {{'': 1}})\n"
        f"    assert False\n"
        f"except ValueError:\n"
        f"    pass\n"
    )
    _verify_pair(buggy_code, gold_code, tests)
    prompt = (
        f"Fix `{fn}` so nested overrides work without mutating `base_cfg` or aliasing "
        f"mutable override values, including when overriding through a scalar key.\n\n"
        f"```python\n{buggy_code}```\n\n"
        f"Return the complete corrected function inside a ```python``` block."
    )
    return {
        "task": "code_bugfix",
        "subtask": "nested_aliasing",
        "entry_fn": fn,
        "prompt": prompt,
        "reasoning": thought,
        "answer": f"```python\n{gold_code}```",
        "buggy_code": buggy_code,
        "gold_code": gold_code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# Family 5: Binary Search / Lower-Bound & Rotated / Monotonic Predicate Bugs
# ---------------------------------------------------------------------------
def _gen_binary_search_bugfix(rng: random.Random) -> dict:
    fn = "min_capacity_to_ship"
    days = rng.randint(3, 6)
    gold_code = (
        f"def {fn}(weights: list[int], max_days: int) -> int:\n"
        f"    \"\"\"Return minimum ship capacity to ship `weights` in order within `max_days`.\"\"\"\n"
        f"    if not weights or max_days <= 0:\n"
        f"        raise ValueError('weights must be non-empty and max_days > 0')\n"
        f"    if any(w <= 0 for w in weights):\n"
        f"        raise ValueError('all weights must be positive')\n"
        f"    lo = max(weights)\n"
        f"    hi = sum(weights)\n"
        f"    while lo < hi:\n"
        f"        mid = (lo + hi) // 2\n"
        f"        used_days = 1\n"
        f"        cur = 0\n"
        f"        for w in weights:\n"
        f"            if cur + w > mid:\n"
        f"                used_days += 1\n"
        f"                cur = w\n"
        f"            else:\n"
        f"                cur += w\n"
        f"        if used_days <= max_days:\n"
        f"            hi = mid\n"
        f"        else:\n"
        f"            lo = mid + 1\n"
        f"    return lo\n"
    )
    bug_variant = rng.choice(["wrong_lo_init", "greedy_reset_zero", "strict_lt_days"])
    if bug_variant == "wrong_lo_init":
        buggy_code = gold_code.replace("lo = max(weights)", "lo = min(weights)")
        thought = (
            "1. `lo = min(weights)` allows `mid < w` for heavy items; when `cur + w > mid`, `cur = w` sets `cur > mid`, "
            "under-counting required days and returning an impossible capacity `< max(weights)`.\n"
            "2. Initialize `lo = max(weights)` because every single item must fit on some day."
        )
    elif bug_variant == "greedy_reset_zero":
        buggy_code = gold_code.replace("cur = w", "cur = 0")
        thought = (
            "1. When `cur + w > mid` starts a new day (`used_days += 1`), setting `cur = 0` drops item `w`'s weight from the new day!\n"
            "2. Set `cur = w` when starting the new day, preserving `lo = max(weights)` and input validation."
        )
    else:
        buggy_code = gold_code.replace("if used_days <= max_days:", "if used_days < max_days:")
        thought = (
            "1. Using `used_days == max_days` is feasible, but `used_days < max_days` treats exact-budget schedules as infeasible (`lo = mid + 1`).\n"
            "2. Change `<` to `<=` so exact `max_days` solutions tighten `hi = mid`."
        )

    tests = (
        f"assert {fn}([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5) == 15\n"
        f"assert {fn}([3, 2, 2, 4, 1, 4], 3) == 6\n"
        f"assert {fn}([1, 10], 2) == 10\n"
        f"assert {fn}([7], 1) == 7\n"
        f"for bw, bd in [([], {days}), ([1, 2], 0), ([1, 0, 2], 2)]:\n"
        f"    try:\n"
        f"        {fn}(bw, bd)\n"
        f"        assert False\n"
        f"    except ValueError:\n"
        f"        pass\n"
    )
    _verify_pair(buggy_code, gold_code, tests)
    prompt = (
        f"Fix `{fn}` so it computes the exact minimum ship capacity across all edge cases.\n\n"
        f"```python\n{buggy_code}```\n\n"
        f"Return the complete corrected function inside a ```python``` block."
    )
    return {
        "task": "code_bugfix",
        "subtask": "binary_search_capacity",
        "entry_fn": fn,
        "prompt": prompt,
        "reasoning": thought,
        "answer": f"```python\n{gold_code}```",
        "buggy_code": buggy_code,
        "gold_code": gold_code,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# Family 6: Coding Agent / SWE-bench Retention & Tool-Framing Bank
# ---------------------------------------------------------------------------
CODING_RETENTION_ITEMS: List[Dict[str, Any]] = [
    {
        "task": "code_ret",
        "prompt": (
            "We hit `AssertionError` in `tests/test_blueprints.py::test_dotted_name_not_allowed` "
            "after editing `src/flask/blueprints.py`. Explain in 3 bullet points how to check git diff "
            "and ensure fixing empty blueprint names does not weaken the `'.' in name` invariant."
        ),
        "reasoning": (
            "1. Run `git diff src/flask/blueprints.py` to inspect how the validation guard changed.\n"
            "2. Separate the empty-name check (`if not name:`) from the dotted-name check (`if '.' in name:`).\n"
            "3. Re-run the full `tests/test_blueprints.py` file rather than only the new test."
        ),
        "answer": (
            "- Run `git diff src/flask/blueprints.py` to verify you did not replace `if '.' in name:` with `name[0] == '.'`.\n"
            "- Keep `if not name:` and `if '.' in name:` as distinct `ValueError` guards so neither weakens the other.\n"
            "- Run `pytest tests/test_blueprints.py` to confirm all pre-existing blueprint naming tests pass alongside the new empty-name test."
        ),
    },
    {
        "task": "code_ret",
        "prompt": (
            "Write a thread-safe generic LRU cache class `LRUCache` in Python 3.12 using "
            "`collections.OrderedDict` and `threading.Lock` with `get(key, default=None)` and `put(key, value)`."
        ),
        "reasoning": (
            "Use `OrderedDict.move_to_end(key)` under `with self._lock:` on both `get` hits and `put` updates, "
            "evicting via `popitem(last=False)` when `len > capacity`. Validate `capacity > 0`."
        ),
        "answer": (
            "```python\n"
            "from collections import OrderedDict\n"
            "from threading import Lock\n"
            "from typing import Generic, TypeVar\n\n"
            "K = TypeVar('K')\n"
            "V = TypeVar('V')\n\n"
            "class LRUCache(Generic[K, V]):\n"
            "    def __init__(self, capacity: int) -> None:\n"
            "        if capacity <= 0:\n"
            "            raise ValueError('capacity must be positive')\n"
            "        self.capacity = capacity\n"
            "        self._data: OrderedDict[K, V] = OrderedDict()\n"
            "        self._lock = Lock()\n\n"
            "    def get(self, key: K, default: V | None = None) -> V | None:\n"
            "        with self._lock:\n"
            "            if key not in self._data:\n"
            "                return default\n"
            "            self._data.move_to_end(key)\n"
            "            return self._data[key]\n\n"
            "    def put(self, key: K, value: V) -> None:\n"
            "        with self._lock:\n"
            "            if key in self._data:\n"
            "                self._data.move_to_end(key)\n"
            "            self._data[key] = value\n"
            "            if len(self._data) > self.capacity:\n"
            "                self._data.popitem(last=False)\n"
            "```"
        ),
    },
    {
        "task": "code_ret",
        "prompt": (
            "Write a unified diff hunk fixing `if timeout and timeout < 0:` in `client.py` "
            "so `timeout == 0.0` is accepted while negative values raise `ValueError`, "
            "and `timeout = None` skips validation."
        ),
        "reasoning": (
            "`if timeout and timeout < 0:` already skips `0.0`, wait—actually if `timeout` can be non-numeric or if "
            "explicit `timeout is not None and timeout < 0:` is clearer and avoids truthiness pitfalls on custom types."
        ),
        "answer": (
            "```diff\n"
            "--- a/client.py\n"
            "+++ b/client.py\n"
            "@@ -42,2 +42,2 @@\n"
            "-    if timeout and timeout < 0:\n"
            "+    if timeout is not None and timeout < 0:\n"
            "         raise ValueError('timeout must be non-negative')\n"
            "```"
        ),
    },
]


GENERATORS = (
    _gen_invariant_validator,
    _gen_interval_bugfix,
    _gen_toposort_bugfix,
    _gen_aliasing_bugfix,
    _gen_binary_search_bugfix,
)


def build_coding_split(
    split: str = "train",
    n_items: int = 400,
    seed: int = 0,
) -> List[dict]:
    base_seed = SPLIT_SEED[split] + seed
    rng = random.Random(base_seed)
    items: List[dict] = []
    for i in range(n_items):
        gen_fn = GENERATORS[i % len(GENERATORS)]
        sub_rng = random.Random(rng.randrange(1 << 30) + i * 31)
        items.append(gen_fn(sub_rng))
    rng.shuffle(items)
    return items


def load_external_coding_dataset(
    path: str | Path, limit: Optional[int] = None
) -> List[dict]:
    """Load external JSONL or Parquet coding traces for ``train_loop.py``.

    Supported row schemas:
      * ``{"prompt": str, "reasoning": Optional[str], "answer": str}``
      * ``{"messages": [{"role": ..., "content": ..., "reasoning_content": ...}]}``
    """
    p = Path(path)
    if not p.exists():
        return []
    raw_rows: List[dict] = []
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq

        raw_rows = pq.read_table(p).to_pylist()
    else:
        with p.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))
                    if limit is not None and len(raw_rows) >= limit:
                        break
    if limit is not None:
        raw_rows = raw_rows[:limit]

    normalized: List[dict] = []
    for r in raw_rows:
        if "messages" in r and isinstance(r["messages"], list):
            normalized.append(
                {
                    "task": r.get("task", "code_ext"),
                    "messages": r["messages"],
                    "tools": r.get("tools"),
                }
            )
        elif "prompt" in r and "answer" in r:
            normalized.append(
                {
                    "task": r.get("task", "code_ext"),
                    "prompt": r["prompt"],
                    "reasoning": r.get("reasoning"),
                    "answer": r["answer"],
                }
            )
    return normalized
