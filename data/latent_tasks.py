"""Deterministic synthetic latent-reasoning tasks + retention prompt bank.

Splits are keyed by disjoint seed offsets: train=0, val=1_000_000, test=2_000_000.

Each item is a dict:
    {"task": "A"|"B"|"C"|"ret", "prompt": str, "answer": str|None}

Targets are direct answers (no chain of thought).  The prompt never contains
the answer; `answer` is a short normalized string.
"""

from __future__ import annotations

import io
import random
from typing import List, Optional

SPLIT_SEED = {"train": 0, "val": 1_000_000, "test": 2_000_000}


# --------------------------------------------------------------------------- A
def gen_trace(rng: random.Random, difficulty: str = "easy") -> dict:
    """Multi-step Python state tracing; answer = printed output.

    easy: 2-4 ops, no aliasing/while, simple final expression (base ~30-50%).
    hard: 4-8 ops incl. list aliasing and while loops (base ~0%).
    """
    easy = difficulty == "easy"
    a = rng.randint(1, 9)
    b = [rng.randint(0, 5) for _ in range(3)]
    d = {rng.choice("xyz"): rng.randint(0, 5) for _ in range(2)}
    lines = [f"a = {a}", f"b = {b}", f"d = {d}"]
    n_ops = rng.randint(2, 4) if easy else rng.randint(4, 8)
    kinds = ["for", "if", "append", "mod"] if easy else [
        "for", "if", "append", "dict", "alias", "while", "mod"
    ]
    for _ in range(n_ops):
        kind = rng.choice(kinds)
        if kind == "for":
            k = rng.randint(2, 4)
            step = rng.randint(1, 3)
            body = rng.choice(
                [
                    "a = a + i",
                    "a = a + i * {s}".format(s=step),
                    "b.append(a + i)",
                    "a = a - i",
                ]
            )
            lines.append(f"for i in range({k}):")
            lines.append(f"    {body}")
        elif kind == "if":
            c = rng.randint(1, 5)
            lines.append(f"if a % {c} == 0:")
            lines.append(f"    a = a + {rng.randint(1, 4)}")
            lines.append("else:")
            lines.append(f"    a = a - {rng.randint(1, 3)}")
        elif kind == "append":
            lines.append(f"b.append(a + {rng.randint(0, 4)})")
        elif kind == "dict":
            key = rng.choice("xyz")
            lines.append(f"d['{key}'] = d.get('{key}', 0) + a")
        elif kind == "alias":
            lines.append("c = b")
            lines.append(f"c.append({rng.randint(0, 9)})")
            lines.append(f"b[0] = b[0] + {rng.randint(1, 3)}")
        elif kind == "while":
            lines.append("j = 0")
            lines.append("while j < 3:")
            lines.append("    a = a + j")
            lines.append("    j = j + 1")
        else:
            m = rng.choice([5, 7, 9, 11])
            lines.append(f"a = (a * {rng.randint(2, 4)} + {rng.randint(1, 5)}) % {m}")

    exprs = ["a", "a + len(b)", "a + sum(b)", "a - len(b)"] if easy else [
        "a + len(b)",
        "a + sum(b)",
        "a + d.get('x', 0) + d.get('y', 0) + d.get('z', 0)",
        "a * 100 + len(b)",
        "sum(b) + len(d)",
        "a + b[0] + b[-1]",
    ]
    expr = rng.choice(exprs)
    lines.append(f"print({expr})")
    code = "\n".join(lines)
    buf = io.StringIO()
    exec(code, {"__builtins__": {"range": range, "len": len, "sum": sum}, "print": lambda *x: buf.write(" ".join(map(str, x)))})
    answer = buf.getvalue().strip()
    prompt = (
        "Trace the Python code exactly and give the printed output.\n"
        "```python\n" + code + "\n```\n"
        "Reply with only the printed value."
    )
    return {"task": "A", "prompt": prompt, "answer": answer}


# --------------------------------------------------------------------------- B
def gen_graph(rng: random.Random) -> dict:
    """Directed graph BFS distance or pointer-chain walk."""
    if rng.random() < 0.5:
        n = rng.randint(8, 16)
        edges = set()
        for u in range(n):
            for _ in range(rng.randint(1, 2)):
                v = rng.randrange(n)
                if v != u:
                    edges.add((u, v))
        edges = sorted(edges)
        s, t = rng.sample(range(n), 2)
        adj = {u: [] for u in range(n)}
        for u, v in edges:
            adj[u].append(v)
        dist = {s: 0}
        frontier = [s]
        while frontier:
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            frontier = nxt
        answer = str(dist.get(t, -1))
        edge_txt = ", ".join(f"{u}->{v}" for u, v in edges)
        prompt = (
            f"Directed graph with nodes 0..{n-1}. Edges: {edge_txt}.\n"
            f"What is the shortest path length from node {s} to node {t}? "
            "Reply with an integer, or -1 if unreachable."
        )
        return {"task": "B", "prompt": prompt, "answer": answer}

    n = rng.randint(10, 20)
    perm = list(range(n))
    rng.shuffle(perm)
    nxt = {perm[i]: perm[i + 1] for i in range(n - 1)}
    start = perm[0]
    hops = rng.randint(3, 8)
    cur = start
    for _ in range(hops):
        if cur not in nxt:
            break
        cur = nxt[cur]
    chain = ", ".join(f"{k}->{v}" for k, v in nxt.items())
    prompt = (
        f"Follow the pointer map: {chain}.\n"
        f"Start at node {start} and follow next {hops} times. Which node do you end on? "
        "Reply with the node number only."
    )
    return {"task": "B", "prompt": prompt, "answer": str(cur)}


# --------------------------------------------------------------------------- C
def gen_register(rng: random.Random, difficulty: str = "easy") -> dict:
    """Modular register machine; answer = final value of one register."""
    easy = difficulty == "easy"
    mod = rng.choice([7, 11, 13] if easy else [11, 13, 17, 19, 23])
    regs = {f"r{i}": rng.randrange(mod) for i in range(3)}
    lines = [f"Start: r0={regs['r0']}, r1={regs['r1']}, r2={regs['r2']} (all arithmetic mod {mod})."]
    n_ops = rng.randint(4, 7) if easy else rng.randint(6, 12)
    kinds = ["add", "mul", "sub", "mod"] if easy else ["add", "mul", "xor", "mod", "sub"]
    for i in range(1, n_ops + 1):
        dst = rng.choice(["r0", "r1", "r2"])
        kind = rng.choice(kinds)
        k = rng.randint(1, mod - 1)
        if kind == "add":
            desc = f"{dst} = ({dst} + {k}) % {mod}"
            regs[dst] = (regs[dst] + k) % mod
        elif kind == "mul":
            desc = f"{dst} = ({dst} * {k}) % {mod}"
            regs[dst] = (regs[dst] * k) % mod
        elif kind == "xor":
            desc = f"{dst} = ({dst} ^ {k}) % {mod}"
            regs[dst] = (regs[dst] ^ k) % mod
        elif kind == "mod":
            desc = f"{dst} = ({dst} % {k}) % {mod}"
            regs[dst] = (regs[dst] % k) % mod
        else:
            desc = f"{dst} = ({dst} - {k}) % {mod}"
            regs[dst] = (regs[dst] - k) % mod
        lines.append(f"{i}. {desc}")
    target = rng.choice(["r0", "r1", "r2"])
    prompt = "\n".join(lines) + f"\nWhat is the final value of {target}? Reply with an integer."
    return {"task": "C", "prompt": prompt, "answer": str(regs[target])}


# --------------------------------------------------------------------------- retention
RETENTION_PROMPTS = [
    'Reply with a JSON object only: set the tool "search" query to "mlx quantized matmul" and limit to 5.',
    'Call the weather tool for Paris in Celsius. Output only the JSON tool call.',
    'Emit a JSON object with keys "name" and "args" for a tool named "read_file" reading /etc/hosts.',
    'Return a JSON array of three tool-call objects that: list the cwd, then read README.md, then run pytest.',
    'Write a Python one-liner that reverses a list named xs in place.',
    'Write a Python function `clamp(x, lo, hi)` with no imports.',
    'Fix this Python line: `if x = 3:`',
    'What does `len({"a": 1, "b": 2})` evaluate to?',
    'Explain in one sentence why `a = b` does not copy a list in Python.',
    'Write a regex that matches a lowercase hex color like #a1b2c3.',
    'Write a SQL query selecting the 10 newest rows from a table `events` ordered by `ts`.',
    'Give the git command to stage all modified tracked files.',
    'Give the shell command to count lines in every .py file under src/.',
    'What HTTP status code means "created"?',
    'Write a JSON schema requiring an integer field "count" with minimum 0.',
    'Output only the JSON: {"ok": true, "items": []}',
    'Write a Python snippet that reads a JSON file path from argv[1] and prints the "id" field.',
    'Name the Python exception raised by int("x").',
    'Write a one-line Python expression that flattens [[1,2],[3]] one level.',
    'Write a TypeScript type for an object with a string `id` and optional number `score`.',
    'Give the curl command to POST {"a":1} as JSON to http://localhost:8000/x.',
    'What is the time complexity of binary search on a sorted array of n items?',
    'Write a Python context manager skeleton using contextlib.contextmanager.',
    'Convert 0b101101 to decimal.',
    'Write a bash test that succeeds only if file out.txt exists and is non-empty.',
    'Give the Docker command to run image app:latest interactively with a shell.',
    'Write a Python dataclass with fields name: str and count: int = 0.',
    'Write a JSON object describing a function schema named "add" with two integer args a and b.',
    'Output only the JSON tool call to delete key "tmp" from bucket "b1".',
    'Write a Python list comprehension selecting even numbers from range(20).',
    'What does `dict.get("k", 0)` return when "k" is absent?',
    'Write the pytest assertion that checks two lists are equal.',
    'Give the command to create a new git branch named feat/x and switch to it.',
    'Write a Python snippet to atomically write text to a file via a temp file and os.replace.',
    'Return only JSON: {"tool": "http_get", "args": {"url": "https://example.com"}}',
    'Write a Python generator yielding the Fibonacci numbers indefinitely.',
    'Explain the difference between `is` and `==` in one sentence.',
    'Write a minimal FastAPI route returning {"ok": true} at GET /health.',
    'Write a shell pipeline that prints the 5 largest files in the current directory.',
    'Output only JSON: {"error": "not_found", "code": 404}',
]


# --------------------------------------------------------------------------- build
def build(
    split: str,
    n_per_task: int,
    seed: int = 0,
    tasks=("A", "B", "C"),
    difficulty: str = "easy",
) -> List[dict]:
    base = SPLIT_SEED[split] + seed
    items: List[dict] = []
    for t_i, task in enumerate(tasks):
        rng = random.Random(base + 17 * (t_i + 1))
        for idx in range(n_per_task):
            diff = (
                ("easy" if idx % 2 == 0 else "hard")
                if difficulty == "mixed"
                else difficulty
            )
            if task == "A":
                items.append(gen_trace(rng, diff))
            elif task == "B":
                items.append(gen_graph(rng))
            elif task == "C":
                items.append(gen_register(rng, diff))
            elif task == "ret":
                items.append(
                    {"task": "ret", "prompt": rng.choice(RETENTION_PROMPTS), "answer": None}
                )
    random.Random(base + 999).shuffle(items)
    return items


def build_train(
    n_per_task: int = 400,
    seed: int = 0,
    retention_frac: float = 0.2,
    difficulty: str = "mixed",
):
    items = build("train", n_per_task, seed, difficulty=difficulty)
    n_ret = int(len(items) * retention_frac / (1 - retention_frac))
    items += build("train", n_ret, seed + 555, tasks=("ret",))
    random.Random(seed + 1234).shuffle(items)
    return items


if __name__ == "__main__":
    import json
    import sys

    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    for task in ("A", "B", "C"):
        print(f"\n===== {task} =====")
        for it in [x for x in build(split, n) if x["task"] == task][:n]:
            print(it["prompt"])
            print("ANSWER:", it["answer"])
            print("-" * 60)
