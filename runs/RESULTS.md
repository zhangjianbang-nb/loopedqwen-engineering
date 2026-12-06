# Looped Qwen3.8-27B — Results

Question: does looping improve quality on an external eval, and what is the best
number of loops?

## Answer

- **On this checkpoint, looping improves direct-answer and zero-shot GSM8K with native thinking off.**
  - Direct answer (no scratchpad): 40.0% -> **59.0%** (+19 pp) at T=2.
  - 0-shot CoT (no exemplars): 80.0% -> **91.1%** (n=45 paired); 70.0% -> 90.0% (n=20).
  - 5-shot CoT (saturated, base 98%): 98.0% -> 95.0% (-3 pp).
  - MMLU-redux knowledge (228 items, 57 subjects): 82.0% -> **84.7%** at T=2,
    85.1% at T=3 (+2.6 / +3.1 pp).
- **T=2 is the best tested operating point on these runs**, not a general optimum.
  T=3/T=4 tie T=2 on direct GSM8K at higher cost; T=3 gains one item on MMLU-redux.
- The gain is a loop effect, not an adapter effect: the same checkpoint at T=1
  reproduces the base exactly (40/100 direct, 39/50 CoT), and the zero-gate
  ablation at T=2/T=3 returns to 40/100 direct (`runs/gate3/gsm8k_ablate.log`).

## Host / model

| item | value |
|---|---|
| host | Apple M1 Ultra, 128 GB, macOS 27.2.1 |
| python / mlx | 3.13.2 / mlx 0.32.2, mlx-lm 0.31.3 |
| base | `models/Qwen3.8-27B-8bit` (local 8-bit MLX quant, ~29 GB) |
| layers | 64, hidden 5120, 4-layer hybrid cycle (3x Gated DeltaNet + 1x Gated Full Attn) |
| split | prelude 0..23, core 24..39, coda 40..63 |
| trainable | 21,544,960 params (FP32 mixers, gates, per-pass LoRA, coda LoRA) |

Baseline (Gate 0): prefill 150.3 tok/s, decode 19.6 tok/s, peak 27.3 GB, thinking off.

## Invariants

- Gate 1 identity parity (61-token prompt): T=1/2/3 at zero-init produce the base logits bit-exactly
  (and behaviorally: T=1 = base on both GSM8K protocols after training).
- Gate 2A cache parity (T=3, perturbed adapters, 32 greedy steps, cached vs full
  prefix): looped max |dlogit| 0.97 / mean 0.31 / argmax agreement 32/33.
  The stock 8-bit model shows the same floor (max 0.84 / mean 0.29) from
  quantized kernel paths. The 1e-2 absolute target was not met; the
  looped-vs-stock comparison is a diagnostic, not a pass of that target.
- Gate 2B: prefix-cached prelude vs uncached full forward at 128 tokens:
  loss diff 0.0 and grad max diff 0.0 at seq 320 and seq 512; at seq 1024 the
  max grad diff was 0.177 and the 5-step memory run did not complete.
  176 trainable tensors, zero zero-gradients, zero non-finite gradients.
- Peak training memory: 72.4 GB at seq 320 / T=3 in the first run; the CoT-retention
  run (seq 320, T=2 retention + T=1 reference) peaked at 108 GB. This exceeds the
  85 GB guardrail; it completed without OOM but did use swap. See caveats.

## Training

`train_loop.py`, 300 steps, AdamW, lr 1e-4 (gates/mixers) / 3e-5 (LoRA),
cosine + 5% warmup, grad clip 1.0, seq 320, deep supervision w=[0.35,0.65]
for T=3 (higher weight on deeper passes), 20% retention steps.

Two checkpoints:
- `runs/gate3/ckpt_300.safetensors` - 1200 task + 300 tool-framing retention items.
- `runs/gate4_cotret/ckpt_300.safetensors` - adds 200 disjoint GSM8K-train CoT
  traces as retention sequences, KL over the last 192 tokens against the frozen
  T=1 logits. This is the recommended checkpoint.

## GSM8K

Historical runs: greedy, native thinking off, permissive last-number extraction.
Numbers in these tables are the original scores, not the strict regrade below.

### Direct answer (no scratchpad)

| arm | acc | s/item | tok/item |
|---|---|---|---|
| base T=1 | 40.0 (40/100) | 1.12 | 2.4 |
| loop T=1 | 40.0 (40/100) | 0.75 | 2.4 |
| **loop T=2** | **59.0 (59/100)** | 1.02 | 3.3 |
| loop T=3 | 59.0 (59/100) | 2.50 | 3.3 |
| loop T=4 | 59.0 (59/100) | 1.94 | 3.3 |
| loop T=2, gates zeroed (gate3 ckpt) | 40.0 (40/100) | 0.91 | 2.4 |
| loop T=3, gates zeroed (gate3 ckpt) | 40.0 (40/100) | 1.18 | 2.4 |

### 0-shot CoT (no exemplars)

| arm | acc | s/item | tok/item |
|---|---|---|---|
| base T=1 | 78.0 (39/50) | 45.3 | 379.7 |
| base T=1 (same 45 items as below) | 80.0 (36/45) | 45.3 | 379.7 |
| loop T=2 (gate3 ckpt) | 66.7 (30/45) | 2.26 | 9.8 |
| loop T=3 (gate3 ckpt) | 62.2 (28/45) | 3.97 | 16.0 |
| loop T=4 (gate3 ckpt) | 60.0 (27/45) | 2.53 | 4.7 |
| **loop T=2 (gate4 ckpt, n=20)** | **90.0 (18/20)** | 49.7 | 358.8 |
| loop T=3 (gate4 ckpt, n=20) | 85.0 (17/20) | 58.1 | 362.5 |
| **loop T=2 (gate4 ckpt, n=45)** | **91.1 (41/45)** | 52.7 | 345.6 |

Paired on the same 20 items: base 14/20 -> T=2 18/20, 4 flips up, 0 down.
The gate3 checkpoint suppressed CoT entirely (9.8 tok/item); the CoT-retention
retrain restored it (358.8 tok/item) and improved accuracy.

#### Native thinking comparison audit

The old CoT stop heuristic stopped eight tokens after any `####` marker. With
native thinking on, all 45 base responses mentioned the format in the
scratchpad and were cut off before `</think>`. The resulting `3/45` in
`runs/gate4/base_think/gsm8k_cot.jsonl` is **invalid**.

The current evaluator generates to EOS or the cap and ignores the native
scratchpad. It requires a final `#### <number>` line for CoT or a standalone
number for direct answers. It records stop reason, decode length, and wall time.

- Strict regrade of the historical thinking-off arms: base 35/45, T=2 41/45
  (7 wins, 1 loss; exact paired two-sided p=0.0703). These responses were still
  generated with the old stopping rule.
- Corrected base pilot: 5/6 on the first six questions with native `xhigh`
  and a 512-token cap (one cap hit). Archived T=2 native off: 6/6 with
  visible CoT, 5/6 with a direct-answer prompt. Those archived runs used
  different stopping rules, so neither is a controlled comparison.

Matched rerun: first 45 items, greedy, base native `xhigh` and T=2 native
off with the same CoT prompt and 1024-token cap. T=2 direct uses its original
prompt and 12-token cap, so it compares different operating points.

| arm | correct | s/item | tokens/item | cap hits |
|---|---|---|---|---|
| stock base, native `xhigh` | 41/45 | 41.86 | 333.0 | 4 |
| T=2, native off, direct | 27/45 | 1.59 | 3.2 | 0 |
| T=2, native off, visible CoT | 44/45 | 57.27 | 366.8 | 1 |

Base log originally prints 40/45. Item 24 ended with `#### 26.00`, equal to
gold `26`; numeric normalization now counts it correctly without relaxing
the final-answer requirement. All 41 uncapped base responses were correct
under that check. Against T=2 direct, base wins 17 paired items and loses
3. With the matched CoT prompt and token cap, T=2 wins three items, loses
none, and takes 37% longer on this host. All three gains were base cap
hits; the fourth cap hit was shared. This is a bounded-budget result on
45 items (exact paired two-sided p=0.25), not a general accuracy lead.

### 5-shot CoT (public protocol)

| arm | acc | s/item | tok/item |
|---|---|---|---|
| base T=1 | 98.0 (98/100) | 15.6 | 109.4 |
| loop T=2 (gate3 ckpt) | 97.0 (97/100) | 17.4 | 78.8 |
| loop T=2 (gate4 ckpt) | 95.0 (95/100) | 20.6 | 98.7 |

Paired: 3 flips down, 0 up. Two are genuine wrong final answers, one is a
`####` with the value omitted. At 98% saturation this is a 3-item trade.

### Synthetic latent tasks (in-distribution, gate3 ckpt)

T=1 15.6%, T=2 37.8%, T=3 41.1%, T=4 54.4% - depth keeps paying on the task
family the loop was trained on. Not an external benchmark; included as a
sensitivity check.

### MMLU-redux (228 items, 57 subjects, greedy, thinking off)

| arm | acc | s/item | paired vs base |
|---|---|---|---|
| base T=1 | 82.0 (187/228) | 1.28 | - |
| loop T=1 | 82.0 (187/228) | 1.29 | 0 up / 0 down |
| **loop T=2** | **84.7 (193/228)** | 1.74 | +9 / -3 |
| loop T=3 | 85.1 (194/228) | 2.11 | +9 / -2 |

T=3 vs T=2 is +2/-1 items - noise. T=1 is item-for-item identical to base,
so the adapters are inert at one pass on a second benchmark as well.

## Verdict on loop count

| T | direct | 0-shot CoT | 5-shot | MMLU | s/item (direct) | direct acc/s |
|---|---|---|---|---|---|---|
| 1 | 40.0 | 80.0 | 98.0 | 82.0 | 0.75 | 53.3 |
| 2 | **59.0** | **91.1** | 95.0 | 84.7 | 1.02 | **57.8** |
| 3 | 59.0 | 85.0 | - | 85.1 | 2.50 | 23.6 |
| 4 | 59.0 | - | - | - | 1.94 | 30.4 |

0-shot CoT column: base 36/45, T=2 41/45, T=3 17/20 (paired subsets).

T=2 leads on the direct-answer accuracy / wall-time tradeoff within these
historical runs and on 0-shot CoT accuracy. At 5-shot CoT it loses three items.
On MMLU-redux, T=3 gains a net one item over T=2. None of this establishes
the best depth for graph traversal, web research, or software engineering.

## Caveats

- 0-shot CoT: n=45 paired for T=2 (`runs/gate4_cot0_T2_n45.log`), n=20 for T=3.
  Direct and 5-shot arms are n=100.
- The gate4 training run peaked at 108 GB, above the 85 GB guardrail. Cause:
  retention steps hold the T-pass graph and a full T=1 reference forward on a
  320-token CoT sequence. It completed but used swap; a seq-256 retrain or a
  precomputed reference would bring it under budget.
- 8-bit base: all parity checks are judged against the stock model's own
  numeric floor, not against absolute 1e-2.

## External depth benchmarks

- [GraphWalks BFS](https://huggingface.co/datasets/openai/graphwalks):
  `scripts/eval_graphwalk.py` uses the published prompt and set-F1 scoring.
  In the short-context diagnostic (seed 0, eight rows, 1,304–2,771 prompt
  tokens, native thinking off), stock base hit the 192-token cap on all
  eight items before emitting a `Final Answer:` line. The 0 F1 is a
  budget-limited result, not evidence about BFS ability or loop depth.
  The sweep was stopped before collecting a matched set of loop arms.
  At 1,536 output tokens on two original prompts, base, T=1, and T=2
  all solved row 448 exactly and hit the cap before a final answer on
  row 424 (mean F1 0.50). Base and T=1 emitted identical text on both.
  Independent directed shortest-path BFS reproduced the published gold
  on all eight diagnostic rows. The local tokenizer and model cap is 262,144
  tokens; measure prompt plus generation length and peak memory before
  attempting 256K. Next official prompt tiers are ~5.6K, ~11.2K, and ~22.4K
  tokens with this tokenizer.
- [DeepSearchQA](https://huggingface.co/datasets/google/deepsearchqa) and
  [BrowseComp](https://openai.com/index/browsecomp/): use shared search and
  page retrieval, fixed agent budgets, and an independent grader. Closed-book
  scores would not test the browsing claim.
- [SWE-bench Verified](https://swe-bench.com/guides/evaluation/): use the same
  agent and instances at each depth, network-isolated containers, and the
  official patch/test grader. Verify one ordinary bugfix end to end before
  sweeping depths. Docker Desktop now runs, but stock gBench cannot bind
  its agent relay to the VM's `172.17.0.1` bridge gateway from macOS.

### GraphWalks BFS answer-only pilot

Same eight official short rows, greedy, native thinking off, 256 output
tokens. `--answer-only` replaces the instruction to show step-by-step
reasoning; scoring is unchanged. This is not the published protocol.

| Arm | Mean F1 | Exact | Parsed | Cap hits | s/item |
|---|---|---|---|---|---|
| Base | 0.000 | 0/8 | 0/8 | 8 | 45.47 |
| T=1 | 0.000 | 0/8 | 0/8 | 8 | 47.28 |
| T=2 | 0.271 | 0/8 | 8/8 | 0 | 32.32 |
| T=3 | 0.378 | 1/8 | 8/8 | 0 | 39.08 |
| T=4 | 0.341 | 0/8 | 8/8 | 0 | 44.16 |

Base and T=1 emitted identical text on all eight rows. T=2–4 completed
more often and earned partial credit; base never reached its final answer
under this cap. The entire T=3 gain over T=2 came from row 431, so this
pilot does not establish a preferred depth or a traversal advantage over
a baseline allowed to finish. On original prompt 448, base was exactly
correct while it ran out of tokens under the short answer-only cap.
Next: use fixed original-prompt rows at the ~5.6K tier and an output
budget calibrated for baseline completion before comparing depth again.

### Python endpoint: original GraphWalks BFS prompts

```bash
source env.sh
MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" scripts/serve_loop.py --depth 0 --port 9129
MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" scripts/serve_loop.py --depth 2 --port 9128
```

Run these in separate terminals. `MLX_MPI_LIBNAME` disables MPI discovery for
these single-process runs; MLX 0.32.2 otherwise aborts if it picks up Homebrew
MPICH instead of Open MPI. The adapter uses mlx-lm 0.31.3 server hooks, binds
only to loopback, and exposes fixed model IDs through `/v1/models`. Stock IDs
are `qwen38-base-off` and `qwen38-base-xhigh`; a loop server at `--depth N`
exposes `qwen38-tN-off`.

Paired rows 435 and 459 (seed 7, one original BFS prompt each from the 4K and
7K character buckets), about 2.8K and 5.6K prompt tokens. Greedy, 2,048
completion tokens per item including native reasoning. Published final node
set F1; native reasoning is not scored.

| Arm | Mean F1 | Exact | Cap hits | Mean completion tokens |
|---|---:|---:|---:|---:|
| Stock, thinking off | 1.000 | 2/2 | 0 | 289.5 |
| Stock, thinking xhigh | 1.000 | 2/2 | 0 | 391.5 |
| T=2, thinking off | 1.000 | 2/2 | 0 | 314 |

All three solved both rows. T=2 used 20% fewer completion tokens than stock
xhigh, but this is not a compute or latency comparison: T=2 does more work
per token and other pilot work overlapped the requests. Per-item records and
dataset hash: `runs/python_bench_pilot/graphwalks_bfs.jsonl`.

### SWE-bench Verified: Flask one-instance diagnostic

`pallets__flask-5014`, pinned Verified dataset at
`78f471bf655a3137b2e8a75af1501690ec009ec3`. Model commands ran in separate
official task images with no network, host mounts, or Docker socket. The
local scaffold grants six shell calls, 1,600 total generation tokens and
450 per turn, greedy across arms. It is not the stock gBench agent;
grading uses the official SWE-bench v5.0.2 test harness.

| Arm | Verified resolved | Grader errors |
|---|---:|---:|
| Stock, thinking off | 1/1 | 0 |
| Stock, thinking xhigh | 1/1 | 0 |
| T=2, thinking off | 0/1 | 0 |

The outer pilot deadline interrupted T=2 after it used all six shell
calls. The patch was recovered from its sandbox and graded unchanged.
It rejected empty names but stopped rejecting internal dots, failing
`tests/test_blueprints.py::test_dotted_name_not_allowed`. Predictions,
test logs and official grading reports: `runs/python_bench_pilot/swe_grade/`.

### Live web diagnostic

Stock gBench preflight requires `GEMINI_API_KEY` or `GEMINI_API_KEYS` for
DeepSearchQA and BrowseComp. Its BrowseComp runner does not provide browsing
tools to the model. The local diagnostic instead grants all arms four calls
to shared public search and page retrieval and a 1,280-token total
generation budget (400 per turn), greedy. Scores below are manual exact
matches against the published answers, not official judge scores.

| Row | Stock off | Stock xhigh | T=2 off |
|---|---|---|---|
| DeepSearchQA 331 | No completed answer (4 calls) | No completed answer (4 calls) | No completed answer (4 calls) |
| BrowseComp 308 | No completed answer (4 calls) | No completed answer (0 calls) | Exact match (4 calls) |

All five unfinished responses hit the per-turn cap. Stock xhigh was still
reasoning before its first BrowseComp search. T=2 used 387 generation
tokens across its four calls and final answer. This shows a difference
under the tested cap on one item, not a BrowseComp accuracy advantage
at a budget that lets all arms finish. Traces: `runs/python_bench_pilot/`.

### Higher-cap web depth sweep

Repeat DeepSearchQA row 331 and BrowseComp row 308 at stock off, stock
xhigh, and T=1–4 off. Keep the tool definitions, greedy decoding, and
four-call research budget; raise generation to 2,048 tokens per turn and
6,144 per item. This is a paired cap diagnostic, not a leaderboard run.

With stock and T=2 serving as above, run:

```bash
source env.sh
.gbench-venv/bin/python -u scripts/eval_web_sweep.py --model-python "$LOOPQ_PY"
```

The runner starts one additional depth on port 9130 when needed. It reads
the pinned CSVs from `runs/python_bench_pilot/inputs/` and reuses available
matching tool responses from the pilot. For new calls, relay each
`runs/python_bench_sweep/web_tools/<id>.request` to live public search
(four hits, 650-token result budget) or reader text (lines 1–85), then
atomically write the response as `<id>.result` in that directory. Restart
the same command to resume from completed turns and rows. Model answers
are graded separately against the published answer, not fed to the model.

| Arm | DeepSearchQA 331 | Tokens | BrowseComp 308 | Tokens | BrowseComp elapsed (s) |
|---|---|---:|---|---:|---:|
| Stock off | Wrong set | 1,542 | No date | 1,012 | 277.3 |
| Stock xhigh | Capped, no final | 2,857 | Capped before search | 2,048 | 353.2 |
| T=1 off | Wrong set | 1,542 | No date | 1,012 | 275.0 |
| T=2 off | Wrong set | 1,049 | Exact | 387 | 173.3 |
| T=3 off | Wrong set | 1,015 | Exact | 387 | 217.7 |
| T=4 off | Wrong set | 955 | Exact | 387 | 262.1 |

T=1 and stock off produced byte-identical final responses on both rows.
T=2–4 issued the same BrowseComp searches and read the same sources.
The [retrieved biography](https://www.anbg.gov.au/biography/richardson-john.html)
contains the published date, 13 June 1852. T=2 was the shallowest and
fastest successful arm on that item; the wall times include tool calls.
Stock xhigh consumed its entire BrowseComp turn in native reasoning;
this does not estimate xhigh accuracy with a configuration that lets it
reach the search tools. No arm matched the published DeepSearchQA set,
`{London, East}`. Traces: `runs/python_bench_sweep/`.

The reader returns only the start of each page in this run. In the
DeepSearchQA traces, stock off and T=2 tried to request later lines of
the two source pages after using all four tool calls. Treat results on
that row as end-to-end agent/tool scores, not evidence that the model
could not solve it given the relevant tables.

### Expanded search-first web pilot

Paired stock xhigh vs. T=2 off with the same four-call tool budget,
8,192 generation tokens per turn, and 16,384 per item. Both arms receive
the same instruction to call `search_web` before trying to solve the
problem. This changes the protocol as well as the cap; it is not a
token-cap-only comparison with the first sweep.

The sample includes both previous rows plus three additional zero-based
rows per dataset, drawn with `random.Random(19).sample` against the
same pinned downloads:

- BrowseComp: 308 (repeat), 88, 1065, 247.
- DeepSearchQA: 331 (repeat), 693, 44, 803.

```bash
source env.sh
.gbench-venv/bin/python -u scripts/eval_web_sweep.py \
  --output runs/python_bench_expanded --item browsecomp:308 \
  --arm base-xhigh --arm t2-off --turn-cap 8192 --total-cap 16384 \
  --search-first --model-python "$LOOPQ_PY"
```

Replace `--item` with any of the listed rows and use the same live tool
relay with the new output directory. On BrowseComp 308, stock xhigh
made its first two searches after 321 generated tokens; the previous
protocol capped it before it searched.

First pair (BrowseComp 308): both arms used all four calls. Stock xhigh
stopped after 7,374 generated tokens with no final answer. T=2 used 514
tokens and answered `1852`, missing the day and month. Neither matches
`13 June 1852`. The previous T=2 instruction produced different searches
and the exact date; changing the prompt can affect retrieval.

Second pair (BrowseComp 88): xhigh consumed all 8,192 first-turn tokens
without searching. T=2 used four searches and returned a no-answer claim;
the published answer is `Letter of affinity`. The higher cap and
search-first prompt enabled search on row 308, but not on every row.

On DeepSearchQA 331, xhigh used four calls but did not submit a region set;
T=2 submitted the wrong set. On DeepSearchQA 693, both arms matched the
published treatment set (xhigh 1,821 tokens; T=2 622).

## Artifacts

- wrapper: `looped_qwen38.py`
- training: `train_loop.py`
- eval: `scripts/eval_gsm8k.py` (jsonl per item in `runs/<tag>/gsm8k_cot.jsonl`)
- BFS: `scripts/eval_graphwalk.py`, `runs/gate4/graphwalks_bfs_terse/graphwalks_bfs.jsonl`
- invariants: `tests/test_loop_invariants.py`, `runs/gate12/`
- checkpoints: `runs/gate3/ckpt_300.safetensors`, `runs/gate4_cotret/ckpt_300.safetensors`
- logs: `runs/gate3/*.log`, `runs/gate4_*.log`
