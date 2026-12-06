# Looped Qwen3.8 v1 benchmark scorecard

This scorecard covers the v1 Gate 4 checkpoint, not the v2 architecture. It supersedes the in-progress web snapshot in the [handoff](../HANDOFF.md#current-web-run-and-how-to-continue). `T=2 off` repeats the 16-layer core with native thinking disabled; stock xhigh uses native thinking. The two modes differ in more than loop depth, and equal token limits do not imply equal compute.

## Completed v1 comparisons

| Evaluation | Stock xhigh | T=2 off | Scope |
|---|---:|---:|---|
| GSM8K, matched visible CoT | 41/45 | 44/45 | 1,024-token cap; all three T=2-only wins were stock cap hits. |
| GraphWalks BFS | 2/2 | 2/2 | Original prompts, two context strata; stock thinking off also 2/2. |
| SWE-bench Verified | 1/1 | 0/1 | `pallets__flask-5014`; official grader on patches from the local agent. Stock thinking off also passed. |
| BrowseComp | 0/4 | 1/4 | Expanded search-first web pilot, manual scalar match. |
| DeepSearchQA | 1/4 | 2/4 | Same pilot, manual exact-set match. |

The [experiment results](RESULTS.md) describe the earlier runs and separate protocols. The SWE score is for one instance, not a benchmark-wide result.

## Expanded search-first web pilot

Eight paired items: four per suite, including one repeat per suite from the [earlier depth sweep](RESULTS.md#higher-cap-web-depth-sweep). Both arms decoded greedily with the same search-first instruction, four tool slots, 8,192 generation tokens per turn, and 16,384 per item. Grades use the emitted answer, not hidden reasoning; sets ignore order. This pilot did not use the official gBench grader.

| Metric | Stock xhigh | T=2 off |
|---|---:|---:|
| Exact answers | 1/8 | 3/8 |
| Items with an executed search | 5/8 | 8/8 |
| Items hitting the per-turn cap | 5/8 | 0/8 |
| Median completion tokens per item | 8,192 | 641.5 |

| Zero-based dataset row | Stock outcome | T=2 outcome | Stock tokens through first search | T=2 tokens through first search |
|---|---|---|---:|---:|
| BrowseComp 308 | Empty final (`stop`) | Year only; missing day and month | 321 | 65 |
| BrowseComp 88 | Capped before search | Claimed no answer | — | 71 |
| BrowseComp 1065 | Capped before search | Exact (`Inner Land`) | — | 38 |
| BrowseComp 247 | Capped before search | Wrong name | — | 75 |
| DeepSearchQA 331 | Stopped without a set | Wrong set | 260 | 80 |
| DeepSearchQA 693 | Exact | Exact | 161 | 124 |
| DeepSearchQA 44 | Capped mid-list | Did not verify a set | 216 | 37 |
| DeepSearchQA 803 | Capped after searching; empty final | Exact (`New Mexico`, `Wyoming`) | 700 | 70 |

First-search counts include all completion tokens through the turn that emitted the first executed search. The [16 traces](python_bench_expanded/) preserve tool replies and finish reasons; `actions` includes rejected slots, so use `trace` for executed tool calls. Stock's five cap hits split into three before search and two after search. The earlier sweep changed both the prompt and the limits relative to this one, so the pilot does not isolate the larger cap's effect. Clipped page reads also limited retrieval. Four rows per suite are enough to identify these failure modes, not to establish a general loop-depth advantage.

For the pinned inputs and live tool relay, use the [web reproduction instructions](../HANDOFF.md#resume-or-rerun-web-evaluations). Use a fresh output directory to rerun completed items; the runner skips existing results.
