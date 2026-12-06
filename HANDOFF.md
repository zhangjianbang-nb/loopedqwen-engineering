# Experiment handoff

## What the evidence supports

`T` is the number of passes through the 16-layer core (layers 24–39, zero-based). The prelude and coda still run once. `T=1` on the loop checkpoint was an identity control. `T=2 off` disables **native** model thinking; it can still produce a visible rationale when asked. `xhigh` is stock Qwen with native thinking enabled. Completion-token counts include native reasoning, but identical token caps are not compute parity: a T=2 token costs more work than a stock token.

| Evaluation | Stock xhigh | T=2 off | Interpretation |
|---|---:|---:|---|
| GSM8K, matched zero-shot visible CoT, 1,024-token cap | 41/45 | 44/45 | All three T=2 wins were stock cap hits; the other cap hit was shared. T=2 took 37% longer on this host. |
| GraphWalks BFS, original prompts, two context strata | 2/2 | 2/2 | Both exact (F1 1.0); stock thinking off also 2/2. No evidence of a depth advantage. |
| SWE-bench Verified: `pallets__flask-5014` | 1/1 | 0/1 | Stock off also passed. T=2's recovered patch regressed dotted names; scored by the official grader, but the agent and budgets were local. |
| Expanded web pilot, four completed pairs at handoff | 1/4 | 1/4 | Same DeepSearchQA success; manual grading, not official scores. Four pairs were still pending at this snapshot. |

Discard the old native-thinking GSM8K `3/45`: the stop heuristic cut off the private scratchpad before the model could answer. With matched prompting, no such stop, and strict numeric final extraction, stock scored 41/45. T=2 with a *different*, short direct-answer prompt scored 27/45 on the same items. See [full results](runs/RESULTS.md) for the earlier direct-answer, MMLU, and depth ablations, with their separate protocols.

## Current web run and how to continue

The expanded run started with four BrowseComp and four DeepSearchQA rows (zero-based), including one repeated row per suite. Both arms use greedy decoding, 8,192 generation tokens per turn, 16,384 per item, four tool slots, and the same search-first instruction. Grade the emitted answer against the published scalar or exact set, ignoring native reasoning, citation wording, and order for sets. Count search use separately from correct answers and log `length`, empty `stop`, and incomplete content separately. `actions` counts attempted tool slots, including rejected arguments; inspect `trace` for executed tools.

| Suite | Completed rows at handoff | Remaining rows | Observed behavior |
|---|---|---|---|
| BrowseComp | 308, 88 | 1065, 247 | xhigh searched after 321 tokens on 308, then stopped without a final; T=2 returned only the year. On 88, xhigh exhausted all 8,192 first-turn tokens without a search; T=2 searched but claimed the question had no answer. |
| DeepSearchQA | 331, 693 | 44, 803 | On 331 neither matched the gold set (xhigh never gave a set). Both matched 693. |

In the separate depth sweep (2,048 per turn / 6,144 per item, no added search-first prompt), T=2/3/4 all solved BrowseComp 308 with the same searches; xhigh capped before its first search. No arm solved DeepSearchQA 331. The expanded experiment changed both cap and prompt; it does not isolate the effect of a larger cap, and the higher cap did not guarantee search. The reader also clipped source pages before some needed tables. Do not interpret that as proof of a reasoning failure in isolation.

On the original Mac, the runner reuses completed files and resumes from completed turns. Live jobs and `.progress.json` are machine-local, not in this snapshot. On another machine, existing completed files are still skipped; use a different output directory to rerun completed rows or any changed protocol. Avoid running two writers against the same output directory.

## Set up a new Mac

The tested host was an Apple M1 Ultra with 128 GB unified memory. Use Python 3.13, MLX 0.32.2, and `mlx-lm` 0.31.3. From the repository root under Bash, create separate model and benchmark environments:

```bash
python3.13 -m venv .mlx-venv
.mlx-venv/bin/python -m pip install 'mlx==0.32.2' 'mlx-lm==0.31.3' 'pyarrow==26.0.1' pytest
export LOOPQ_PY="$PWD/.mlx-venv/bin/python"

python3.13 -m venv .gbench-venv
.gbench-venv/bin/python -m pip install \
  'gbench @ git+https://github.com/google-deepmind/gbench.git@d3e4283162d6c34353fa933284135d2a7ef3b9fe'
```

`env.sh` records original-host paths; it is not required in a fresh clone. Obtain the stock 8-bit model from the original host or build it from the Qwen source snapshot `Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. With that snapshot already downloaded, set `HF_BF16` to its directory and use the original 8-bit, group-size-64 conversion:

```bash
"$LOOPQ_PY" -c 'import sys; from mlx_lm.convert import convert; convert(sys.argv[1], sys.argv[2], quantize=True, q_bits=8, q_group_size=64, dtype="bfloat16")' \
  "$HF_BF16" models/Qwen3.8-27B-8bit

gh release download gate4-cotret-300 --repo jasontitus/loopedqwen \
  --pattern ckpt_300.safetensors --dir runs/gate4_cotret
printf '%s  %s\n' \
  f7d526a7866c49c729057514247589716122210e27fbe439e511cc16cb02d987 \
  runs/gate4_cotret/ckpt_300.safetensors | shasum -a 256 -c -
```

Keep the adapter with its checked-in sibling `ckpt_300.json` (architecture and `T_max=4`). The older Gate 3 adapter and base weights are not in GitHub. The model was trained in stages; Gate 4 retained visible GSM8K CoT and reached 108 GB peak during training, above the 85 GB guard. Inference and training memory numbers are not interchangeable.

In separate terminals, using the same `LOOPQ_PY`:

```bash
MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" scripts/serve_loop.py --depth 0 --port 9129
MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" scripts/serve_loop.py --depth 2 --port 9128
```

The workaround prevents this single-process MLX setup from picking up Homebrew MPICH. `curl -fsS http://127.0.0.1:9129/v1/models` should list `qwen38-base-off` and `qwen38-base-xhigh`; port 9128 lists `qwen38-t2-off`. Other fixed depths advertise `qwen38-t<N>-off`. Use `/v1/chat/completions` for tools and `/v1/detokenize` for token IDs. Native thought is returned as `reasoning_content`, separate from `content`; tool choice supports `auto` and `none`, not forced functions. The Python endpoint wraps the exact MLX loop/cache code. A native integration would need that forward/cache implementation, matching thinking and tool parsing, and parity checks before comparing scores.

### Resume or rerun web evaluations

```bash
mkdir -p runs/python_bench_pilot/inputs
curl -fL https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv \
  -o runs/python_bench_pilot/inputs/browsecomp.csv
curl -fL https://huggingface.co/datasets/google/deepsearchqa/resolve/b2623f8653065c2672de6d941fc5434cd652376c/DSQA-full.csv \
  -o runs/python_bench_pilot/inputs/deepsearchqa.csv
shasum -a 256 -c <<'EOF'
7b24471cd5b3eb2a46830a14802b5c029ea62f488ff75a0f88af7923d1454abf  runs/python_bench_pilot/inputs/browsecomp.csv
25d48dcf7efa872e5467032e8b8eedf38d301f59a252d0da95cda584baa78396  runs/python_bench_pilot/inputs/deepsearchqa.csv
EOF

set -e
for item in browsecomp:308 browsecomp:88 deepsearchqa:331 deepsearchqa:693 \
  browsecomp:1065 deepsearchqa:44 browsecomp:247 deepsearchqa:803; do
  .gbench-venv/bin/python -u scripts/eval_web_sweep.py --model-python "$LOOPQ_PY" \
    --output runs/python_bench_expanded --item "$item" --arm base-xhigh --arm t2-off \
    --turn-cap 8192 --total-cap 16384 --search-first
done
```

Use a separate terminal or OMP session to service `Web tool` messages. The runner writes `web_tools/<id>.request` with `{"name":"search_web","value":"..."}` or `{"name":"read_page","value":"https://..."}`. For search, return up to four public hits, with each bare HTTPS result URL on its own line prefixed by four spaces; the runner only allows `read_page` on URLs it saw in this format. The original relay used OMP web search with `limit=4,max_tokens=650` and a reader extracting lines 1–85. Put the returned text in `<id>.tmp` and rename it atomically to `<id>.result`; HTML is not the expected format. Only relay public evidence, never answer keys or benchmark solutions. A request times out after 30 minutes; finish the missing replies and rerun the same command. Searches and pages change over time; committed traces preserve what the agent saw, and the earlier pilot and depth-sweep caches are reused on matching requests. New live calls still need a search and reader provider, not just a model endpoint.

For the prior six-arm sweep, use a fresh `--output` and omit `--item`, `--arm`, `--turn-cap`, `--total-cap`, and `--search-first`. It selects the two repeat rows and hosts T=1/3/4 sequentially on 9130. Inspect `[assistant].tool_calls` through each result's `trace` and grade only the `final` field. For BrowseComp, decode gold with `gbench.runners.eval_suites.browsecomp._decrypt(row['answer'], row['canary'])`; for DeepSearchQA use the CSV's `answer` and `answer_type` fields. The model sees only the problem. The stock pinned gBench web preflight expected a Gemini key, and stock BrowseComp did not expose this search/reader pair; these runs use gBench's BrowseComp formatting/decryption, not its scoring or agent.

### GraphWalks and SWE-bench

- **GraphWalks:** Fetch [`graphwalks_128k_and_shorter.parquet`](https://huggingface.co/datasets/openai/graphwalks/resolve/be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7/graphwalks_128k_and_shorter.parquet) into `data/`. SHA-256: `54036036c91d8e04bb2a5fcd9e36f8e2a852cacece5dfc2b1ee40e3a6182b516`. The local CLI `scripts/eval_graphwalk.py --help` exposes the thinking-off depth sweep, caps, seed, and prompt strata. To reproduce the separate endpoint pilot, send unmodified `prompt` values from rows 435 and 459 at temperature 0 and `max_tokens=2048` to the three IDs above, then use `parse_answer` and `score_answer` from that script on `message.content` against `answer_nodes`. The original [per-arm records](runs/python_bench_pilot/graphwalks_bfs.jsonl) include exact per-item scores.
- **SWE-bench:** The [committed predictions and official reports](runs/python_bench_pilot/swe_grade/) regrade the exact patches against Verified `78f471bf655a3137b2e8a75af1501690ec009ec3`. With Docker running and the `swebench==5.0.2` environment on Linux or macOS, set `GRADE="$PWD/runs/python_bench_pilot/swe_grade"`. For each `arm` in `base-off base-xhigh t2-off`, run `python -m swebench.harness.run_evaluation --dataset_name "$GRADE/dataset.json" --predictions_path "$GRADE/$arm.jsonl" --instance_ids pallets__flask-5014 --max_workers 1 --run_id "handoff-$arm"` from a scratch directory; on Apple Silicon use Docker x86_64 emulation for the published task image. For patch **generation**, the pilot used an ad hoc agent (not packaged here), with six shell calls, 450 tokens per turn, 1,600 total, and separate isolated task containers with no network, host mounts or Docker socket. The stock gBench Docker relay could not bind the VM bridge gateway from macOS. Use a Linux runner for a stock gBench comparison or use the same local agent and instance selection across every depth and label it separately. A timeout-recovered patch is not the same as an agent-completed submission.

## Verification priorities

1. Finish the four pending web pairs with the unchanged protocol, then report per-suite exact counts, first-search token counts, and finish reasons. The result is exploratory at four items per suite.
2. Before a larger web depth sweep, test a separate, matched protocol with paginated page reads and a consistent first-search action. Distinguish an agent-initiated search from a scaffold-seeded search. Keep caps, deadlines, and grading fixed across arms; record actual retrieval and cap hits.
3. For GraphWalks, increase paired original-prompt coverage by stratum before increasing context. Give stock enough budget to finish and measure F1, exact match, cap hits, and memory. For SWE, add multiple standard bugfixes and verify the agent→patch→official tests pipeline at each depth before relying on scores.

---

## v2 Coding Model + Native MTP & DFlash2 Runbook

The v2 codebase (`version: 2` adapter schema) upgrades `LoopedQwen38` specifically for coding, `<think>` synergy, memory-bounded training, and speculative decoding:

1. **Preserve BF16 MTP weights from the HuggingFace Qwen3.8-27B snapshot** (takes ~3s if `models/Qwen3.8-27B-8bit` already exists):
   ```bash
   "$LOOPQ_PY" scripts/convert_8bit.py --src "$HF_BF16" --dst models/Qwen3.8-27B-8bit --extract-mtp-only
   ```
   This extracts Qwen3.8's 15 `mtp.*` tensors (stripped by `mlx_lm.convert`) in `bfloat16` with Qwen's `+1.0` RMSNorm offset fixup into `models/Qwen3.8-27B-8bit/mtp/weights.safetensors` (kept outside `mlx_lm.load`'s `model*.safetensors` glob).

2. **Populate on-policy `Qwen3.8-27B` coding + concise `<think>` traces (`data/distilled_coding.jsonl`)**:
   ```bash
   # Fastest (~10–20s): Pull & AST-filter ~2,000 public Apache-2.0 Qwen3.8-27B coding, SWE & logic traces
   # from meromorphic/Qwen3.8-27B-Distillation-40K + ukisai/Qwen3.8-27B-multi-turn-agent-sft (preserving local traces):
   "$LOOPQ_PY" scripts/fetch_hf_qwen38_traces.py \
     --dataset both --n-code 1500 --n-agent 300 --n-logic-math 200 \
     --max-total-tokens 920 --out data/distilled_coding.jsonl

   # Or generate locally via MLX continuous batching (batch_size=8, zero-sync think_cap=256):
   "$LOOPQ_PY" scripts/distill_coding_traces.py --model models/Qwen3.8-27B-8bit \
     --engine batch --batch-size 8 --think-cap 256 --max-tokens 640 \
     --target-kept 100 --effort low --out data/distilled_coding.jsonl
   ```

3. **Train the v2 `gated_workspace` coding checkpoint** (runs the 40-layer frozen stem on the fused Metal `GatedDeltaNet` kernel, chunk-checkpoints `GatedDeltaNet` scans + `lm_head` cross-entropy so peak memory stays well below 80 GB without swap, applies top-128 sparse KL retention across `T in {2, 3, 4}`, supervises `<think>` + direct coding, and jointly aligns `MTP` + `DFlash2` taps `[33, 47, 61]`):
   ```bash
   MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" train_loop.py \
     --model models/Qwen3.8-27B-8bit \
     --code-data data/distilled_coding.jsonl \
     --steps 600 --grad-accum 2 --seq-len 768 \
     --thinking-mix 0.60 --lam-mtp 0.15 --lam-dflash 0.02 \
     --ckpt-every 100 --out runs/v2_coder
   ```

4. **(Optional, ~10 min) Post-calibrate `MTP` or `DFlash2` bridges against the trained loop**:
   ```bash
   # Adapt stock MTP (or pass --from-scratch if no stock MTP shard) and export merged BF16 model-mtp.safetensors:
   MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" train_drafter.py --model models/Qwen3.8-27B-8bit \
     --checkpoint runs/v2_coder/ckpt_600.safetensors --mode mtp --depth 2 \
     --steps 500 --out runs/v2_coder/drafter

   # Calibrate zero-init ResidualTapBridge modules on layers [33, 47, 61] for z-lab/Qwen3.8-27B-DFlash2:
   MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" train_drafter.py --model models/Qwen3.8-27B-8bit \
     --checkpoint runs/v2_coder/ckpt_600.safetensors --mode dflash_bridge --depth 2 \
     --steps 300 --out runs/v2_coder/drafter
   ```

5. **Serve and evaluate with `<think>` tiers (`off`, `low`, `medium`, `xhigh`) + lossless MTP speculative decoding**:
   ```bash
   MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" scripts/serve_loop.py \
     --depth 2 --checkpoint runs/v2_coder/ckpt_600.safetensors \
     --enable-mtp --mtp-weights runs/v2_coder/drafter/model-mtp.safetensors \
     --think-cap 12000 --port 9128

   MLX_MPI_LIBNAME=/nonexistent "$LOOPQ_PY" scripts/eval_coding.py --passes 1,2,3 --n 100 \
     --checkpoint runs/v2_coder/ckpt_600.safetensors \
     --thinking --effort medium --mtp \
     --mtp-weights runs/v2_coder/drafter/model-mtp.safetensors
   ```
   For external `DFlash2` block-diffusion runners (`z-lab/Qwen3.8-27B-DFlash2` / `dflash-mlx`), wrap the loaded `LoopedQwen38` in `speculative.DFlashTargetAdapter(model, target_layer_ids=(5, 19, 33, 47, 61))` and run `speculative.dflash_speculative_generate(...)` for lossless block-parallel verification with $O(1)$ `ArraysCache` + `KVCache` rollback.

6. **Archive local checkpoints or circle back to the v1 Gate 4 winning adapter (`gate4-cotret-300`)**:
   - **Restore & run `gate4-cotret-300` at any time:** Run `./archive/gate4_cotret_300/restore_and_verify.sh` and see [`archive/gate4_cotret_300/README.md`](archive/gate4_cotret_300/README.md) (runs IEEE-754 bit-identically right on `main`, or via an isolated `git worktree` at tag `gate4-cotret-300`).
   - **Snapshot any local in-progress or winning adapter on your Mac:**
     ```bash
     "$LOOPQ_PY" scripts/archive_adapter.py \
       --checkpoint runs/<your_run>/ckpt_<step>.safetensors \
       --name <label>
     ```

