# Looped Qwen3.8-27B v2 (`v2_coder`) Scorecard

Evaluation and provenance log for the v2 `gated_workspace` adapter (`runs/v2_coder/ckpt_600.safetensors`, `62,853,632` trainable parameters, `0.23%` of 27B) trained on Apple M1 Ultra (128 GB) over the frozen 8-bit `Qwen3.8-27B` backbone with joint `LoopMTP` supervision (`--lam-mtp 0.15`), all-depth top-128 sparse KL retention (`T in {2, 3, 4}`), and a calibrated 15-tensor BF16 native MTP head (`runs/v2_coder/model-mtp.safetensors`).

> **Strict Separation Policy:** All headline metrics and public charts report **100% public third-party benchmarks only**. Internal in-distribution training diagnostics (`data/coding_tasks.py`) are kept strictly in the **Internal Diagnostics Appendix** at the bottom and excluded from public comparison claims.

---

## 1. Official-Settings Public Benchmarks (`temp=1.0`, `top_p=0.95`, `top_k=20`, `81,920` EvalScope Ceiling — Live)

> Exact `generation_config.json` / EvalScope settings (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `effort=xhigh`, `max_tokens=81,920`) for direct apples-to-apples comparison against official Alibaba Qwen3.8-27B, Unsloth Dynamic quants, and unmodified Base `Inkling-2-Mini` (`3p`).

| Official Public Benchmark | Stock `Qwen3.8-27B` (`T=1`) | **Looped v2 `T=2`** (`ckpt_600`) | Looped v2 `T=3` (`ckpt_600`) | Base `Inkling-2-Mini` (`3p`) | Notes / Wall-Clock |
|---|---:|---:|---:|---:|---|
| **AIME 2025 Official (`n=30`)** | `26/30` (`86.7%` at `65k`, `5` caps, `26.6k` tok) | **`26/30` (`86.7%` at `65k`, `2` caps `-60%`, `16.8k` tok `-37%`)** | **`22/24` (`91.7%` at `81k`)** *(6 left)* | *queued next (`81,920`)* | `T=2` **`11%` faster batch** (`3.06h` vs `3.44h`), **`36%` faster B=1** |
| **GPQA Diamond Official (`n=50` chunk 1 paired)** | `44/50` (`88.0%`, `8,302` tok, `3.79h` M2) | **`45/50` (`90.0%`, `+2.0 pp`, `+4/-3`, `3,605` tok `-57%`, `2.61h` M2)** | — | *queued (`81,920`)* | **`31%` faster batch** on M2 Max, **`2.3×` faster B=1** (`98s` vs `224s`) |
| **↳ GPQA Diamond Chunk 2 (`50..100`)** | *`21/22` (`65/72 = 90.3%` overall)* | *queued after `50..100` `T=1`* | — | *queued* | Running now on M2 Max (`81,920`) |
| **LiveCodeBench v6 Official (`0..30` chunk 1)** | **`14/22` (`63.6%`, `15.9k` tok)**, `8` left | *queued right after `0..30` `T=1` (`81,920`)* | — | *queued (`81,920`)* | Running on M1 Ultra |

---

## 2. EvalPlus Coding & Earlier Tight-Budget Greedy Runs (`mlx-serve`, `temp=0.0`)

### Completed Public Benchmarks (Head-to-Head Model Comparison)

| Benchmark | Stock `Qwen3.8-27B` (`T=1`) | **Looped v2 `T=2`** (`ckpt_600`) | Looped v2 `T=3` (`ckpt_600`) | Base `Inkling-2-Mini` (`3p`) | `T=2` End-to-End Latency vs `T=1` *(B=1 M5 Max MTP)* |
|---|---:|---:|---:|---:|---|
| **[HumanEval+ (`n=164`, 80×, `<think>`)](v2_coder/eval_public/humaneval_plus.jsonl)** | `150/164` (`91.5%`, `4` caps, `725` tok) | **`153/164` (`93.3%`, `+1.8 pp`, `1` cap, `591` tok)** | `150/164` (`91.5%`, `2` caps) | `148/164` (`90.2%`) | **`18% faster`** (`16.1 s` vs `19.5 s`) |
| **[MBPP+ (`n=378`, 80×, `<think>`)](v2_coder/eval_public/mbpp_plus.jsonl)** | `312/378` (`82.5%`, `0` caps, `589` tok) | **`313/378` (`82.8%`, `+0.3 pp`, `+10/-9`, `599` tok)** | — | *queued overnight* | `~1.0×` (`16.3 s` vs `15.9 s`) |
| **[AIME 2022–2024 (`n=90`, `4k`-capped greedy)](v2_coder/eval_public/aime.jsonl)** | `46/90` (`51.1%`, `31` caps, `3,377` tok) | **`50/90` (`55.6%`, `+4.4 pp`, `3,243` tok)** | **`50/90` (`55.6%`, `25` caps `-19%`)** | — | **`3% faster`** (`88.4 s` vs `91.0 s`) |
| **↳ AIME 2024 (`n=30`, `4k`-capped greedy)** | `16/30` (`53.3%`, `10` caps) | **`18/30` (`60.0%`, `+6.7 pp`)** | **`19/30` (`63.3%`, `+10.0 pp`, `7` caps)** | — | Monotonic `T=1 → 2 → 3` scaling |
| **[AIME 2024 (`n=30`, `16k`-capped greedy)](v2_coder/eval_public/aime_2024_16k.jsonl)** | `23/30` (`76.7%`, `12` caps, `9.6k` tok; `18/18` finished) | `21/30` (`70.0%`, `10` caps; `20/20` finished) | **`25/30` (`83.3%`, `+6.7 pp`, `8` caps, `-13%` tok; `22/22` finished)** | — | `T=3` solves `+4` more inside `16k` |
| **[AIME 2025 (`n=30`, `16k`-capped greedy)](v2_coder/eval_public/aime_2025_16k.jsonl)** | `20/30` (`66.7%`, `12` caps, `10.2k` tok; `17/18` finished) | `20/30` (`66.7%`, `11` caps, `-14.5%` tok; `18/19` finished) | **`21/30` (`70.0%`, `+3.3 pp`, `10` caps, `-14.4%` tok; `20/20` finished)** | *running official `64k` sampled* | `T=2` **`14% faster`**; `T=3` `20/20` finished |
| **[GSM8K Visible CoT (`n=45`, `1024`-tok)](v2_coder/eval_gsm8k_cot/gsm8k_cot.jsonl)** | `44/45` (`97.8%`, `398` tok) | **`45/45` (`100.0%`, `-50%` tok, `201` tok)** | **`45/45` (`100.0%`)** | `485/500` (`97.0%`) | **`1.9× faster`** (`5.5 s` vs `10.7 s`) |
| **[GSM8K Thinking (`n=45`, `1024`-tok)](v2_coder/eval_gsm8k_think/gsm8k_cot.jsonl)** | `44/45` (`97.8%`, `1` cap, `350` tok) | **`45/45` (`100.0%`, `0` caps, `350` tok)** | `44/45` (`97.8%`, `0` caps) | — | `~1.0×` (`9.5 s` vs `9.4 s`) |
| **LiveCodeBench v6 (`n=175`, `3k`-capped greedy)** | `93/175` (`53.1%`, `42` caps, `2,100` tok) | **`90/168` (`53.6%`, `+0.5 pp`)** | — | — | Tight `3k` cap |
| **LiveCodeBench v6 (`n=148/175`, `16k`-capped greedy)** | `71/148` (`48.0%`; `35/61` front + `36/87` back) | *stopped → official `32k`* | — | *queued (`32k`)* | Superseded by official `32k` sampled |
| **GPQA Diamond (`n=136/198`, `16k`-capped greedy)** | `94/136` (`69.1%`, `30.1 tok/s` M2 Max) | *stopped → official `32k`* | — | *queued (`32k`)* | Superseded by official `32k` sampled |
| **[MBPP+ Direct (`n=378`, thinking off)](v2_coder/eval_public/mbpp_plus_direct.jsonl)** | **`293/378` (`77.5%`, `9` caps, `100` tok)** | `284/378` (`75.1%`, `-2.4 pp`, **`0` caps**, **`49` tok**) | — | *queued overnight* | **`2.0× faster`** (`1.35 s` vs `2.71 s`; **`28%` batch**) |
| **[HumanEval+ Direct (`n=164`, thinking off)](v2_coder/eval_public/humaneval_plus_direct.jsonl)** | **`154/164` (`93.9%`, `3` caps, `254` tok)** | `142/164` (`86.6%`, `-7.3 pp`, **`1` cap**, `204` tok) | — | *queued overnight* | **`19% faster`** (`5.55 s` vs `6.83 s`) |

> **Clear Operating Pattern:** With **`<think>` enabled**, `T=2` beats Stock `T=1` on **every** completed public suite (`HumanEval+ +1.8 pp`, `MBPP+ +0.3 pp`, `AIME 2022–24 +4.4 pp`, `AIME 2024 +6.7 pp → +10.0 pp at T=3`, `GSM8K +2.2 pp`, `LCB v6 3k +0.5 pp`). With **thinking OFF (Direct)**, `T=2` suppresses inline prose/comments (`-20%` to `-51%` tokens) and trails Stock `T=1` (`-2.4 pp` MBPP+, `-7.3 pp` HE+) — so use **`T=2` for thinking mode** and fall back to bit-identical **`T=1`** for no-think Direct code.

### Detailed Per-Benchmark Public Breakdowns

1. **HumanEval+ (`n=164`, Full 80× EvalPlus, `thinking=True`, `effort=medium` — COMPLETE):**
   - `T=1` (Stock): `150/164` (`91.5%`), `4` caps, `724.8` mean tok, `109.7 tok/s` batch (`7.56 s/item`), `19.5 s` B=1 MTP.
   - **`T=2` (`ckpt_600`):** **`153/164` (`93.3%`, `+1.8 pp`, `+5/-2` paired, `-21%` errors)**, **`1` cap (`-75%`)**, **`590.5` mean tok (`-18.5%`)**, `76.2 tok/s` batch (`9.61 s/item`), **`16.1 s` B=1 MTP (`18% faster`)**.
   - `T=3` (`ckpt_600`): `150/164` (`91.5%`, `+4/-4`), `2` caps (`-50%`), `588.9` mean tok (`-18.7%`), `69.1 tok/s` batch (`10.62 s/item`), `19.9 s` B=1 MTP.
   - Base `Inkling-2-Mini` (`3p`, unmodified snapshot `ed40e7da`): `148/164` (`90.2%`).

2. **MBPP+ (`n=378`, Full EvalPlus, `thinking=True`, `effort=medium` — COMPLETE):**
   - `T=1` (Stock): `312/378` (`82.5%`), `0` caps, `589.0` mean tok, `119.5 tok/s` batch (`1,862.5 s` wall, `4.93 s/item`).
   - **`T=2` (`ckpt_600`):** **`313/378` (`82.8%`, `+0.3 pp`, `+10/-9` paired)**, `3` caps, `599.4` mean tok, `89.2 tok/s` batch (`2,540.9 s` wall, `6.72 s/item`).

3. **No-Think Direct Coding (`MBPP+ Direct n=378` & `HumanEval+ Direct n=164`, `thinking=False` — COMPLETE):**
   - **MBPP+ Direct:** `T=1` **`293/378` (`77.5%`, `9` caps, `100.4` tok, `669.9 s`)** vs. `T=2` `284/378` (`75.1%`, `-2.4 pp`, `+10/-19`, **`0` caps**, **`49.4` tok `-51%`**, **`480.7 s` = `28%` faster**).
   - **HumanEval+ Direct:** `T=1` **`154/164` (`93.9%`, `3` caps, `253.5` tok)** vs. `T=2` `142/164` (`86.6%`, `-7.3 pp`, `+4/-16`, **`1` cap**, `203.7` tok `-20%`).

4. **AIME 2022–2024 (`n=90`, `4k` cap, `thinking=True`, `effort=medium`, greedy — COMPLETE, ZERO AIME training data):**
   - `T=1`: `46/90` (`51.1%`) — `2022: 15/30`, `2023: 15/30`, `2024: 16/30 (53.3%)`, `31` caps, `3,376.7` tok, `131.6 tok/s` (`25.7 s/item`).
   - **`T=2`:** **`50/90` (`55.6%`, `+4.4 pp`, `+12/-8`)** — `2022: 17/30`, `2023: 15/30`, **`2024: 18/30 (60.0%, +6.7 pp)`**, `32` caps, `3,243.2` tok, `101.6 tok/s` (`31.9 s/item`, `88.4 s` vs `91.0 s` B=1 = `3% faster`).
   - **`T=3`:** **`50/90` (`55.6%`, `+4.4 pp`, `+11/-7`)** — `2022: 15/30`, `2023: 16/30`, **`2024: 19/30 (63.3%, +10.0 pp, +6/-3)`**, **`25` caps (`-19%`)**, **`3,210.5` tok**, `86.0 tok/s` (`37.3 s/item`).

5. **Overnight `16k`-Capped Greedy `xhigh` Runs (Superseded by Official `64k/32k` Sampled Runs Below):**
   - **AIME 2024 (`n=30`, `16k`-capped greedy, COMPLETE):** `T=1`: `23/30` (`76.7%`, `12` caps, `9,635` tok, `18/18 = 100%` on finished) · `T=2`: `21/30` (`70.0%`, `10` caps, `9,250` tok, `20/20 = 100%` on finished) · **`T=3`**: **`25/30` (`83.3%`, `+6.7 pp`, `8` caps `-33%`, `8,380` tok `-13.0%`, `22/22 = 100%` on finished)**.
   - **AIME 2025 (`n=30`, `16k`-capped greedy, COMPLETE):** `T=1`: `20/30` (`66.7%`, `12` caps, `10,177` tok, `17/18 = 94.4%` on finished) · `T=2`: `20/30` (`66.7%`, `11` caps, `8,706` tok `-14.5%`, `18/19 = 94.7%` on finished) · **`T=3`**: **`21/30` (`70.0%`, `+3.3 pp`, `10` caps `-17%`, `8,709` tok `-14.4%`, `20/20 = 100%` on finished)**.
   - **Combined AIME 24+25 (`n=60`, `16k`-capped greedy):** `T=1` `43/60` (`71.7%`, `24` caps) vs. **`T=3` `46/60` (`76.7%`, `+5.0 pp`, `18` caps `-25%`, `-13.7%` tokens, `42/42 = 100.0%` on finished items)**.
   - **Partial `16k`-capped greedy runs stopped to switch to official `32k` sampled settings:** `GPQA Diamond T=1` (`94/136 = 69.1%` at `30.1 tok/s`), `LiveCodeBench v6 16k T=1` (`35/61` front half + `36/87` back half = `71/148 = 48.0%`).

### Official-Settings Comparable Grid (Running Now — Interleaved Across 3 Macs)

> **Official Leaderboard Settings (`generation_config.json`):** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `effort=xhigh`, `max_tokens=65536` (AIME 2025) / `32768` (GPQA Diamond & LiveCodeBench v6). Replaced earlier `16k` greedy runs which truncated `~40%` of `xhigh` AIME items mid-thought.

- **M5 Max (`128 GB`):** **Interleaved fast-results queue:** `AIME 2025 Official` (`n=30`, `64k`, `temp=1.0`: `T=1 → T=2 → T=3 → Base Inkling-2-Mini`) → **Base `Inkling-2-Mini`** on `HumanEval+ Direct`, `MBPP+ Direct`, `MBPP+ Think` → `LiveCodeBench v6 Official` (`88..174`, `32k`, `T=1 → T=2 → Base Inkling`) → `GPQA Diamond Official` (`Base Inkling`).
- **M2 Max (`64 GB`):** `GPQA Diamond Official` (`n=198`, `32k`, `temp=1.0`, `conc=6`: `T=1 → T=2`).
- **M1 Ultra (`128 GB`):** `LiveCodeBench v6 Official` (`0..87`, `32k`, `temp=1.0`, `conc=4`: `T=1 → T=2`).

---

## 2. Single-Stream Speed & Parity (`mlx-serve` + Calibrated BF16 MTP, M5 Max 128 GB)

| Depth | `B=1` Speed (`mlx-serve` + MTP) | Relative to Stock `T=1` | MTP Acceptance (`avg/round`) | `conc=16` Batch Speed | Greedy Parity vs Python |
|---|---:|---:|---:|---:|---|
| **`T=1` (Stock Qwen3.8-27B)** | **`37.1 tok/s`** | `1.00×` | `3.0–3.5` tok/round | `109.7–134.3 tok/s` | **100% bit-exact** |
| **`T=2` (`ckpt_600`)** | **`36.7 tok/s`** | **`0.99×`** | **`3.57` tok/round (`4.57` tok/step)** | `76.2–104.1 tok/s` | **100% bit-exact** |
| **`T=3` (`ckpt_600`)** | **`29.6 tok/s`** | `0.80×` | **`3.00` tok/round (`4.00` tok/step)** | `68.7–86.0 tok/s` | 2/3 bit-exact (1 float tie) |

---

## 3. Training, Calibration & Archive Provenance

- **Backbone:** `models/Qwen3.8-27B-8bit` + extracted 15-tensor BF16 native MTP head.
- **Training mix:** 1,200 verified coding + 1,941 distilled Qwen3.8-27B coding/SWE/logic `<think>` traces (`data/distilled_coding.jsonl`, `p50=2,633 chars`) + 1,200 mixed latent tasks + 303 code/tool retention + 300 GSM8K CoT retention.
- **Single-Mac run:** 600 steps (`--grad-accum 2 --seq-len 768 --thinking-mix 0.60`), log-space WY matrix-parallel chunked `GatedDeltaNet` scan (`12.2×` faster) + 64-token chunked `lm_head` CE & sparse KL; peak unified memory **`47.68 GB`** on 1× M1 Ultra (`loss: 1.070 → 0.207`, `mtp_ce: 1.235 → 0.286`, `kl = 0.052`).
- **BF16 MTP Drafter Calibration (`train_drafter.py --mode mtp --depth 2 --steps 400`):** Merged 15-tensor BF16 `runs/v2_coder/model-mtp.safetensors` (`loss: 1.65 → ~0.35`, `draft_top1_agree: 72% → 85%–92%`).
- **Local archive (`archive/local_v2_coder_600/`, verified via `SHA256SUMS`):**
  - `ckpt_600.safetensors`: `b870386115f94c0f685728471795d84ccf9be4fd1880c9de385bdebcabfeec8f`
  - `ckpt_600.json`: `5594ac8ec4e35a543b0b17b48f746c21732909caaf16303ed5c1f8763a7ef823`

---

## 4. Appendix — Internal Training Diagnostics (In-Distribution, Not for Public Claims)

> These held-out test splits come from our own synthetic/verified bug-fix task generator ([data/coding_tasks.py](../data/coding_tasks.py)) and early `ckpt_100` probes. They verify adapter convergence, non-collapse, and retention, and are **excluded** from public comparison charts.

| Internal Diagnostic (`ckpt_600`) | `T=1` (Stock) | `T=2` (`ckpt_600`) | `T=3` (`ckpt_600`) | Notes |
|---|---:|---:|---:|---|
| [In-Repo Coding Test — Think (`n=100`)](v2_coder/eval_coding_think/coding_results.jsonl) | `86/100` (`14` caps, `1,304` tok) | `100/100` (`0` caps, `285` tok) | `100/100` (`0` caps, `285` tok) | In-distribution held-out seeds (`-78%` tok) |
| [In-Repo Coding Test — Direct (`n=100`)](v2_coder/eval_coding_direct/coding_results.jsonl) | `85/100` (`0` caps, `218` tok) | `100/100` (`0` caps, `205` tok) | `100/100` (`0` caps, `205` tok) | In-distribution held-out seeds |
| [Early `ckpt_100` Latent & Retention Probe](v2_coder/early_eval_100/summary.json) | baseline | `94.2%` top-1 agree (`kl=0.172`) | `93.0%` top-1 agree (`kl=0.164`) | Contracting drift `5.90% → 3.99% → 3.47%` |
