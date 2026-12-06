# Public Release & Social Media Drafts — Looped Qwen3.8-27B (`v3` / `v3.1` + `LoopCD`)

> **Core Thesis:** `Inkling-2-Mini` (`3p`) demonstrated how powerful recurrent latent passes + native MTP speculative decoding are for reasoning efficiency. We wanted to see if we could bring those same architectural benefits to an already-trained dense model — **frozen `Qwen3.8-27B`** — using a tiny **`62.8M`-param (`0.23%` / `240 MB`) gated workspace adapter** + calibrated native BF16 MTP + zero-overhead **`LoopCD-Hidden` contrastive decoding** (`arXiv:2610.02185`), shipped with **HuggingFace weights** and zero-fork **standalone plugins for `mlx-serve` (Apple Silicon) and `vLLM` (CUDA)**.

---

## 1. X / Twitter Launch Thread (Paired 1-to-1 With `assets/charts/twitter/`)

### Post 1 — The Thesis & Surprise (`assets/charts/twitter/x_01_hook_hero.png`)
`Inkling-2-Mini` showed how effective recurrent latent depth + native MTP is.

I wanted to see if we could retrofit that same architectural benefit onto frozen **Qwen3.8-27B** using a tiny **62.8M-param (0.23% / 240 MB)** gated workspace adapter — without retraining the base model.

Look how much improvement it unlocked across official benchmarks:
- **+6.3 pp on full LiveCodeBench v6 (`80k`)** (`72.6% → 78.9%` at `T=3`, `-52%` tokens; **`85.0%` vs `73.3%` = `+11.7 pp`** on `v3.1` @ `64k`)
- **96.7% on AIME 2024 (`80k`)** (`93.3% → 96.7%` at `T=2`, `-53%` tokens, `0` caps) & **90.0% on AIME 2025 (`24k`, `T=3 + LoopCD`)** (`+16.7 pp` over `24k` Base, matching `80k` Base in half the tokens)
- **-53% to -69% fewer `<think>` tokens** while calibrated BF16 MTP keeps decode at **36.7 tok/s** (`99%` of stock)

Weights on HuggingFace + zero-fork `mlx-serve` & `vLLM` plugins 🧵👇

---

### Post 2 — Official Benchmark Gains + Inkling Reference (`assets/charts/twitter/x_02_accuracy_battle.png`)
How much does looping the middle 16 layers (`24..39`) 2–3× buy on public third-party suites (with unmodified base `Inkling-2-Mini` `3p` on `mlx-serve 26.11.4` for reference)?

- **LiveCodeBench v6 (`80k`, `n=175`):** `72.6%` Base (`31.6k` tok) → **`78.9%`** (`v3 T=3`, `15.1k` tok, `+6.3 pp`) — and **`85.0%` vs `73.3%` (`+11.7 pp`)** on `v3.1` (`n=60` strat. @ `64k`, `12.1k` tok)
- **AIME 2024 (`80k`, `n=30`):** `93.3%` Base (`20.2k` tok) → **`96.7%`** (`v3 T=2`, `9.5k` tok, `29/30`), and **`93.3%` at `24k`** on `v3.1 T=2 + LoopCD` (`+10.0 pp` over `24k` Base in `9.0k` tok)
- **AIME 2025 (`24k` / `80k`, `n=30`):** `73.3%` (`24k`) / `90.0%` (`80k`, `19.6k` tok) Base → **`90.0%` inside `24k`** (`v3.1 T=3 + LoopCD`, `10.0k` tok; `v3.1 ckpt_300` hits **`93.3%`** @ `64k`)
- **EvalPlus MBPP+ Direct (`n=378`) & MMLU-Pro (`n=500`):** **`79.6%`** vs `77.5%` Base on MBPP+ Direct; **`83.2%`** vs `82.2%` Base on MMLU-Pro (`-68%` tokens, and **`89.3%`** vs `86.0%` on `n=150` with `T=3 + LoopCD`)

---

### Post 3 — Why More Depth = Faster Answers (`assets/charts/twitter/x_03_faster_not_slower.png`)
Normally, running middle layers multiple times makes inference slower. Two architectural pieces from the Inkling playbook flipped that:

1. **Latent reasoning replaces verbose surface CoT:** Mean output tokens drop **-53%** on AIME 2024 (`20.2k → 9.5k`), **-58%** on LiveCodeBench v6 (`31.6k → 13.1k`), and **-69%** on MMLU-Pro (`5.0k → 1.5k`).
2. **Calibrated native BF16 MTP:** Fine-tuning Qwen3.8's native 1-layer MTP head on the looped hidden state hits **3.57 accepted draft tokens/round** (`36.7 tok/s` vs `37.1 tok/s` stock on M5 Max).

Net result: across all 2,321 problems in our 10-suite H200 eval, `T=2` finished **3.7× faster** than stock `T=1`.

---

### Post 4 — Honest Post-Mortem (`v3 → v3.1`) & `LoopCD` Contrastive Decoding (`assets/charts/twitter/x_04_t3_math_scaling.png`)
Two key follow-ups unlocked another jump — especially at `T=3`:

1. **`v3.1` `</think>` KL stop-guard (`ckpt_200`):** `v3` over-compressed GPQA `<think>` chains (`18.7k → 5.5k` tok). Adding a one-sided `</think>` KL guard + true token-count effort buckets pushed `LiveCodeBench v6` (`n=60` @ `64k`) to **`85.0%` (`+11.7 pp` over Base)** while tying full `198`-item `GPQA Diamond` at `24k` (`80.8%`) in `3.6×` fewer tokens.
2. **Zero-overhead `LoopCD-Hidden` (`arXiv:2610.02185`):** Huge thanks to **`@beamivalice`** (author of `sushi`), who called out Apple's `LoopCD` paper and added support into `mlx-serve` (`ddalcu/mlx-serve#1348`). Extrapolating `m_{T-1} + ω(m_{T-1} - m_{T-2})` before Coda `L40` (`0` extra FLOPs, `0` extra cache) lifted `v3.1 T=3` **`+3.2 pp` across `314` items (`3:1` win/loss ratio)**: **`+10.0 pp` on LiveCodeBench (`67.5% → 77.5%`)**, **`+12.0 pp` on GPQA Gate-50 (`68% → 80%`)**, and **`90.0%` on AIME 2025** — making **`T=3 + LoopCD (ω=0.15)`** our new default!

---

### Post 5 — Download & Run It Today (HF + `mlx-serve` & `vLLM` Plugins)
Everything is open-source (Apache 2.0). Because base `Qwen3.8-27B` stays 100% frozen, the download is a **`~1.0 GB` drop-in overlay** (`240 MB` loop adapter + `810 MB` calibrated BF16 MTP) — and both **`mlx-serve` (`v26.11.4+`)** and **`vLLM` (`v0.34+`)** load it as a standalone plugin with zero engine forks:

- **Apple Silicon Mac (1-line installer — reuses Homebrew `mlx-serve` & existing `Qwen3.8` weights, auto-opens Web UI):**
  `curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash` *(or grab `Looped-Qwen3.8-Mac-Installer.dmg` on [Releases](https://github.com/jasontitus/loopedqwen/releases/latest))*
- **NVIDIA CUDA GPUs (`vLLM` — 1-line auto-installer or 2-line `pip`, auto-downloads `v3.1` adapter):**
  `curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_cuda.sh | bash`
- **HuggingFace Weights:** https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B
- **User Guide & Training Repo:** https://github.com/jasontitus/loopedqwen

---

## 2. r/LocalLLaMA / Blog Post Draft

**Title:** `Bringing Inkling-2-Mini's recurrent-depth architecture to frozen Qwen3.8-27B via a 240 MB (0.23%) adapter + calibrated MTP + LoopCD: +6.3 to +11.7 pp on LiveCodeBench v6, 96.7% AIME 2024, 90.0% AIME 2025 in half the tokens (HF weights + zero-fork mlx-serve & vLLM plugins)`

> **UPDATE (Nov 2026) — `LoopCD` Contrastive Decoding + `v3.1` Results (`T=3 + LoopCD` Is Now Default):**
> Huge thanks to **[`@beamivalice`](https://github.com/beamivalice)** (author of [`sushi`](https://github.com/beamivalice/sushi)), who pointed out Apple's recent **LoopCD** paper (*"Decoding Looped Transformers Better for (Almost) Free"*, [`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)) and added `LoopCD` contrastive decoding support directly into `mlx-serve` ([`ddalcu/mlx-serve#1348`](https://github.com/ddalcu/mlx-serve/pull/1348)).
>
> Inspired by that PR, we implemented **`LoopCD-Hidden`** (Eq. 2 — RMS-matched hidden-state extrapolation $h_{\text{cd}} = \text{rms\_match}(m_{T-1} + \omega(m_{T-1} - m_{\text{ref}}),\, m_{T-1})$ right before Coda `L40`, requiring **`0` extra FLOPs, `0` extra KV/GDN cache, and `0` retraining**) and ran paired evaluations across both `v3` (`678` items) and our stop-guarded **`v3.1` (`ckpt_200`)** checkpoint at `T=2`, `T=3`, and `T=4`.
>
> **What happened:**
> - **At `T=2` (`ω = 0.25, ref="first"`):** `LoopCD` boosted `v3.1` **`AIME 2024` `+10.0 pp` (`83.3% → 93.3%`, `+3 / 0` losses)** and `24k` **`LiveCodeBench` `+5.0 pp` (`70.0% → 75.0%`)**, and on `v3` lifted **`HumanEvalFix` `93.3% → 96.3%`** and **`MMLU-Pro` `86.7% → 88.0%`** (while trimming `GPQA` `-4.0 pp` due to early-pass `m_1 - m_0` brevity).
> - **At `T=3` (`ω = 0.15, ref="prev"`):** Because Pass 1 has already finished representation setup, the late-pass delta $(m_2 - m_1)$ is a clean reasoning-refinement vector. Adding gentle `ω = 0.15` delivered a **`+3.2 pp` net gain across all `314` thinking items (`+15 wins / -5 losses`, `3:1` win/loss ratio)** with **zero science penalty**: **`LiveCodeBench` jumped `+10.0 pp` (`67.5% → 77.5%`, `+22.5 pp` over `24k` Base)**, **`GPQA Gate-50` jumped `+12.0 pp` (`68.0% → 80.0%`)**, and **`AIME 2025` rose monotonically `80.0% (T=2) → 86.7% (T=3) → 90.0% (T=3 + LoopCD)`** (matching `80k` Base `Qwen3.8-27B` in **half the tokens**). On `v3`, `T=3 + LoopCD` also pushed **`HumanEvalFix` to `97.0%` (`159/164`)** and **`MMLU-Pro` to `89.3%`**.
> - **`T=3 + LoopCD` (`ω = 0.15, ref = "prev"`) is now our default serving profile** in `vllm_looped_qwen38` (full tables updated below).

### Motivation
`Inkling-2-Mini` (`3p`) showed that looping internal transformer blocks across multiple latent passes — paired with native Multi-Token Prediction (MTP) — lets a model do heavier reasoning in latent space instead of burning tens of thousands of surface Chain-of-Thought tokens.

We wanted to test whether we could **retrofit those architectural benefits onto an existing frozen dense model (`Qwen3.8-27B`)** without retraining from scratch:
1. Keep all 64 layers of `Qwen3.8-27B` frozen (`T=1` remains bit-exact Stock `Qwen3.8-27B`).
2. Wrap middle layers `24..39` in a **62.8M-parameter (`0.23%`, `240 MB`) per-pass gated workspace adapter** (`T=1 / 2 / 3 / 4` selectable at runtime) + light rank-16 coda LoRA.
3. Calibrate Qwen3.8's native 1-layer BF16 MTP head (`~790 MB`) on the looped hidden states so speculative decoding offsets the extra core passes.
4. Layer on zero-cost **`LoopCD-Hidden` contrastive extrapolation** (`arXiv:2610.02185`) right before Coda `L40` (`ω = 0.15, ref = "prev"` at `T=3`) to amplify what each extra recurrent pass refines.

### 1. Official `80k` Uncapped Public Benchmark Results (`EvalScope` + `EvalPlus`)

Full un-subsampled `80k` (`81,920`-token) evaluation on `v3` (`ckpt_final`), plus `v3.1` (`ckpt_200`) and **`+ LoopCD-Hidden`** highlights (exact `24k` paired `LoopCD` breakdown in Table 2 right below):

| Public Benchmark (`n`) | `Qwen3.8-27B` Base (`T=1`) | Looped Unguided (`ω = 0`) | **Looped + `LoopCD-Hidden` / `v3.1` Best** | Token Delta (`T=1 → Looped`) | Base `Inkling-2-Mini` (`3p` MoE ref) |
|---|---:|---:|---:|---:|---:|
| **LiveCodeBench v6** (`175` full, `80k`) | `72.6%` (`31,566` tok) | `73.1%` (`T=2`) / **`78.9%` (`T=3`, `15,117` tok)** | `73.3% →` **`85.0%`** *(`v3.1 T=2`, `n=60` @ `64k`, `12.1k` tok)*;<br>`56.7% →` **`80.0%`** *(`T=3 + LoopCD`, `n=60` @ `24k`)* | **`-52%` tok** (`-35%` vs Ink) | `82.3%` (`23,205` tok) |
| **AIME 2024 Official** (`30`, `80k`) | `93.3%` (`20,184` tok) | **`96.7%` (`9,526` tok `T=2` / `11,477` tok `T=3`, `0` caps)** | `83.3% →` **`93.3%` @ `24k`** *(`v3.1 T=2 + LoopCD`, `9,009` tok, `+10.0 pp`)* | **`-53%` tok** | — |
| **AIME 2025 Official** (`30`, `80k`) | `90.0%` (`19,567` tok)<br>*(`73.3%` @ `24k`)* | `86.7%` (`12,255` tok `v3 T=3`; `9,137` tok `v3.1 T=3`) | `73.3% →` **`90.0%` @ `24k`** *(`v3.1 T=3 + LoopCD`, `9,957` tok)*;<br>`90.0% →` **`93.3%` @ `64k`** *(`v3.1 ckpt_300 T=2`)* | **`-49%` tok** | `96.7%` (`17,158` tok) |
| **MMLU-Pro** (`500`, `80k`) | `82.2%` (`4,968` tok) | `80.0%` (`T=2`) / **`83.2%` (`1,580` tok, `T=3`)** | `86.0% →` **`89.3%`** *(`v3 T=3 + LoopCD`, `n=150` @ `24k`, `1,432` tok)* | **`-68%` tok** | — |
| **HumanEvalFix** (`164`, `<think>`) | `98.8%` (`2,289` tok) | `93.3%` (`T=2`) / `95.1%` (`254` tok, `T=3`) | **`97.0%` (`159/164`)** *(`v3 T=3 + LoopCD`, `223` tok)*;<br>**`96.3%`** *(`v3 T=2 + LoopCD` & `v3.1 T=4`)* | **`-90%` tok** | — |
| **MBPP+ Direct** (`378`, greedy) | `77.5%` (`108` tok) | **`79.6%` (`93` tok, `T=2`)** / `78.8%` (`T=3`) | **`79.6%`** *(`ω = 0` gated on Direct)* | **`-14%` tok** (`-76%` vs Ink) | `77.8%` (`395` tok) |
| **HumanEval+ Direct** (`164`, greedy) | `79.9%` (`255` tok) | **`81.7%` (`254` tok, `v3 T=2`, `0` caps)** / `80.5%` (`v3.1`) | **`81.7%`** *(`ω = 0` gated on Direct)* | `-1%` tok (`-55%` vs Ink) | `82.9%` (`562` tok) |
| **HumanEval+ Think** (`164`, `<think>`) | `81.7%` (`1,878` tok) | `82.3%` (`T=2`) / **`82.9%` (`640` tok, `T=3`)** | **`82.9%`** (`640` tok) | **`-66%` tok** | `90.2%` *(med. effort)* |
| **MBPP+ Think** (`378`, `<think>`) | `83.6%` (`2,254` tok) | `83.1%` (`810` tok `T=2` / `707` tok `T=3`) | `83.1%` *(ties Base `83.1%` @ `24k`)* | **`-69%` tok** | `81.2%` (`499` tok) |
| **GPQA Diamond** (`198`, `80k`) | `86.9%` (`18,655` tok)<br>*(`80.8%` @ `24k`)* | `80.8%` (`T=2`, `4,740` tok) / **`82.3%` (`T=3`, `4,940` tok)** | **Ties `24k` Base `80.8%`** in `3.6×` fewer tok;<br>`Gate-50`: `68.0% →` **`80.0%`** *(`T=3 + LoopCD`, `+12.0 pp`)* & **`82.0%`** *(`T=4`)* | **`-73%` tok** | `86.6%` *(pub)* (`87.5%` @ `63/72`, `10,409` tok) |

---

### 2. How Much `LoopCD-Hidden` Lifts Accuracy (`0` Extra FLOPs, `0` Extra Cache)

To isolate what `LoopCD-Hidden` (`arXiv:2610.02185`) adds on top of latent looping, we ran exact item-level paired evaluations (`seed = 42 + i`, `24,576`-token cap, identical prompts and graders) toggling **only** `LoopCD` ON vs. OFF at fixed loop depth `T`:

| Paired `24k` Suite (`seed = 42 + i`) | `Qwen3.8-27B` Base (`T=1`) | Looped Unguided (`LoopCD` OFF) | **Looped + `LoopCD-Hidden` (`LoopCD` ON)** | **Isolated `LoopCD` Lift** *(ON vs. OFF)* | **Total Lift vs. `24k` Base (`T=1`)** |
|---|---:|---:|---:|---:|---:|
| **LiveCodeBench v6** (`v3.1`, `n=40`, `T=3`) | `55.0%` (`22/40`) | `67.5%` (`27/40`, `9.2k`t) | **`77.5%` (`31/40`, `8.9k`t, `ω=0.15`)** | **`+10.0 pp` (`+4 / -0`)** | **`+22.5 pp` (`+9 / -0`, `3.1×` fewer tok)** |
| **GPQA Gate-50** (`v3.1`, `n=50`, `T=3`) | `86.0%` (`43/50`) | `68.0%` (`34/50`, `5.5k`t) | **`80.0%` (`40/50`, `5.5k`t, `ω=0.15`)** | **`+12.0 pp` (`+7 / -1`)** | `-6.0 pp` in **`3.1×` fewer tok** (`5.5k` vs `17.3k`) |
| **AIME 2025 Official** (`v3.1`, `n=30`, `T=3`) | `73.3%` (`22/30`) | `86.7%` (`26/30`, `9.1k`t) | **`90.0%` (`27/30`, `10.0k`t, `ω=0.15`)** | **`+3.3 pp` (`+2 / -1`)** | **`+16.7 pp` (`+6 / -1`; ties `80k` Base!)** |
| **AIME 2024 Official** (`v3.1`, `n=30`, `T=2`) | `83.3%` (`25/30`) | `83.3%` (`25/30`, `10.5k`t) | **`93.3%` (`28/30`, `9.0k`t, `ω=0.25`)** | **`+10.0 pp` (`+3 / -0`)** | **`+10.0 pp` (`+3 / -0`, `2.1×` fewer tok)** |
| **LiveCodeBench v6** (`v3`, `n=60` strat., `T=2`) | `56.7%` (`34/60`) | `75.0%` (`45/60`, `6.8k`t) | **`78.3%` (`47/60`, `6.0k`t, `ω=0.25`)** | **`+3.3 pp` (`+5 / -3`)** | **`+21.6 pp` (`2.1×` fewer tok)** |
| **HumanEvalFix** (`v3`, `n=164`, `T=2` / `T=3`) | `98.2%` (`161/164`) | `93.3%` (`T=2`) / `95.1%` (`T=3`) | **`96.3%` (`T=2 ω=0.25`)** / **`97.0%` (`T=3 ω=0.35`, `159/164`)** | **`+3.0 pp` (`T=2`) / `+1.9 pp` (`T=3`)** | `-1.2 pp` in **`10.2×` fewer tok** (`223` vs `2,286`) |
| **MMLU-Pro** (`v3`, `n=150`, `T=2` / `T=3`) | `86.0%` (`129/150`) | `86.7%` (`T=2`) / `88.7%` (`T=3`) | **`88.0%` (`T=2 ω=0.25`)** / **`89.3%` (`T=3 ω=0.35`, `134/150`)** | **`+1.3 pp` (`T=2`) / `+0.6 pp` (`T=3`)** | **`+3.3 pp` in `3.2×` fewer tok** (`1.4k` vs `4.6k`) |
| **All `314` `v3.1` `T=3` Thinking Items Pooled** | `85.0%` (`267/314`) | `85.7%` (`269/314`) | **`88.9%` (`279/314`, `T=3 + ω=0.15`)** | **`+3.2 pp` (`+15 wins / -5 losses`)** | **`+3.9 pp` over `24k` Base** |

**Why `T=3 + LoopCD (ω = 0.15, ref = "prev")` Is the Sweet Spot:**
At `T=2`, extrapolating $(m_1 - m_0)$ mixes early pass-0 representation formatting with reasoning refinement — great for math and coding (`+3.3` to `+10.0 pp`), but slightly hasty on `GPQA` (`-4.0 pp`). By `T=3`, Pass 1 has already stabilized representation formatting, so $(m_2 - m_1)$ isolates pure late-stage latent refinement — delivering a **`3:1` item-level win/loss ratio (`+15 / -5`)** across math, coding, and graduate science alike, while still running **`1.3×–4.3×` faster end-to-end wall-clock than Stock `Qwen3.8-27B`**.

---

### Try It Locally or on GPUs (Apache 2.0)
- **Apple Silicon Mac (1 command — Browser Chat, `MLX-Serve.app`, Claude Code, Cursor):** `curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash` *(or `Looped-Qwen3.8-Mac-Installer.dmg` on [GitHub Releases](https://github.com/jasontitus/loopedqwen/releases/latest))*
- **NVIDIA CUDA GPUs (`vLLM` — defaults to `T=3 + LoopCD ω=0.15`, auto-downloads `v3.1` adapter):** `curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_cuda.sh | bash`
- **HuggingFace (`~1.0 GB` drop-in overlay — `v3` + `v3.1` + BF16 MTP):** https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B
- **GitHub (Everyday AI User Guide, Training, Log-Space WY Scan, & Eval JSONLs):** https://github.com/jasontitus/loopedqwen


---

## Low-Bit Quantization & `1.76-Bit` Ternary Bonsai Launch Drafts (`v3.1.2` / Plugin `v0.3.5`)

### Draft 1 — X / Twitter Single-Post Hero (`Attach: x_07_bonsai_low_memory_hero.png` + `x_09_depth_scaling_by_quant.png`)

What happens when you attach our 240 MB recurrent-depth loop adapter (trained on BF16) zero-shot to **1.76-bit Ternary Bonsai 2.5 27B**, **4-bit**, and **8-bit** Qwen3.8-27B on Apple Silicon?

Instead of compounding quant error, **looping + LoopCD cuts KL vs 8-bit by -26%** and lets tiny quants **beat much larger un-looped models**:

• **1.76-bit Looped Bonsai (`T=2+LoopCD`, 12–17 GB RAM):** **50.0% (9/18)** — beats **33 GB 8-bit Non-Looped (44.4%)**, **54 GB BF16 Non-Looped (44.4%)**, and **23 GB 4-bit Non-Looped (38.9%)**
• **4-bit Looped (`T=3+CD` / `T=2+CD`, 22 GB RAM):** **50.0% (9/18, +11.1 pp)**, **-30% tokens**, **-23% faster wall-clock time** than 4-bit Non-Looped — beating 33 GB 8-bit Non-Looped in 11 GB less RAM
• **8-bit Looped (`T=2+CD` / `T=4+CD`, 34–37 GB RAM):** **61.1% (11/18)** in **-47% less time/question (149s vs 278s)**, scaling up to **66.7% (12/18, +22.2 pp)** at `T=4+CD`
• **Real 24 GB M4 Pro Mac mini:** Looped Bonsai fits at **12.5 GB Peak RAM (11.5 GB free!)** with **32k context + 78% MTP acceptance** (while 4-bit fails preflight with Chrome open), runs **6× concurrent 16k streams at 18.35 tok/s in 12.1 GB RAM**, and hits **63.3% (19/30) AIME 2025** (19/19 = 100% under the 14.3k cap!)

MIT-licensed `v3.1.2` + native `mlx-serve` plugin `v0.3.5` (0 GB re-download if you already have Qwen3.8-27B):
https://github.com/jasontitus/loopedqwen

### Draft 2 — X / Twitter `4-Bit` Most-Popular Quant Card (`Attach: x_08_4bit_looped_vs_nonlooped.png`)

Already running 4-bit Qwen3.8-27B locally on your Mac? Dropping our 240 MB loop adapter + LoopCD onto your existing 4-bit weights (0 GB re-download) makes it **smarter AND faster at the exact same RAM**:

• **Accuracy:** 38.9% → **50.0% (+11.1 pp)** — beats 33 GB 8-bit Non-Looped (44.4%)
• **Thinking tokens:** 3,314 → **2,322 (-30%)**
• **Wall-clock time / answer:** 198.7s → **153.6–166.4s (-16% to -23% faster)**
• **Peak Unified RAM:** 22.9 GB → **22.0 GB** (-0.9 GB)

One-line Mac install:
`curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash`
