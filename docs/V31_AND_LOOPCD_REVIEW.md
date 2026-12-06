# Looped Qwen3.8-27B (`v3.1` + `LoopCD-Hidden`, `T=2..4`) — Overall Review vs. Stock `Qwen3.8-27B`

Head-to-head evaluation of **Looped Qwen3.8-27B (`ckpt_200.safetensors`)** across recurrent depths **`T=2` (`80` layers)**, **`T=3` (`96` layers)**, and **`T=4` (`112` layers)** — both unguided (`ω = 0`) and with zero-overhead **`LoopCD-Hidden` (`arXiv:2610.02185`)** — compared directly against unmodified **Stock `Qwen/Qwen3.8-27B` (`T=1`, `64` layers)**.

## 1. Evaluation Protocol & Architecture Summary

- **Zero Base-Weight Modification:** All `27B` base parameters are 100% frozen (`T=1` is bit-exact Stock `Qwen/Qwen3.8-27B`). Recurrent middle blocks (`L24..L39`, `16` hybrid Gated DeltaNet + full-attention layers) are traversed $T$ times using tiny per-pass LoRA + RMSNorm/gate adapters (`62.85M` trainable parameters, `0.23%` of `27B`).
- **Inference-Time `LoopCD-Hidden` (`0` Extra FLOPs, `0` Extra Cache):** Right before Coda `L40` during `<think>` generation (`ω = 0` automatically when `thinking=False`), hidden states are extrapolated along the latent refinement step:
  $$h_{\text{cd}} = \text{rms\_match}\!\left(m_{T-1} + \omega (m_{T-1} - m_{\text{ref}}),\, m_{T-1}\right)$$
  - At **`T=2`**: `ω = 0.25`, `ref = "first"` ($m_1 - m_0$).
  - At **`T=3` (Default)**: gentler `ω = 0.15`, `ref = "prev"` ($m_2 - m_1$), preventing late-pass overshoot on multi-step math/science chains.
- **Zero-Bias Paired Harness (`vLLM 0.34.0` BF16):** Identical prompts, item ordering, graders, and per-item seeds (`seed = 42 + i`) under Qwen's official Thinking config (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort="xhigh"`) and greedy Direct config (`temperature=0.0`). All raw item-level outputs and paired scoreboards are stored in [vllm_eval_v31](../runs/v3_bugopt/vllm_eval_v31/scoreboard_uncapped.json) and [vllm_eval_loopcd](../runs/v3_bugopt/vllm_eval_loopcd/scoreboard_uncapped.json).

---

## 2. Overall Head-to-Head Scorecard vs. Stock `Qwen3.8-27B` (`T=1`)

| Domain & Benchmark | Stock `Qwen3.8-27B` (`T=1`, `64L`) | Looped `T=2` (`80L`, `ω=0`) | Looped `T=2 + LoopCD` (`ω=0.25`) | Looped `T=3` (`96L`, `ω=0`) | **Looped `T=3 + LoopCD` (`ω=0.15`, Default)** | Looped `T=4` (`112L`, `ω=0`) | Headline vs. Stock `Qwen3.8-27B` (`T=1`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Competitive Coding**<br>`LiveCodeBench v6` (`n=60` strat.) | `24k`: `56.7%` (`34/60`)<br>`64k`: `73.3%` (`44/60`, `24,630`t) | `24k`: **`75.0%`** (`45/60`)<br>`64k`: **`85.0%` (`51/60`, `12,052`t)** | *(see `sub40`)* | *(see `sub40`)* | *(see `sub40`)* | — | **`+18.3 pp` @ `24k` (`+11 / 0` losses)**<br>**`+11.7 pp` @ `64k` (`+9 / -2`) in `2.0×` fewer tokens** |
| **Competitive Coding**<br>`LiveCodeBench v6` (`sub40`, `n=40`) | `24k`: `55.0%` (`22/40`)<br>`64k`: `65.0%` (`26/40`, `27,374`t) | `24k`: `70.0%` (`28/40`)<br>`64k`: **`85.0%` (`34/40`, `14,381`t)** | `24k`: `75.0%` (`30/40`, `8,770`t) | `24k`: `67.5%` (`27/40`, `9,190`t) | `24k`: **`77.5%` (`31/40`, `8,917`t)** | — | **`+22.5 pp` @ `24k` (`T=3+CD`, `+9 / 0` losses)**<br>**`+20.0 pp` @ `64k` (`T=2`, `+8 / 0` losses)** |
| **Olympiad Math**<br>`AIME 2024` (`n=30` full) | `24k`: `83.3%` (`25/30`)<br>`64k`: `86.7%` (`26/30`, `18,679`t)<br>`80k`: `93.3%` (`28/30`) | `83.3%` (`25/30`, `10,471`t) | **`93.3%` (`28/30`, `9,009`t)** | `86.7%` (`26/30`, `9,788`t) | `86.7%` (`26/30`, `9,635`t) | — | **`+10.0 pp` @ `24k` (`+3 / 0` losses)**<br>**`+6.6 pp` @ `64k` & ties `80k` Stock in `2.1×` fewer tokens** |
| **Olympiad Math**<br>`AIME 2025` (`n=30` full) | `24k`: `73.3%` (`22/30`)<br>`64k`/`80k`: `90.0%` (`27/30`, `19,021`t) | `24k`: `80.0%` (`24/30`)<br>`64k`: `83.3%` (`25/30`, `15,543`t)\* | `24k`: `83.3%` (`25/30`, `9,864`t) | `24k`: `86.7%` (`26/30`, `9,137`t) | **`24k`: `90.0%` (`27/30`, `9,957`t)** | `24k`: `83.3%` (`25/30`, `10,290`t) | **`+16.7 pp` @ `24k` (`+6 / -1`)**<br>**Matches `64k`/`80k` Stock `90.0%` in `1.9×` fewer tokens** |
| **Direct Code Gen**<br>`HumanEval+ Direct` (`n=164`, no `<think>`) | `79.9%` (`131/164`, `255`t) | **`80.5%` (`132/164`, `237`t)** | **`80.5%` (`132/164`, `237`t)** | — | — | — | **`+0.6 pp` (`+4 / -3`) — zero Direct-mode degradation** |
| **General Reasoning**<br>`MMLU-Pro` (`n=100`, 14-cat strat.) | `24k`: `86.0%` (`86/100`)<br>`64k`: `87.0%` (`87/100`, `4,030`t) | **`87.0%` (`87/100`, `1,523`t)** | `86.0%` (`86/100`, `1,230`t) | — | — | — | **`+1.0 pp` @ `24k` & ties `64k` Stock in `2.6×` fewer tokens** |
| **Bug Repair**<br>`HumanEvalFix Python` (`n=164` full) | `24k`: `98.2%` (`161/164`)<br>`64k`: `98.8%` (`162/164`, `2,289`t) | `95.7%` (`157/164`, `320`t) | `95.1%` (`156/164`, `297`t) | `95.1%` (`156/164`, `369`t) | `94.5%` (`155/164`, `350`t) | **`96.3%` (`158/164`, `305`t)** | **`-1.9 pp` @ `24k` / `-2.5 pp` @ `64k` (`T=4`) in `7.5×` fewer tokens** |
| **Graduate Science**<br>`GPQA Diamond` (`n=198` full) | `24k`: `80.8%` (`160/198`)<br>`64k`: `86.4%` (`171/198`, `17,085`t) | `24k`: **`80.8%`** (`160/198`)<br>`64k`: `80.8%` (`4,740`t) | — | — | — | — | **Exact tie @ `24k` (`+13 / -13`) in `3.6×` fewer tokens; `-5.6 pp` @ `64k`** |
| **Graduate Science**<br>`GPQA Gate-50` (`n=50` diagnostic) | `24k`: `86.0%` (`43/50`)<br>`64k`: `94.0%` (`47/50`, `17,250`t) | `80.0%` (`40/50`, `5,427`t) | `76.0%` (`38/50`, `5,564`t) | `68.0%` (`34/50`, `5,488`t) | `80.0%` (`40/50`, `5,529`t) | **`82.0%` (`41/50`, `5,077`t)** | **Depth scales `80.0% (T=2) → 82.0% (T=4)`; `ω=0.15` recovers `+12.0 pp` at `T=3`** |

*\*Note: `ckpt_300` scored `93.3%` (`28/30`, `+3.3 pp` above `64k`/`80k` Stock) on `AIME 2025` at `T=2`, while `ckpt_200` won the overall composite tournament (`82.24%` vs `82.04%`) via stronger `LiveCodeBench v6` (`85.0%` vs `80.0%`) and `GPQA Gate-50` (`80.0%` vs `78.0%`).*

---

## 3. Isolated `LoopCD-Hidden` Ablation (`LoopCD` ON vs. `LoopCD` OFF at Same `T`)

Exact item-level paired comparison on `ckpt_200` holding checkpoint, loop depth `T`, `24k` token cap, and per-item seeds (`seed = 42 + i`) constant:

### 3.1 `T=2` (`ω = 0.25, ref="first"` vs. `T=2, ω = 0`) — Domain-Specific (`+0.5 pp` Net)

| Benchmark (`24k` paired) | `T=2` (`LoopCD` OFF) | `T=2` (`LoopCD` ON, `ω=0.25`) | **Isolated `LoopCD` Delta (`+Wins / -Losses`)** | `24k` Token Change |
|---|---:|---:|---:|---:|
| **AIME 2024 (`n=30`)** | `83.3%` (`25/30`) | **`93.3%` (`28/30`)** | **`+10.0 pp` (`+3 / -0`)** | `-14.0%` (`10,471 → 9,009`) |
| **LiveCodeBench v6 (`n=40`)** | `70.0%` (`28/40`) | **`75.0%` (`30/40`)** | **`+5.0 pp` (`+2 / -0`)** | `+2.3%` (`8,569 → 8,770`) |
| **AIME 2025 (`n=30`)** | `80.0%` (`24/30`) | **`83.3%` (`25/30`)** | **`+3.3 pp` (`+3 / -2`)** | `-3.1%` (`10,179 → 9,864`) |
| **HumanEvalFix (`n=164`)** | **`95.7%`** (`157/164`) | `95.1%` (`156/164`) | `-0.6 pp` (`+2 / -3`) | `-7.5%` (`321 → 297`) |
| **MMLU-Pro (`n=100`)** | **`87.0%`** (`87/100`) | `86.0%` (`86/100`) | `-1.0 pp` (`+2 / -3`) | `-19.2%` (`1,523 → 1,230`) |
| **GPQA Gate-50 (`n=50`)** | **`80.0%`** (`40/50`) | `76.0%` (`38/50`) | **`-4.0 pp` (`+5 / -7`)** | `+8.8%` (`5,115 → 5,564`) |
| **HumanEval+ Direct (`n=164`)** | `80.5%` (`132/164`) | `80.5%` (`132/164`) | `0.0 pp` *(gated `ω=0` on Direct)* | `0.0%` (`237 → 237`) |
| **All `414` Thinking Items Pooled** | `87.2%` (`361/414`) | **`87.7%` (`363/414`)** | **`+0.5 pp` (`+17 wins / -15 losses`)** | ~`-8%` tokens |

### 3.2 `T=3` (`ω = 0.15, ref="prev"` vs. `T=3, ω = 0`) — Broad `3:1` Win (`+3.2 pp` Net)

| Benchmark (`24k` paired) | `T=3` (`LoopCD` OFF) | **`T=3` (`LoopCD` ON, `ω=0.15`)** | **Isolated `LoopCD` Delta (`+Wins / -Losses`)** | `24k` Token Change |
|---|---:|---:|---:|---:|
| **GPQA Gate-50 (`n=50`)** | `68.0%` (`34/50`) | **`80.0%` (`40/50`)** | **`+12.0 pp` (`+7 / -1`)** | `+0.7%` (`5,488 → 5,529`) |
| **LiveCodeBench v6 (`n=40`)** | `67.5%` (`27/40`) | **`77.5%` (`31/40`)** | **`+10.0 pp` (`+4 / -0`)** | `-3.0%` (`9,190 → 8,917`) |
| **AIME 2025 (`n=30`)** | `86.7%` (`26/30`) | **`90.0%` (`27/30`)** | **`+3.3 pp` (`+2 / -1`)** | `+9.0%` (`9,137 → 9,957`) |
| **AIME 2024 (`n=30`)** | `86.7%` (`26/30`) | `86.7%` (`26/30`) | **`0.0 pp` (`+2 / -2`)** | `-1.6%` (`9,788 → 9,635`) |
| **HumanEvalFix (`n=164`)** | **`95.1%`** (`156/164`) | `94.5%` (`155/164`) | `-0.6 pp` (`+0 / -1`) | `-5.2%` (`369 → 350`) |
| **All `314` Thinking Items Pooled** | `85.7%` (`269/314`) | **`88.9%` (`279/314`)** | **`+3.2 pp` (`+15 wins / -5 losses`)** | ~`0%` tokens |

---

## 4. Single Default Decision: Why `T=3 + LoopCD (ω=0.15, ref="prev")` Is the Default

1. **Beats `T=2` Without Any Science Trade-Off:** Across the `314` shared `24k` items, `T=3 + LoopCD (ω=0.15)` beats unguided `T=2` (`88.9%` vs. `87.3%` pooled: **`+10.0 pp` on `AIME 2025`**, **`+7.5 pp` on `LiveCodeBench`**, **`+3.4 pp` on `AIME 2024`**, and **ties `GPQA Gate-50` at `80.0%`**). Because Pass 1 already completed representation setup, `(m_2 - m_1)` is a clean reasoning-refinement vector that cures unguided `T=3`'s variance without truncating science chains.
2. **Modest `+20%` Per-Token Cost Over `T=2`, Still `1.3×–4.3×` Faster End-to-End Than Stock `T=1`:** `T=3` executes `96` effective layers (`24` full-attention KV layers + `72` fixed-size GDN states) vs. `80` at `T=2` and `64` at Stock `T=1`, yet generates `2.0×–6.5×` fewer `<think>` tokens than Stock `T=1`.
3. **Configuration Defaults (`vllm_looped_qwen38` & `mlx-serve`):**
   - **Standard Default:** `num_passes = 3`, `loopcd = {"mode": "hidden", "omega": 0.15, "ref": "prev"}` (thinking-only; `0.0` when `thinking=False`).
   - **Memory-Constrained Local Fallback (`24–32 GB` Macs at `32k–64k` context or pure `Direct` autocomplete):** `num_passes = 2`, `omega = 0.0` (saves `4` KV layers and `+20%` single-stream `tok/s`).
