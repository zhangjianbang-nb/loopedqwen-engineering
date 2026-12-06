# Looped Qwen3.8-Flash-Next (`qwen4_exp`) — Architecture & Training/Serving Design Spec

## 1. Goal & Scope

Extend our frozen-trunk `gated_workspace` recurrent-depth + `LoopCD-Hidden` + native `MTP` retrofit from dense `Qwen/Qwen3.8-27B` (`qwen3_5`) to **`Qwen/Qwen3.8-Flash-Next`** (`model_type: "qwen4_exp"` / `"qwen4_exp_text"`, `Qwen4ExpForConditionalGeneration`).

Hard operational constraints for development & verification:
- **Zero model downloads & zero multi-GB server residency** during local development (`HF_HUB_OFFLINE=1`; verified via miniature `qwen4_exp` synthetic checkpoints that exercise every structural path — `hc_count=4`, `PLE` n-gram lookup + EOS reset, `QSA` sparse block selection past `indexer_budget`, `top_k < num_experts` MoE routing, `SigmoidRMSNormGated` GatedDeltaNet, fused vs. unfused `mtplx` linear packs, and `Qwen4ExpMTP` — in `< 50 MB` RAM).
- **100% weight-key & runtime compatibility** with both raw HuggingFace / `mlx-community` checkpoints and forged `mtplx` packs (`Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed`), plus a matching zero-fork `vLLM` plugin class (`LoopedQwen4ExpForCausalLM` / `LoopedQwen4ExpForConditionalGeneration`).

---

## 2. Exact `Qwen3.8-Flash-Next` (`qwen4_exp`) Trunk Anatomy vs. `Qwen3.8-27B`

| Component | `Qwen3.8-27B` (`qwen3_5`) | `Qwen3.8-Flash-Next` (`qwen4_exp`) | Design Consequence for Looping |
|---|---|---|---|
| **Layers & Macro-Blocks** | `64` (`16 × [3 GDN + 1 Full Attn]`) | `48` (`12 × [3 GDN + 1 QSA]`) | Core loop `16..31` (`4` macro-blocks = `16` layers) or `16..28` (`12` layers); multiples of `4` |
| **Hidden & Residual Stream** | Single stream `[B, S, 5120]` | **4 Hyper-Connection streams** (`hc_count=4`, `hidden_size=2560`, `hc_lowrank=320`) → `[B, S, 10240]` | `embed_tokens` tiles `4×` before L0; `WorkspaceEntry`, `CrossPassMixer`, and `LoopCD-Hidden` must preserve per-stream norms across `[B, S, 4, 2560]` |
| **Layer & Final Norms** | `input_layernorm`, `post_attention_layernorm`, `model.norm` | **None** — replaced by per-sublayer `GatedResidual.hc_norm` (`GroupedRMSNorm(10240, 2560)`) and final `hyper_connection_mixer` (`[10240] → [2560]`) | `_head()` runs `coda` → `hyper_connection_mixer` (`[10240] → [2560]`) → `lm_head` (no extra `RMSNorm` after `hyper_connection_mixer`!) |
| **FFN / MoE** | Dense SwiGLU (`17408`) | **512 routed SwiGLU experts** (`top_k=10`, `inter=640`, `softmax` then `top-k` renorm) + **1 shared expert** (`inter=640`) × `sigmoid(shared_expert_gate)` | Keep all `512` routed experts **100% frozen** (`~6B` active/tok); attach pass-conditioned LoRA to `shared_expert` + `mlp.gate` router |
| **Linear Attention (GDN)** | `16` K-heads (`128`), `48` V-heads (`128`), `silu` gated norm | Same head dims (`conv_dim=10240`), **`sigmoid` gated norm** (`SigmoidRMSNormGated`, 1-centered weight), exact `l2norm` (`sum(x²) + 1e-6`) | Preserve log-space chunked WY scan in training + `SigmoidRMSNormGated` + exact `l2norm`; support both unfused `in_proj_{qkv,z,b,a}` and fused `mtplx` `in_proj_fused` |
| **Full / Sparse Attention** | Standard GQA (`24` Q / `4` KV, `d=256`, `rot=0.25`) | **QSA** (`24` Q / `2` KV, `d=256`, `rot=0.25`, `theta=1e7`) + **`QSAIndexer`** (`4` Q / `1` KV, `d=128`, `budget=2048`, `ratio=4`, `block_topk=512`) | Per-pass `QSACache` during inference; **pure-functional stateless QSA mask** (`stop_gradient` block selection) when `cache=None` so `mx.checkpoint` never mutates state in-place |
| **PLE (`ple_layer_ids=[2]`)** | None | **51.2B N-gram lookup** (`320M × 160`, `16` hash heads, EOS-reset shift, dilated depthwise `conv_k=4, dil=3`) at **1-indexed layer 2 = physical `layers[1]`** | Strictly inside frozen `prelude` (`0..15`): queried **once** per token, detached by `compute_stem`, `ArraysCache(size=4)` for cached decode/rollback |
| **Native MTP Head** | `[norm_e(e), norm_h(h_pre_norm)] → fc(2d→d)` + 1 Full-Attn dense layer + `norm` | **Pre-mixer widened stream `[B, S, 10240]`** → `fc_h(norm_h(w).view(4, d)) + fc_e(norm_e(e))[:, :, None, :]` → 1 QSA+MoE `DecoderLayer` → `mtp.hyper_connection_mixer` → `lm_head` | `return_hidden=True` must emit the **pre-`hyper_connection_mixer` `[B, S, 10240]` widened stream**, NOT the post-mixer `[B, S, 2560]` vector |

---

## 3. Mathematical Formulation of Multi-Stream Recurrent Looping (`hc_count = 4`)

Let $H = 4$ (`hc_count`), $d = 2560$ (`hidden_size`), and $W = H \cdot d = 10240$. Between any two decoder layers, the hidden state is $X \in \mathbb{R}^{B \times S \times W}$, viewed per stream as $\tilde{X} \in \mathbb{R}^{B \times S \times H \times d}$.

### 3.1 Per-Stream Grouped Normalization & Ratio-Preserving RMS Scaling
In `qwen4_exp`, the 4 Hyper-Connection streams carry distinct learned magnitudes (`GroupedRMSNorm(W, group_size=d)` normalizes each $d$-dimensional stream independently inside `GatedResidual`, while additive writes $X'_c = X_c + \text{inject}_c Y$ and `Qwen4ExpMTP.pre_fc_norm_hidden` (`RMSNorm(10240)`) depend on the **relative inter-stream ratios** $\sigma_0 : \sigma_1 : \sigma_2 : \sigma_3$).

We therefore distinguish two RMS scaling primitives:
1. **Per-stream anchor RMS scaling** (used inside `HCWorkspaceEntry` on already stream-normalized $N_s = \operatorname{GroupedRMSNorm}_{H,d}(S_{p-1})$):
   $$\sigma_{A, c} = \sqrt{\frac{1}{d}\sum_{j=1}^{d} A_{\dots, c, j}^2 + \varepsilon}, \qquad \hat{S}_{\dots, c, :} = N_{s, \dots, c, :} \cdot \sigma_{A, c}$$
   This matches each stream to anchor $A$'s per-stream scale without dividing out `norm_s.weight` gains or amplifying near-zero streams.
2. **Global ratio-preserving RMS matching** $\operatorname{rms\_match\_global}(U, R)$ across all $W = H \cdot d$ features (used in `LoopCD-Hidden` before `coda`):
   $$\hat{U} = U \cdot \frac{\sqrt{\frac{1}{W}\sum_{k=1}^{W} R_{\dots, k}^2 + \varepsilon}}{\sqrt{\frac{1}{W}\sum_{k=1}^{W} U_{\dots, k}^2 + \varepsilon}}$$
   This bounds total 4-stream energy to $\|M_{\text{final}}\|_{\text{RMS}}$ while **preserving exact extrapolated inter-stream ratios** $\sigma_0 : \sigma_1 : \sigma_2 : \sigma_3$ entering Coda and `MTP.pre_fc_norm_hidden`.

### 3.2 `HCWorkspaceEntry` (Before Core Pass $p \ge 1$)
Given frozen prelude anchor $A \in \mathbb{R}^{B \times S \times W}$ (`layers[core_start - 1]` output) and previous core pass output $S_{p-1} \in \mathbb{R}^{B \times S \times W}$, with pass index $p_{\text{idx}} = p - 1$ and remaining passes $r_{\text{idx}} = T - 1 - p$:
1. Per-stream grouped norms (`eps = rms_norm_eps = 1e-6`, FP32 weights init `1.0`, fused via `mx.fast.rms_norm` to preserve `bf16` dtype):
   $$N_s = \operatorname{GroupedRMSNorm}_{H, d}(S_{p-1}), \qquad N_a = \operatorname{GroupedRMSNorm}_{H, d}(A)$$
2. Per-stream anchor-scaled state target:
   $$\hat{S}_{\dots, c, :} = N_{s, \dots, c, :} \cdot \sigma_{A, c}$$
3. Cross-stream + within-stream low-rank update (`entry_rank = 128`):
   $$\Delta_{\text{entry}} = \big([N_s, N_a] \, W_{\text{entry}, A}^\top\big) W_{\text{entry}, B}^\top, \qquad W_{\text{entry}, A} \in \mathbb{R}^{r \times 2W},\; W_{\text{entry}, B} \in \mathbb{R}^{W \times r}$$
   with $W_{\text{entry}, A} \sim \mathcal{N}(0, (2W)^{-1/2})$ and $W_{\text{entry}, B} \sim \mathcal{N}(0, 10^{-6})$ (small non-zero so $\partial \mathcal{L} / \partial g_{\text{mix}} \ne 0$ at step 0 while $g_{\text{mix}} = 0$ keeps step-0 output bit-identical!).
4. Pass/remaining-conditioned gates $g_s, g_m \in \mathbb{R}^{W}$ (all base, `pass`, and `rem` tables initialized to `0.0`):
   $$X_0^{(p)} = A + \tanh(g_s(p_{\text{idx}}, r_{\text{idx}})) \odot (\hat{S} - A) + g_m(p_{\text{idx}}, r_{\text{idx}}) \odot \Delta_{\text{entry}}$$
   - **Step-0 invariant:** $g_s = 0, g_m = 0 \implies X_0^{(p)} \equiv A$ **bit-for-bit** (with an `eval()` zero-gate fast path preserving even IEEE-754 `bf16(-0.0)` `uint16` sign bits).
   - **Step-0 gradient flow:** $\hat{S} - A \ne 0$ and $\Delta_{\text{entry}} \ne 0$, so **both $g_s$ and $g_m$ receive non-zero gradients on optimizer step 0** while `W_entry_B` gets gradients on step 1 as soon as $g_m \ne 0$.

### 3.3 `HCCrossPassMixer` (Before Each Core Layer $i \in \{0, \dots, L_{\text{core}}-1\}$ on Pass $p \ge 1$)
Given current pass stream $X \in \mathbb{R}^{B \times S \times W}$ and previous pass core summary $M_{p-1} \in \mathbb{R}^{B \times S \times W}$:
$$U = \operatorname{GroupedRMSNorm}_{H, d}(M_{p-1}), \qquad \Delta_{\text{mix}} = (U \, W_{\text{mix}, A}^\top) W_{\text{mix}, B}^\top$$
$$X_{\text{mixed}} = X + \delta\kappa(p_{\text{idx}}, r_{\text{idx}}) \odot X + \gamma(p_{\text{idx}}, r_{\text{idx}}) \odot \Delta_{\text{mix}}$$
with $W_{\text{mix}, A} \in \mathbb{R}^{r \times W}$, $W_{\text{mix}, B} \in \mathbb{R}^{W \times r}$ ($\mathcal{N}(0, 10^{-6})$), and $\gamma, \delta\kappa \in \mathbb{R}^{W}$ zero-initialized (no weight decay on any 1D norm/gate).

### 3.4 Multi-Stream `LoopCD-Hidden` (Inference-Time Contrastive Exit Before `coda`)
At inference (`not self.training`, $T \ge 2$, $\omega \ne 0$), given `core_outs = [S_0, S_1, ..., S_{T-1}]`:
$$M_{\text{final}} = \operatorname{float32}(S_{T-1}), \qquad M_{\text{ref}} = \operatorname{float32}(S_0 \text{ if ref=='first' else } S_{T-2})$$
$$H_{\text{raw}} = M_{\text{final}} + \omega (M_{\text{final}} - M_{\text{ref}})$$
$$H_{\text{cd}} = \operatorname{rms\_match\_global}(H_{\text{raw}}, M_{\text{final}})$$
Default at $T=3$: $\omega = 0.15$, `ref = "prev"` ($S_1$), global ratio-preserving RMS-matched (`0` extra FLOPs, `0` extra cache).

---

## 4. LoRA Strategy on Sparse MoE + QSA + GatedDeltaNet (Fused & Unfused Safe)

### 4.1 What Gets LoRA vs. What Must Stay Frozen
1. **`linear_attn` (`GatedDeltaNet`, `3/4` of core/coda layers):**
   - `"routing_and_out"`: `in_proj_qkv` (`2560 → 10240`), `in_proj_z` (`2560 → 6144`), `in_proj_b` (`2560 → 48`), `in_proj_a` (`2560 → 48`), `out_proj` (`6144 → 2560`).
   - `"out_only"`: `out_proj` (`6144 → 2560`).
   - **Fused `mtplx` pack compatibility (`in_proj_fused`):** When a loaded `mtplx` model fused `[qkv | z | b | a]` into `la.in_proj_fused`, wrapping nonexistent `la.in_proj_qkv` would silently create dead parameters! Instead, we wrap `la.in_proj_fused` with `SlicedLoRALinear` (MLX) whose sub-adapters are registered and serialized under the **canonical unfused checkpoint keys** (`linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`)!
2. **`self_attn` (`QSA`, `1/4` of core/coda layers):**
   - `"routing_and_out"`: `q_proj` (`2560 → 12288`, covers both Q and output gate!), `k_proj` (`2560 → 512`), `v_proj` (`2560 → 512`), `o_proj` (`6144 → 2560`).
   - `"out_only"`: `o_proj` (`6144 → 2560`).
   - **Fused `mtplx` pack compatibility (`qkv_fused`):** Handled via `SlicedLoRALinear` on the `[q | k | v]` output slices (leaving any trailing `index_qk_proj` slice unmodified), serialized under canonical `self_attn.{q,k,v}_proj` keys.
   - **Why `self_attn.indexer.index_qk_proj` is NEVER wrapped with LoRA:** `QSAIndexer` uses `index_qk_proj` exclusively to form discrete `argpartition` block masks (`mx.bool_`). Its analytical gradient is identically zero (`0.0`) everywhere! Wrapping it would create dead parameters (`zero_grad_tensors > 0`). On pass $p \ge 1$, the input `mixed` entering `self_attn` already evolves, so the frozen indexer naturally updates its selected sparse context blocks when $S > 2048$.
3. **`mlp` (`SparseMoeBlock`, every layer):**
   - **512 routed experts (`mlp.switch_mlp`):** **100% FROZEN** (0 trainable params; avoids `512×` adapter bloat and preserves fused quantized `gather_qmm` kernels).
   - **Shared expert (`mlp.shared_expert`):** `"routing_and_out"` wraps `gate_proj` (`2560 → 640`), `up_proj` (`2560 → 640`), and `down_proj` (`640 → 2560`) (and supports `mtplx`'s `_FusedGateUpMLP` via `SlicedLoRALinear` on `[0:640]` and `[640:1280]`). `"out_only"` wraps `down_proj`.
   - **MoE Router (`mlp.gate`, `2560 → 512`):** Controlled by `lora_moe_router: bool = True` (with `router_lora_rank: int = 16`, `B = 0` init, active on `"routing_and_out"`).
     - *Gradient check:* In `SparseMoeBlock`, `gates = softmax(mlp.gate(x))`, `scores = take_along_axis(gates, inds)` (renormalized), and `y = sum_k(expert_k(x) * scores_k)`. Because `scores_k` multiplies `expert_k(x)` continuously, `mlp.gate` receives clean, exact gradients wrt the top-$k$ expert mixture weights while starting at `B = 0` (exact pass-0 routing at step 0, zero router thrashing).
   - **`mlp.shared_expert_gate` (`2560 → 1`):** Kept frozen (`out_dims = 1` would cap rank to 1 and add dispatch overhead for a single scalar gate).

### 4.2 Trainable Parameter Budget (`core = 16..32`, `coda_lora_layers = 8`, `rank = 16`, `mixer_rank = 128`, `entry_rank = 128`)
- `HCWorkspaceEntry` (`1×`): `~4.15M` params
- `HCCrossPassMixer` (`16×`): `16 × 2.75M = ~44.0M` params
- Core LoRAs (`16` layers: `12` GDN + `4` QSA + `16` shared_expert + `16` router): `~11.8M` params
- Coda LoRAs (`8` layers: `6` GDN + `2` QSA + `8` shared_expert + `8` router): `~5.8M` params
- **Total trainable adapter:** **`~65.8M` parameters** (`~131 MB` in BF16 / `~263 MB` in FP32 — **`0.053%` of the `125B` MoE backbone** and **`0.037%` of the `176B` full model**!).

---

## 5. Training & Cache Mechanics (Preventing Subtle Autograd / State Bugs)

### 5.1 Pure-Functional Stateless QSA when `cache=None` (Training & `mx.checkpoint`)
In `mtplx`, `Attention.__call__` requires a mutable `QSACache` (`cache.offset`, `cache.write_raw`, `cache.write_pooled`). Passing a mutable `QSACache` through `mlx.nn.utils.checkpoint` during backward recomputation would **advance `kv.offset` twice**, corrupting RoPE positions and crashing mask shapes!

Our standalone/wrapped `Qwen4ExpAttention` supports `cache=None` cleanly:
1. `pos_start = 0`, `positions = mx.arange(S, dtype=mx.int32)`.
2. If `self.indexer is None` or `(S // ratio) <= block_topk` (which holds for **all** sequences $S \le 2051$ at `budget = 2048, ratio = 4`!): sparse selection equals dense causal masking identically — skip indexer compute completely and pass a causal mask (`create_attention_mask(x, None)`).
3. If `S // ratio > block_topk` (e.g., long-context $S > 2051$ or miniature test configs with `budget = 8, ratio = 4, block_topk = 2`): compute the exact QSA block mask **statelessly inside `mx.stop_gradient(...)`** (project `index_qk_proj(mx.stop_gradient(x))`, pool `nb = S // ratio` blocks, `k_layernorm` + RoPE at `starts = arange(nb) * ratio`, `relu(q @ k_b^T).sum(axis=2) / sqrt(d_idx)`, tie-break `- blk * 1e-12`, `argpartition` top-`block_topk`, intersect `(tok_sel | tail) & causal`).
   - Verified invariant: uncached `forward(ids, cache=None)` matches cached prefill + step-by-step decode `forward(..., cache=cache)` to floating-point precision even when $S \gg \text{indexer\_budget}$!

### 5.2 PLE (`layers[1]`) & Detached Frozen Stem (`compute_stem`)
- Physical layer `1` (`ple_layer_ids = [2]`) always resides in `prelude` (`0..core_start-1`, enforced by `LoopedQwen38Flash.__init__`: raises `ValueError` if any `(ple_id - 1) >= core_start`).
- During training (`cache_prelude=True`), `compute_stem(tokens)` runs `embed_tokens -> tile(hc_count) -> prelude[0..15] -> pass_0 core[16..31]` under `self.eval()` with LoRA disabled and wraps `(anchor, s0)` in `mx.stop_gradient(...)`:
  - `PLE` (and its SSD-mmapped `ngram-table.safetensors` sidecar if attached) executes **once** in `eval()` outside `nn.value_and_grad`, never touching autograd or extra passes!
  - All `3 + 9 = 12` frozen GDN layers in `prelude + pass_0` use MLX's fused Metal `gated_delta_kernel`, while only the `12` core GDN layers on passes $p = 1..T-1$ + `6` coda GDN layers use our log-space chunked WY scan (`install_chunked_gated_delta_training`) for exact, overflow-free backward gradients.

### 5.3 Hybrid Cache Layout (`ArraysCache(4)` + `ArraysCache(2)` + `QSACache`) & Speculative Rollback
`LoopedQwen38Flash.make_loop_cache(T)` constructs `len(prelude) + T * len(core) + len(coda)` slots (`48 + 16*(T-1)` = `64` slots at `T=2`, `80` slots at `T=3`):
- `PLE` GDN layer (`layer 1`): `ArraysCache(size=4)` (`[gdn_conv, gdn_state, ple_conv, ple_ngram_prev]`).
- Pure GDN layers: `ArraysCache(size=2)` (`[gdn_conv, gdn_state]`).
- QSA layers (including independent per-pass slots in `core`!): `QSACache(compress_ratio)`.
- `snapshot_cache` / `restore_cache` / `clone_cache` in `speculative_flash.py` (and extended in `speculative.py`) natively handle `QSACache` (`(kv.offset, pooled_len)` O(1) rollback via `QSACache.trim()`, plus shallow contiguous cloning of `(keys, values, raw_keys, pooled)` for prefix caching) alongside `ArraysCache`!

### 5.4 Memory Footprint for Training & Serving
- **Single `141 GB` H200 (Cloud Training/Serving):**
  - Frozen `Qwen3.8-Flash-Next-FP8` (`~125 GB` MoE backbone in VRAM + `51.2B` Engram offloaded/mmapped in host RAM) OR `4-bit` (`~66 GB` VRAM) leaves `16–75 GB` for our `~66M`-param FP32 adapter (`0.26 GB` weights + `0.52 GB` AdamW states) and checkpointed `[1, 2048, 10240]` activations (`~3–6 GB`), fitting on **1× H200** without multi-node tensor parallelism.
- **128 GB Apple Silicon Mac (Inference / Short-Seq Adapter Calibration):**
  - 4-bit pack (`~66 GB` resident + SSD-mmapped `ngram-table.safetensors`) + `~131 MB` BF16 loop adapter + `0` duplicate expert weights fits comfortably in `128 GB` unified memory for serving (`mtplx` / `mlx-serve`), with extra passes adding only `~1.5B–2B` active parameters of compute per token.

---

## 6. Deliverables & Verification Gates

1. **`qwen4_exp_mlx.py`:** Self-contained, VJP-safe MLX implementation of `Qwen4Exp` (`TextArgs`, `ModelArgs`, `GroupedRMSNorm`, `SigmoidRMSNormGated`, `GatedDeltaNet` with exact `l2norm`, `GatedResidual`, `SafeSwitchGLU`, `SparseMoeBlock`, `QSACache`, `QSAIndexer` with both stateful `QSACache` and stateless `cache=None` modes, `NGramTable`/`PLELayer` with EOS-reset shift and `mtplx`/`mlx-serve` sidecar mmap reader, `Qwen4ExpMTP`, and `Model.sanitize` / `load_qwen4_exp_model` supporting raw HF BF16/FP8, `mlx-community`, `mlx-serve`, and `mtplx` checkpoint directories). Note: `mtplx` runtime `Model` instances are explicitly rejected with a clear `TypeError` directing callers to `load_qwen4_exp_model(...)` because `mtplx`'s custom Metal kernels and `SwitchGLU` lack autograd VJPs.
2. **`looped_qwen38_flash.py`:** `FlashLoopConfig`, `SlicedLoRALinear` (MLX), `HCWorkspaceEntry`, `HCCrossPassMixer`, `LoopedQwen38Flash` (supporting `T=1..8`, `LoopCD-Hidden` with per-stream RMS matching, `compute_stem` / `forward_from_stem`, `chunked_lm_ce_loss`, `Qwen4ExpMTP` `mtp_forward`, `DFlash2` taps, `save_adapters` / `load_adapters`, and `unwrap_lora`).
3. **`vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py`:** PyTorch/CUDA `HCPreFoldedWorkspaceEntry` + `HCPreFoldedCrossPassMixer` + `LoopedQwen4ExpModel` / `LoopedQwen4ExpForCausalLM` / `LoopedQwen4ExpForConditionalGeneration` registered lazily in `vllm_looped_qwen38/__init__.py` when `vllm.model_executor.models.qwen4_exp` is available.
4. **`tests/test_flash_loop_invariants.py`:** Comprehensive miniature-geometry test suite (`< 50 MB` RAM, zero downloads) verifying:
   - **Gate F0 (Architecture & Fused/Unfused Equivalences):** `PLE` EOS-reset hash, `GatedResidual` stream mixing, `QSA` stateless (`cache=None`) vs. stateful (`QSACache`) exact parity **past `indexer_budget`** (`S = 24 > budget = 8`), and unfused vs. `mtplx`-fused (`in_proj_fused`, `qkv_fused`, `_FusedGateUpMLP`) exact adapter weight & output equivalence!
   - **Gate F1 (Exact Step-0 Identity):** Stock `Qwen4Exp` vs. `LoopedQwen38Flash` at `T=1, 2, 3, 4` (`max |Δlogit| < 1e-5`).
   - **Gate F2A (Autoregressive + Speculative Cache Rollback Parity):** Multi-step decode at `T=3` with active perturbed `HCWorkspaceEntry` + `HCCrossPassMixer` + MoE/QSA/GDN LoRAs + `LoopCD-Hidden` (`ω = 0.15`), comparing cached decode (past `indexer_budget` AND across embedded `EOS` tokens for `PLE`!) + `QSACache`/`ArraysCache(4)` snapshot/rollback against full uncached forwards (`max |Δlogit| < 1e-3`, `100%` argmax match).
   - **Gate F2B (Gradient Flow, Zero Dead Params, Detached Stem Equivalence & Training Descent):** Exact loss & gradient match between `cache_prelude=False` and `cache_prelude=True` (`compute_stem`), **zero `zero-grad` tensors and zero `non-finite` tensors** across every trainable tensor (verifying `indexer` exclusion and `mlp.gate` router gradient flow), log-space WY GDN backward stability, `Qwen4ExpMTP` `mtp_forward` loss/grad flow, adapter `save_adapters`/`load_adapters` round-trip, and monotone multi-step AdamW loss descent.

---

## 7. Adversarial Design Review (Round 1) — Findings & Incorporated Fixes

An independent adversarial review cross-checked this spec against `mtplx/models/qwen4_exp.py`, `mlx_lm`, `dump_qwen4_exp_fixtures.py`, `mlx-serve/src/plugins/qwen4_exp/*`, and `libmlx.dylib` (`0.32.2`), surfacing **11 findings** (`4 CRITICAL`, `3 HIGH`, `2 MEDIUM`, `2 LOW`) — all resolved in the implementation:

1. **`[CRITICAL-1]` `mx.argpartition` VJP Crash in `SparseMoeBlock`:** In MLX `0.32.2`, `ArgPartition::vjp` returns `zeros_like` rather than cutting the autograd tape, causing `GatherAxis::vjp` (`take_along_axis`), `Gather::vjp` (`_gather_sort`), and `GatherQMM::vjp` to raise `ValueError: Cannot calculate VJP with respect to indices`. **Fix:** Wrap `inds = mx.stop_gradient(mx.argpartition(...)[..., -k:])` immediately in `SparseMoeBlock` and `SafeSwitchGLU` (plus a `float32` fallback for `GatherMM::eval_cpu` on CPU).
2. **`[CRITICAL-2]` Fused `mtplx` Module Compatibility & `SlicedLoRALinear` Discovery:** `mtplx` custom Metal kernels lack VJPs in training, fused projections return `list` splits (`_FusedGDNInProj`, `_FusedQSAQKV`) or fuse `swiglu` internally (`_FusedGateUpMLP`), and `model.load_weights(..., strict=False)` ignores virtual keys. **Fix:** Provide standalone `qwen4_exp_mlx.py` with unfused VJP-safe layers AND, when wrapping pre-fused `mtplx` modules, attach real `LoRAPair` submodules at canonical unfused attribute paths while holding private `_`-prefixed references on the list/SwiGLU wrappers and disabling custom inference kernels during `training`.
3. **`[CRITICAL-3]` `train_loop.py` & `speculative.py` Shape Contracts:**
   - `skip_lm_head=True` applies `self.hyper_connection_mixer(h_sliced)` (`[B, S_slice, 2560]`) for `chunked_lm_ce_loss` / `chunked_sparse_kl_loss`;
   - `return_hidden=True` emits the full un-sliced pre-mixer `[B, S, 10240]` 4-stream tensor for `Qwen4ExpMTP`;
   - `mtp_forward(..., return_normed=True)` returns post-`mtp.hyper_connection_mixer` `[B, S, 2560]` while `return_hidden=True` returns `(logits, h_mtp_[B, S, 10240])` (updating `cur_hid` across `num_draft > 1` in `speculative.py`);
   - `DFlash2` taps (`default = (5, 15, 25, 35, 45)` on 48L) contract each captured layer through `self.hyper_connection_mixer(h)` (`[B, S, 2560]`, matching `dflash.zig:1277`).
4. **`[CRITICAL-4]` `vLLM` `LoopedQwen4Exp` Cache-Prefix & 512-Expert Memory Guards:** Give each pass its own `QSAIndexer(..., prefix=...)` sharing only stateless weights; construct extra-pass layers one by one sharing `mlp.experts`, `mlp.shared_expert_gate`, `attn_hyper_connection`, and `mlp_hyper_connection` immediately; tile `4×` *after* multimodal splice; assert `(pid - 1) < core_start` for `ple_layer_ids`; finish Coda with `self.hyper_connection_mixer`.
5. **`[HIGH-5]` `Qwen4ExpMTP` `pos = 1..S` RoPE, Full-Prefix Block Alignment & `mtp_num_experts`:** Set `pos_offset = 1` on MTP (`QSACache(ratio, pos_offset=1)` and `pos_offset=1` when `cache=None`), support `logit_slice` after `mtp_forward` so QSA 4-token blocks stay aligned with prompt position `0`, and honor `mtp_num_experts` / `mtp_num_experts_per_tok`.
6. **`[HIGH-6]` Per-Tensor `(1 + w)` Norm Detection & `bf16`-Preserving `GroupedRMSNorm`:** Detect `0`-centered norms per tensor (`min < 0 and mean < 0.5`) so split-brain `mtplx` `mtp.safetensors` files never double-shift `hc_norm`, fuse `GroupedRMSNorm` scale inside `mx.fast.rms_norm`, and match `"norm"` in `is_no_weight_decay_key`.
7. **`[HIGH-7]` Module-Qualified `gd.gated_delta_update` + Masked/`S >= 1` Log-Space WY Scan:** Call `gd.gated_delta_update` via module reference and support `S >= 1` and `mask is not None` inside `_chunked_gated_delta_update`.
8. **`[MEDIUM-8]` Ratio-Preserving `LoopCD-Hidden` (`rms_match_global`) & Anchor-Scaled `HCWorkspaceEntry`:** Updated §3.1–§3.4 so `LoopCD-Hidden` preserves inter-stream ratios $\sigma_0 : \sigma_1 : \sigma_2 : \sigma_3$ entering Coda and `MTP.pre_fc_norm_hidden`.
9. **`[MEDIUM-9]` `QSACache` `offset == 0` Reset, Non-Aliased `clone_cache`, & `B >= 1` Support:** Implemented `QSACache.reset()` on `saved_offset == 0`, `+ 0` materialized buffer copies in `clone_cache`, and `B >= 1` support across `QSACache` and stateless `QSAIndexer`.
10. **`[LOW-10]` & `[LOW-11]` Step-0 `-0.0` Fast Path & Exact Parameter Budget:** Added `eval()` zero-gate short-circuit preserving `bf16(-0.0)` bits; exact default trainable parameter count (`core=16..32, coda_lora_layers=8, r_m=128, r_lora=16`) is `69.20M` (`4.26M` entry + `47.02M` mixers + `11.95M` core LoRA + `5.97M` coda LoRA).

---

## 8. Adversarial Code & Math Review (Round 2) — Findings & Incorporated Fixes

A second independent reviewer audited every line of implemented code against `mtplx/models/qwen4_exp.py`, `mtplx/commands/forge_qwen4_exp.py`, `transformers/models/qwen4_exp/modeling_qwen4_exp.py`, `dump_qwen4_exp_fixtures.py`, and `mlx-serve/src/plugins/qwen4_exp/*.zig`, confirming exact parity on YaRN RoPE (`rotary_dim=64` shared across `Attention` and `QSAIndexer`), `QSAIndexer` block scoring/tie-breaking, `Qwen4ExpMTP` `pos_offset=1` alignment & rollback, `GatedResidual`, `SigmoidRMSNormGated`, `PLELayer`, and log-space masked WY GDN backward, while surfacing **14 implementation bugs** (`3 CRITICAL`, `6 HIGH`, `4 MEDIUM`, `4 LOW` grouped) — all resolved and covered by regression tests:

1. **`[CRITICAL-1]` `mtplx` & `mlx-serve` Sidecar N-Gram Table Compatibility & Zero-RAM Pre-Detection (`qwen4_exp_mlx.py`):** `_MmapSidecarTable` now accepts both `mtplx` (`ngram.{weight,scales,biases}` + `ngram_bits`/`ngram_group_size`) and `mlx-serve` (`{weight,scales,biases}` in `ngram_table.bin` or `config["ngram_table"]["file"]`), `load_qwen4_exp_model` sets `ngram_sidecar=True` *before* constructing `Model(model_args)` whenever a sidecar file exists (preventing transient 102.4 GB allocation), and `NGramTable.attach_sidecar` drops `weight`.
2. **`[CRITICAL-2]` 3D `SwitchLinear` Quantization & Raw HF Expert Splitting in `load_flash_mtp_weights_into` (`speculative.py`):** Fixed `arr.ndim >= 2` (was `== 2`) so 3D `[num_experts, inter, hidden]` MTP routed experts quantize to `QuantizedSwitchLinear` on quantized `mtp.safetensors`, and added raw HF `.mlp.experts.{gate_up_proj,down_proj}` splitting + FP8 block dequantization.
3. **`[CRITICAL-3]` Single-Instantiation `vLLM` `LoopedQwen4ExpForCausalLM` & `LoopedQwen4ExpForConditionalGeneration` (`modeling_looped_qwen4_exp.py`):** Replaced `super().__init__` double-instantiation in `LoopedQwen4ExpForCausalLM` with direct `nn.Module.__init__` + `ParallelLMHead` + `LogitsProcessor`, and swapped `vq4.Qwen4ExpForCausalLM` inside `LoopedQwen4ExpForConditionalGeneration.__init__`'s `super().__init__` so `LoopedQwen4ExpModel` is constructed **once** with zero duplicate `static_forward_context` prefixes.
4. **`[HIGH-1]` `--resume` MTP Ordering & Flat-Key `AdamW` `--auto-resume` (`scripts/train_flash_loop.py`):** Moved `attach_mtp` *before* `model.load_adapters(args.resume)` so trained `mtp.*` LoRAs load cleanly, and replaced `opt.state = tree_unflatten(sub)` with `restore_flat_adamw_state(opt, sub)` so flat dotted keys preserve 100% of `AdamW` `m`/`v` moments across crash recovery.
5. **`[HIGH-2]` `vLLM` `_resolve_flash_loop_config` Bidirectional Precedence (`modeling_looped_qwen4_exp.py`, `modeling_looped_qwen3_5.py`):** Passed `default_core_start=16, default_core_end=32, default_coda_lora_layers=8` into `resolve_loop_config` rather than mutating `text_cfg.looped_qwen`, preserving both `--hf-overrides` on outer VLM `hf_cfg` and custom `ckpt.json` layer boundaries.
6. **`[HIGH-3]` `vLLM` `ple_input_ids` / Multimodal Fallback, `anchor_reset` & `residual_refine` Modes, and VLM RPCs (`modeling_looped_qwen4_exp.py`):** Added `ple_input_ids` + `reverse_embedding(inputs_embeds)` support, full `anchor_reset` / `residual_refine` (`residual_gates.{p-1}`) support, and `reload_loop_adapters` / `set_loop_cd_omega` RPC pass-throughs on `LoopedQwen4ExpForConditionalGeneration`.
7. **`[HIGH-4]` `attach_mtp(base)` `ModelArgs` Unwrapping, Idempotent LoRA Unfreeze, & `unwrap_lora` Cleanup (`speculative.py`, `looped_qwen38_flash.py`):** Extracted `TextArgs` cleanly when `attach_mtp` is called on top-level `qwen4_exp_mlx.Model`, unfroze existing `LoRALinear`/`LoRAPair` weights on re-attach, forwarded `fp32_lora_eval`, and restored `self.mtp` inside `LoopedQwen38Flash.unwrap_lora()`.
8. **`[HIGH-5]` Zero Dead `DFlash2` Bridges & Unbridged $T=1$ Teacher Taps (`looped_qwen38_flash.py`):** Instantiated `ResidualTapBridge` strictly on `dflash_tap_layers` (`(25, 35, 45)` in `>= core_start`, eliminating 29 dead bridges) and added `apply_bridge=False` on `compute_stem`, `head_from_core(ablate_coda_lora=True)`, and `ablate_adapters=True` so teacher `ref_taps` stay fixed at true stock $T=1$ representations.
9. **`[HIGH-6]` `T == 1` Normalization in `build_flash_step_loss` & Block-Scaled FP8 Dequantization (`scripts/train_flash_loop.py`, `qwen4_exp_mlx.py`):** Normalized single-pass `head_list` to `[head_list]` when `T == 1` and added `dequantize_fp8_weights` (`mx.from_fp8` × block-repeated `*_scale_inv` -> `bfloat16`).
10. **`[MEDIUM-1..4]` & `[LOW-1..4]` Polish:** Handled `0`-initialized HF norms (`w == 0`) and `qwen4_norm_convention` in `needs_zero_centered_norm_shift`; switched 6 boolean CLI flags to `argparse.BooleanOptionalAction`; dispatched `mask="causal"` in `Attention` when `sel_mask is None and kv_start == 0` to keep fused Flash-Attention VJP active; inferred per-module `(bits, group_size)` from `.scales` shapes in `load_qwen4_exp_model`; skipped non-final prefill vocab projections in `mtp_speculative_stream`; guarded `max_tokens <= 0` / empty prompt in `dflash_speculative_generate`; made `LoopedQwen38Flash.norm` a `@property`; and invalidated `_pristine_zero_init` inside `HCWorkspaceEntry.update()` / `HCCrossPassMixer.update()`.
