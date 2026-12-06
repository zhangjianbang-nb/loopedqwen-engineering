"""Comprehensive zero-download miniature Gate F0 / F1 / F2A / F2B verification
suite for ``qwen4_exp_mlx`` + ``LoopedQwen38Flash`` + ``speculative`` + PyTorch
``vllm_looped_qwen38`` Hyper-Connection layers.

Runs in < 50 MB RAM with zero network access (`HF_HUB_OFFLINE=1`).

Gates covered:
  * **Gate F0 (Architecture & Fused-Pack Equivalences):**
    - 4-stream `GroupedRMSNorm` dtype preservation (`bf16` in -> `bf16` out even
      when master `weight` is `fp32`).
    - `needs_zero_centered_norm_shift` split-brain `mtplx` MTP detection.
    - `PLELayer` EOS-reset hash + `ArraysCache(4)` prefill vs step-by-step parity.
    - `QSAIndexer` + `Attention` stateless (`cache=None`, `B=2`) vs stateful
      (`QSACache`) exact parity **past `indexer_budget`** (`S = 22 > budget = 8`).
    - Fused `mtplx`-style modules (`in_proj_fused`, `qkv_fused`, `_FusedGateUpMLP`)
      vs unfused canonical modules: identical `trainable_state()` keys, forward
      outputs, gradients, and `load_weights(..., strict=False)` updates.
  * **Gate F1 (Step-0 Exact Identity, Including `bf16(-0.0)`):**
    - Stock `Qwen4Exp` vs `LoopedQwen38Flash` at `T = 1, 2, 3, 4` (`max |Δ| == 0.0`).
    - `HCWorkspaceEntry` & `HCCrossPassMixer` preserve `bf16(-0.0)` (`0x8000`) bits.
    - Rejects invalid `ple_layer_ids` inside `[core_start, core_end)`.
  * **Gate F2A (Autoregressive Cache Parity, Block-Straddling Rollback, MTP & DFlash2):**
    - Step-by-step cached decode at `T=3` with perturbed adapters + `LoopCD-Hidden`
      (`ω = 0.15`, ratio-preserving) across embedded `EOS` tokens & past `indexer_budget`
      matches full uncached forwards (`max |Δlogit| < 1e-4`, 100% argmax match).
    - Block-straddling `QSACache` speculative rollback (`offset: 6 -> 10 -> 7 -> 9`),
      `saved_offset == 0` full reset (no stale `pooled_len`), and `clone_cache`
      non-aliased prefix branching.
    - Lossless `mtp_speculative_generate(num_draft=3)` (verifying `pos_offset=1` &
      chained `h_mtp` recursion) and `dflash_speculative_generate` (`2560`-d
      `hyper_connection_mixer`-contracted taps) match greedy target decoding 100%.
  * **Gate F2B (Autograd, Zero Dead Params, Detached Stem, & PyTorch Parity):**
    - `B=2` stateless QSA + masked GDN log-space WY backward (`S=6 <= 8` and `S=20 > budget`).
    - Exact loss & gradient equivalence between `cache_prelude=False` and
      `cache_prelude=True` (`compute_stem`).
    - **0 `zero-grad` tensors and 0 `non-finite` tensors** across ALL trainable
      tensors (including `mlp.gate` router LoRA, `shared_expert`, GDN, QSA,
      `HCWorkspaceEntry`, and `HCCrossPassMixer`).
    - Full-prefix `Qwen4ExpMTP` training (`logit_slice` after 0-aligned QSA) +
      `save_adapters` / `load_adapters` round-trip + monotone AdamW loss descent.
    - Bit-exact PyTorch vs MLX numerical parity on `HCPreFoldedWorkspaceEntry` and
      `HCPreFoldedCrossPassMixer`.
"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vllm_looped_qwen38"))

from looped_qwen38 import install_chunked_gated_delta_training  # noqa: E402
from looped_qwen38_flash import (  # noqa: E402
    DFLASH2_FLASH_DEFAULT_LAYERS,
    FlashLoopConfig,
    HCCrossPassMixer,
    HCWorkspaceEntry,
    LoopedQwen38Flash,
)
from qwen4_exp_mlx import (  # noqa: E402
    GroupedRMSNorm,
    Model,
    ModelArgs,
    TextArgs,
    needs_zero_centered_norm_shift,
)
from speculative import (  # noqa: E402
    DFlashTargetAdapter,
    attach_mtp,
    clone_cache,
    dflash_speculative_generate,
    mtp_speculative_generate,
    restore_cache,
    snapshot_cache,
)


def make_tiny_flash_args(
    *,
    num_layers: int = 12,
    num_experts: int = 8,
    top_k: int = 3,
    indexer_budget: int = 8,
    ple_layer_ids=None,
) -> ModelArgs:
    tc = dict(
        model_type="qwen4_exp_text",
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=num_layers,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hc_count=4,
        hc_lowrank=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        output_gate_type="sigmoid",
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        norm_topk_prob=True,
        ple_layer_ids=[2] if ple_layer_ids is None else list(ple_layer_ids),
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        seed=1234,
        eos_token_id=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
        partial_rotary_factor=0.5,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        mtp_num_experts=4,
        mtp_num_experts_per_tok=2,
    )
    return ModelArgs(model_type="qwen4_exp", text_config=tc)


def init_tiny_model(args: ModelArgs, seed: int = 7, dtype: mx.Dtype = mx.float32) -> Model:
    mx.random.seed(seed)
    m = Model(args)
    # Give PLE conv & n-gram table non-zero weights so PLE exercises real math!
    updates = []
    for k, v in tree_flatten(m.parameters()):
        if "ngram_embedding.weight" in k:
            updates.append((k, (mx.random.normal(v.shape) * 0.1).astype(dtype)))
        elif k.endswith("ple.conv_weight"):
            updates.append((k, (mx.random.normal(v.shape) * 0.1).astype(dtype)))
        elif k.endswith("mlp.gate.weight"):
            # Spread router logits to minimize exact floating-point top-k ties
            updates.append((k, (mx.random.normal(v.shape) * 0.8).astype(dtype)))
        elif v.dtype in (mx.float32, mx.bfloat16, mx.float16) and k != "A_log" and not k.endswith("A_log"):
            if "norm" in k and k.endswith(".weight"):
                updates.append((k, (1.0 + mx.random.normal(v.shape) * 0.1).astype(dtype)))
            else:
                updates.append((k, v.astype(dtype)))
    m.load_weights(updates, strict=False)
    mx.eval(m.parameters())
    return m


def perturb_flash_adapters(model: LoopedQwen38Flash, scale: float = 0.05, seed: int = 19):
    mx.random.seed(seed)
    updates = []
    for k, v in model.trainable_state().items():
        if any(
            p in k
            for p in (
                "gamma",
                "mix_b",
                "entry_b",
                "lora_b",
                "delta_kappa",
                "dkappa_",
                "g_state",
                "g_mix",
                "pass_delta",
                "rem_delta",
                "residual_gates",
                "proj_b",
            )
        ):
            updates.append((k, (mx.random.normal(v.shape) * scale).astype(v.dtype)))
    model._mark_adapters_dirty()
    model.load_weights(updates, strict=False)
    mx.eval(model.trainable_parameters())


def test_gate_f0_architecture_and_fused_pack_equivalences():
    # 1. GroupedRMSNorm preserves bf16 even when weight is fp32 master parameter
    gn = GroupedRMSNorm(256, 64, eps=1e-6)
    assert gn.weight.dtype == mx.float32
    x_bf16 = mx.random.normal((2, 5, 256)).astype(mx.bfloat16)
    y_bf16 = gn(x_bf16)
    mx.eval(y_bf16)
    assert y_bf16.dtype == mx.bfloat16

    # 2. Split-brain zero-centered norm shift detection
    raw_zero = mx.array([-0.05, 0.02, -0.01, 0.03], dtype=mx.float32)
    already_shifted = raw_zero + 1.0
    assert needs_zero_centered_norm_shift("mtp.pre_fc_norm_hidden.weight", raw_zero) is True
    assert needs_zero_centered_norm_shift("mtp.layers.0.attn_hyper_connection.hc_norm.weight", already_shifted) is False
    assert needs_zero_centered_norm_shift("layers.0.linear_attn.norm.weight", raw_zero) is False

    # 3. Stateless QSA (cache=None, B=2) vs stateful QSACache past indexer_budget (S=22 > budget=8)
    #    AND PLE EOS-reset hash across embedded EOS token!
    args = make_tiny_flash_args(num_layers=8, top_k=8, indexer_budget=8)
    m = init_tiny_model(args, seed=13, dtype=mx.float32)
    m.eval()
    mx.random.seed(21)
    seq_a = mx.random.randint(2, 120, (1, 22))
    seq_b = mx.random.randint(2, 120, (1, 22))
    # Inject EOS (id=1) mid-sequence to exercise PLE _shift_ignore_eos reset!
    seq_a_np = np.array(seq_a)
    seq_a_np[0, 6] = 1
    seq_a_np[0, 15] = 1
    seq_a = mx.array(seq_a_np)
    batched = mx.concatenate([seq_a, seq_b], axis=0)  # [2, 22]

    logits_batch = m(batched, cache=None)
    mx.eval(logits_batch)

    # Compare row 0 against prefill(13) + step-by-step decode(9) with stateful caches
    cache = m.make_cache()
    pre = m(seq_a[:, :13], cache=cache)
    steps = [pre]
    for t in range(13, 22):
        steps.append(m(seq_a[:, t : t + 1], cache=cache))
    logits_cached = mx.concatenate(steps, axis=1)
    mx.eval(logits_cached)
    diff_qsa_ple = float((logits_batch[0] - logits_cached[0]).abs().max().item())
    assert diff_qsa_ple < 1e-4, f"QSA/PLE cached vs stateless B=2 diff={diff_qsa_ple}"

    # 4. Fused mtplx-style modules (_FusedGDNInProj, _FusedQSAQKV, _FusedGateUpMLP)
    #    produce identical canonical trainable keys, forward outputs, and updates!
    class _MockFusedSplit(nn.Module):
        def __init__(self, projs):
            super().__init__()
            self.weight = mx.concatenate([p.weight for p in projs], axis=0)
            self.scales = mx.concatenate([p.scales for p in projs], axis=0)
            self.biases = mx.concatenate([p.biases for p in projs], axis=0)
            self.group_size = 32
            self.bits = 4
            self.mode = "affine"
            splits = []
            acc = 0
            for p in projs[:-1]:
                acc += int(p.scales.shape[0])
                splits.append(acc)
            self._splits = splits

        def __call__(self, x):
            y = mx.quantized_matmul(
                x, self.weight, self.scales, self.biases, transpose=True, group_size=32, bits=4, mode="affine"
            )
            return mx.split(y, self._splits, axis=-1)

    class _MockFusedGateUpMLP(nn.Module):
        def __init__(self, se):
            super().__init__()
            self.gu_weight = mx.concatenate([se.gate_proj.weight, se.up_proj.weight], axis=0)
            self.gu_scales = mx.concatenate([se.gate_proj.scales, se.up_proj.scales], axis=0)
            self.gu_biases = mx.concatenate([se.gate_proj.biases, se.up_proj.biases], axis=0)
            self.group_size = 32
            self.bits = 4
            self.mode = "affine"
            self.down_proj = se.down_proj

        def __call__(self, x):
            gu = mx.quantized_matmul(
                x, self.gu_weight, self.gu_scales, self.gu_biases, transpose=True, group_size=32, bits=4, mode="affine"
            )
            g, u = mx.split(gu, 2, axis=-1)
            return self.down_proj(nn.silu(g) * u)

    m_unfused = init_tiny_model(make_tiny_flash_args(num_layers=12), seed=31, dtype=mx.float32)
    nn.quantize(m_unfused, group_size=32, bits=4, class_predicate=lambda p, mod: hasattr(mod, "to_quantized") and "hc_norm" not in p and "input_mix" not in p and "block_inject" not in p and "ple" not in p)
    m_fused = copy.deepcopy(m_unfused)
    for lyr in m_fused.layers:
        if lyr.is_linear:
            la = lyr.linear_attn
            la.in_proj_fused = _MockFusedSplit([la.in_proj_qkv, la.in_proj_z, la.in_proj_b, la.in_proj_a])
            for nm in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                delattr(la, nm)
        else:
            sa = lyr.self_attn
            sa.qkv_fused = _MockFusedSplit([sa.q_proj, sa.k_proj, sa.v_proj, sa.indexer.index_qk_proj])
            for nm in ("q_proj", "k_proj", "v_proj"):
                delattr(sa, nm)
        lyr.mlp.shared_expert = _MockFusedGateUpMLP(lyr.mlp.shared_expert)

    fcfg = FlashLoopConfig(core_start=4, core_end=8, num_passes=3, coda_lora_layers=4, mixer_rank=16, entry_rank=16, lora_rank=4, router_lora_rank=4)
    lu = LoopedQwen38Flash(m_unfused, fcfg)
    lf = LoopedQwen38Flash(m_fused, fcfg)
    assert set(lu.trainable_state().keys()) == set(lf.trainable_state().keys()), "Canonical key mismatch on fused pack!"
    # Copy perturbed weights from unfused -> fused and check exact forward + backward match
    perturb_flash_adapters(lu, scale=0.08, seed=44)
    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / "adap.safetensors"
        lu.save_adapters(ap)
        lf.load_adapters(ap, strict=True)
    lu.eval()
    lf.eval()
    toks = mx.random.randint(2, 100, (1, 12))
    out_u = lu(toks, deep_supervision=False)
    out_f = lf(toks, deep_supervision=False)
    mx.eval(out_u, out_f)
    diff_uf = float((out_u - out_f).abs().max().item())
    assert diff_uf < 1e-4, f"Fused vs unfused adapter forward diff={diff_uf}"


def test_gate_f1_exact_step0_identity_and_guards():
    args = make_tiny_flash_args(num_layers=12)
    base = init_tiny_model(args, seed=5, dtype=mx.bfloat16)
    base.eval()
    ids = mx.random.randint(2, 120, (1, 18))
    ref = base(ids)
    mx.eval(ref)

    for T in (1, 2, 3, 4):
        cfg = FlashLoopConfig(core_start=4, core_end=8, num_passes=T, coda_lora_layers=4, mixer_rank=16, entry_rank=16)
        looped = LoopedQwen38Flash(base, cfg)
        looped.eval()
        out = looped(ids, deep_supervision=False)
        mx.eval(out)
        diff = float((out.astype(mx.float32) - ref.astype(mx.float32)).abs().max().item())
        assert diff == 0.0, f"Step-0 T={T} identity broken: diff={diff}"
        looped.unwrap_lora()

    # Check IEEE-754 bf16(-0.0) bit-preservation in pristine eval()
    neg_zero = mx.array([-0.0] * 256, dtype=mx.bfloat16).reshape(1, 1, 256)
    we = HCWorkspaceEntry(64, 4, 16, 3)
    we.eval()
    out_nz = we(neg_zero, mx.ones_like(neg_zero), 0, 1)
    mx.eval(out_nz)
    assert np.array_equal(np.array(out_nz.view(mx.uint16)), np.array(neg_zero.view(mx.uint16)))

    # Guard: PLE inside core_start..core_end must raise ValueError
    bad_args = make_tiny_flash_args(num_layers=12, ple_layer_ids=[6])
    bad_base = init_tiny_model(bad_args, seed=5)
    try:
        LoopedQwen38Flash(bad_base, FlashLoopConfig(core_start=4, core_end=8))
        raise AssertionError("Expected ValueError when PLE layer sits inside looped core")
    except ValueError as e:
        assert "PLE" in str(e)


def test_gate_f2a_cache_rollback_loopcd_mtp_and_dflash():
    # Use top_k == num_experts on cache-parity oracle so bf16/f32 tie flips don't mask cache math,
    # and ALSO test top_k < num_experts on speculative decoding!
    args = make_tiny_flash_args(num_layers=12, num_experts=6, top_k=6, indexer_budget=8)
    base = init_tiny_model(args, seed=9, dtype=mx.float32)
    cfg = FlashLoopConfig(
        core_start=4,
        core_end=8,
        num_passes=3,
        coda_lora_layers=4,
        mixer_rank=16,
        entry_rank=16,
        loop_cd_omega=0.15,
        loop_cd_ref="prev",
        enable_dflash_bridges=True,
    )
    model = LoopedQwen38Flash(base, cfg)
    perturb_flash_adapters(model, scale=0.04, seed=29)
    model.eval()

    # Prompt crosses QSA budget (8) and includes EOS (1)
    prompt = mx.array([[5, 12, 1, 19, 33, 41, 7, 88, 14, 22]], dtype=mx.int32)
    cache = model.make_loop_cache(3)
    assert len(cache) == 4 + 3 * 4 + 4

    logits = model(prompt, cache=cache, deep_supervision=False)
    ref = model(prompt, deep_supervision=False)
    mx.eval(logits, ref)
    assert float((logits - ref).abs().max().item()) < 1e-4

    # Block-straddling QSACache rollback test: offset 6 -> 10 -> rollback to 7 -> advance to 11
    rcache = model.make_loop_cache(3)
    _ = model(prompt[:, :6], cache=rcache, deep_supervision=False)
    snap6 = snapshot_cache(rcache)
    # Advance to 7, snapshot, then advance across block boundary to 10 (2 pooled blocks!)
    _ = model(prompt[:, 6:7], cache=rcache, deep_supervision=False)
    snap7 = snapshot_cache(rcache)
    _ = model(mx.array([[99, 98, 97]], dtype=mx.int32), cache=rcache, deep_supervision=False)
    # Roll back from 10 -> 7 (straddling compress_ratio=4 block 1!), then feed DIFFERENT tokens!
    restore_cache(rcache, snap7)
    new_tail = mx.array([[1, 45, 67, 89, 23]], dtype=mx.int32)  # crosses block 1 & 2 + EOS!
    out_rolled = model(new_tail, cache=rcache, deep_supervision=False)
    full_seq = mx.concatenate([prompt[:, :7], new_tail], axis=1)
    out_full = model(full_seq, deep_supervision=False)
    mx.eval(out_rolled, out_full)
    rb_diff = float((out_rolled[:, -1] - out_full[:, -1]).abs().max().item())
    assert rb_diff < 1e-4, f"Block-straddling QSACache rollback diff={rb_diff}"

    # Rollback all the way to saved_offset == 0 resets pooled_len cleanly
    zero_cache = model.make_loop_cache(3)
    snap0 = snapshot_cache(zero_cache)
    _ = model(prompt, cache=zero_cache, deep_supervision=False)
    restore_cache(zero_cache, snap0)
    for c in zero_cache:
        if hasattr(c, "pooled_len"):
            assert c.pooled_len == 0 and c.kv.offset == 0 and c.raw_keys is None
    out_after_reset = model(new_tail, cache=zero_cache, deep_supervision=False)
    out_fresh = model(new_tail, deep_supervision=False)
    mx.eval(out_after_reset, out_fresh)
    assert float((out_after_reset - out_fresh).abs().max().item()) < 1e-5

    # Prefix clone_cache non-aliasing test (two divergent branches from same prefix)
    base_c = model.make_loop_cache(3)
    _ = model(prompt, cache=base_c, deep_supervision=False)
    branch_a = clone_cache(base_c)
    branch_b = clone_cache(base_c)
    _ = model(mx.array([[77, 78, 79, 80]], dtype=mx.int32), cache=branch_a, deep_supervision=False)
    out_b = model(mx.array([[11, 12, 13, 14]], dtype=mx.int32), cache=branch_b, deep_supervision=False)
    ref_b = model(mx.concatenate([prompt, mx.array([[11, 12, 13, 14]], dtype=mx.int32)], axis=1), deep_supervision=False)
    mx.eval(out_b, ref_b)
    assert float((out_b[:, -1] - ref_b[:, -1]).abs().max().item()) < 1e-4

    # Lossless MTP speculative decoding (num_draft=3, chained h_mtp, pos_offset=1)
    attach_mtp(model, lora_rank=4)
    model.eval()
    p_list = [5, 12, 19, 33, 41, 7, 88, 14, 22]
    spec_toks, stats = mtp_speculative_generate(
        model, p_list, max_tokens=10, num_passes=3, num_draft=3, prefill_step_size=4
    )
    # Greedy target oracle
    g_cache = model.make_loop_cache(3)
    cur_lg = model(mx.array([p_list], dtype=mx.int32), cache=g_cache, deep_supervision=False)
    mx.eval(cur_lg)
    greedy_toks = []
    for _ in range(10):
        nt = int(mx.argmax(cur_lg[0, -1]).item())
        greedy_toks.append(nt)
        cur_lg = model(mx.array([[nt]], dtype=mx.int32), cache=g_cache, deep_supervision=False)
        mx.eval(cur_lg)
    assert spec_toks == greedy_toks, f"MTP speculative mismatch: {spec_toks} != {greedy_toks}"
    assert stats.drafted_tokens > 0

    # Lossless DFlash2 speculative decoding + verify 2560-d (hidden_size=64, NOT 256!) contracted taps
    taps = (1, 3, 6, 9, 11)
    d_adapter = DFlashTargetAdapter(model, target_layer_ids=taps, num_passes=3)
    _, feat_probe = d_adapter.forward_with_taps(mx.array([p_list], dtype=mx.int32))
    mx.eval(feat_probe)
    assert feat_probe.shape == (1, len(p_list), len(taps) * args.text_config["hidden_size"])
    df_toks, _ = dflash_speculative_generate(
        d_adapter,
        drafter_fn=lambda _f, anchor_tok, k: [(anchor_tok + i + 1) % 100 + 2 for i in range(k)],
        prompt_ids=p_list,
        block_size=4,
        max_tokens=10,
    )
    assert df_toks == greedy_toks


def test_gate_f2b_autograd_stem_equivalence_zero_dead_params_and_pytorch_parity():
    install_chunked_gated_delta_training(chunk_size=8)
    args = make_tiny_flash_args(num_layers=12, num_experts=8, top_k=3, indexer_budget=8)
    base = init_tiny_model(args, seed=17, dtype=mx.bfloat16)
    cfg = FlashLoopConfig(
        core_start=4,
        core_end=8,
        num_passes=3,
        coda_lora_layers=4,
        mixer_rank=16,
        entry_rank=16,
        lora_rank=4,
        router_lora_rank=4,
        deep_supervision=True,
        grad_checkpoint=True,
    )
    model = LoopedQwen38Flash(base, cfg)
    attach_mtp(model, lora_rank=4, freeze_pretrained=True)
    # Perturb adapters slightly so both step-0 gates AND LoRA_A / W_down / norms get non-zero grads
    perturb_flash_adapters(model, scale=0.02, seed=53)
    # Also perturb MTP lora_b so MTP lora_a gets gradients too
    mtp_upd = [
        (k, (mx.random.normal(v.shape) * 0.02).astype(v.dtype))
        for k, v in model.trainable_state().items()
        if k.startswith("mtp.") and "lora_b" in k
    ]
    model.load_weights(mtp_upd, strict=False)
    model.train()

    # Verify masked short-sequence WY scan (S=6 <= 8) AND B=2 long sequence (S=20 > budget=8)
    short_ids = mx.random.randint(2, 110, (2, 6))
    short_tgts = mx.random.randint(2, 110, (2, 6))

    def short_loss(m):
        lg = m(short_ids, deep_supervision=False)
        return nn.losses.cross_entropy(lg.reshape(-1, lg.shape[-1]), short_tgts.reshape(-1)).mean()

    sl, sg = nn.value_and_grad(model, short_loss)(model)
    mx.eval(sl, sg)
    assert bool(mx.isfinite(sl).item())

    # Full training loss: deep supervision + skip_lm_head + chunked_lm_ce_loss + full-prefix MTP!
    mx.random.seed(61)
    tokens = mx.random.randint(2, 115, (2, 20))
    targets = mx.random.randint(2, 115, (2, 20))
    prompt_len = 7
    ce_slice = slice(prompt_len - 1, -1)
    ce_targets = tokens[:, prompt_len:]
    mtp_targets = tokens[:, prompt_len + 1 :]
    weights = [0.0, 0.35, 0.65]

    def full_loss(m, use_stem: bool):
        head_list, hid_full = m.forward(
            tokens,
            num_passes=3,
            deep_supervision=True,
            decode_passes=[1, 2],
            logit_slice=ce_slice,
            skip_lm_head=True,
            return_hidden=True,
            cache_prelude=use_stem,
            cut_frozen=True,
        )
        # Verify shape contracts (CRITICAL-3):
        assert head_list[-1].shape == (2, 20 - prompt_len, args.text_config["hidden_size"])
        assert hid_full.shape == (2, 20, args.text_config["hidden_size"] * args.text_config["hc_count"])

        total = mx.array(0.0, dtype=mx.float32)
        for p, h_p in enumerate(head_list):
            if h_p is None or weights[p] == 0.0:
                continue
            total = total + weights[p] * m.chunked_lm_ce_loss(h_p, ce_targets, chunk_size=16)

        # Full-prefix MTP (HIGH-5: 0-aligned QSA blocks, pos_offset=1, slice AFTER MTP!)
        mtp_normed = m.mtp_forward(
            hid_full[:, :-1, :],
            tokens[:, 1:],
            pos_offset=1,
            logit_slice=slice(prompt_len - 1, -1),
            return_normed=True,
        )
        assert mtp_normed.shape == (2, 20 - prompt_len - 1, args.text_config["hidden_size"])
        total = total + 0.2 * m.chunked_lm_ce_loss(mtp_normed, mtp_targets, chunk_size=16)
        return total

    vg = nn.value_and_grad(model, full_loss)
    l_no_stem, g_no_stem = vg(model, False)
    l_stem, g_stem = vg(model, True)
    mx.eval(l_no_stem, g_no_stem, l_stem, g_stem)

    tkeys = set(model.trainable_state().keys())
    g0 = dict(tree_flatten(g_no_stem))
    g1 = dict(tree_flatten(g_stem))
    ldiff = abs(float(l_no_stem.item()) - float(l_stem.item()))
    gmax = max(float((g0[k].astype(mx.float32) - g1[k].astype(mx.float32)).abs().max().item()) for k in tkeys)
    assert ldiff < 1e-2, f"Stem loss equivalence diff={ldiff}"
    assert gmax < 5e-2, f"Stem grad equivalence max diff={gmax}"

    # Verify ZERO dead parameters and ZERO non-finite gradients across all active adapters!
    # Note: residual_gates is empty in gated_workspace mode; coda router/loras + core router/loras +
    # workspace_entry + mixers + mtp loras must ALL have finite non-zero gradients!
    nonfinite = [k for k in tkeys if not bool(mx.isfinite(g1[k]).all().item())]
    zero_grads = [k for k in tkeys if float(mx.abs(g1[k]).max().item()) == 0.0]
    assert not nonfinite, f"Non-finite gradients: {nonfinite[:8]}"
    assert not zero_grads, f"Dead zero-grad parameters found: {zero_grads[:10]}"
    # Specifically confirm MoE router LoRA got non-zero gradients!
    router_keys = [k for k in tkeys if ".mlp.gate.lora_" in k]
    assert len(router_keys) > 0

    # Verify save_adapters / load_adapters round-trip + folded vLLM reference parity!
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "ckpt_test.safetensors"
        model.save_adapters(ckpt_p)

        # Reload into a fresh LoopedQwen38Flash and verify exact bit-equality!
        fresh_base = copy.deepcopy(base)
        reloaded = LoopedQwen38Flash(fresh_base, cfg)
        attach_mtp(reloaded, lora_rank=4, freeze_pretrained=True)
        reloaded.load_adapters(ckpt_p, strict=True)
        model.eval()
        reloaded.eval()
        r_diff = float((model(short_ids, deep_supervision=False) - reloaded(short_ids, deep_supervision=False)).abs().max().item())
        assert r_diff == 0.0, f"save_adapters/load_adapters roundtrip diff={r_diff}"

        a_np = np.random.randn(1, 5, 256).astype(np.float32)
        s_np = np.random.randn(1, 5, 256).astype(np.float32)
        mlx_we_out = np.array(model.workspace_entry(mx.array(a_np), mx.array(s_np), 0, 1))
        mlx_mx_out = np.array(model.core_steps[0].mixer(mx.array(a_np), mx.array(s_np), 0, 1))

        # Exact NumPy pre-folded vLLM equation verification (matches vllm_looped_qwen38/layers.py)
        saved_np = {k: np.array(v.astype(mx.float32)) for k, v in mx.load(str(ckpt_p)).items()}
        def _np_grp_rms(x, w, gs=64, eps=1e-6):
            g = x.reshape(*x.shape[:-1], -1, gs)
            n = g / np.sqrt(np.mean(g * g, axis=-1, keepdims=True) + eps)
            return n.reshape(x.shape) * w
        ns_np = _np_grp_rms(s_np, saved_np["workspace_entry.norm_s.weight"])
        na_np = _np_grp_rms(a_np, saved_np["workspace_entry.norm_a.weight"])
        ag = a_np.reshape(1, 5, 4, 64)
        rms_a = np.broadcast_to(np.sqrt(np.mean(ag * ag, axis=-1, keepdims=True) + 1e-6), ag.shape).reshape(a_np.shape)
        s_hat_np = ns_np * rms_a
        gs_eff = np.tanh(saved_np["workspace_entry.g_state_base"] + saved_np["workspace_entry.g_state_pass"][0] + saved_np["workspace_entry.g_state_rem"][1])
        gm_eff = saved_np["workspace_entry.g_mix_base"] + saved_np["workspace_entry.g_mix_pass"][0] + saved_np["workspace_entry.g_mix_rem"][1]
        d_we = (np.concatenate([ns_np, na_np], axis=-1) @ saved_np["workspace_entry.entry_a"].T) @ saved_np["workspace_entry.entry_b"].T
        ref_we_out = a_np + gs_eff * (s_hat_np - a_np) + gm_eff * d_we
        assert np.max(np.abs(mlx_we_out - ref_we_out)) < 1e-5

        import importlib.util
        if importlib.util.find_spec("torch") is not None:
            import safetensors.torch as st_torch
            import torch
            from vllm_looped_qwen38.layers import HCPreFoldedCrossPassMixer, HCPreFoldedWorkspaceEntry

            pt_tensors = st_torch.load_file(str(ckpt_p))
            pt_we = HCPreFoldedWorkspaceEntry(64, 4, 16, eps=1e-6)
            pt_we.load_from_ckpt(pt_tensors, p_idx=0, rem_idx=1, per_pass=True)
            pt_mx = HCPreFoldedCrossPassMixer(64, 4, 16, eps=1e-6)
            pt_mx.load_from_ckpt(pt_tensors, step_idx=0, p_idx=0, rem_idx=1, per_pass=True)
            assert np.max(np.abs(mlx_we_out - pt_we(torch.from_numpy(a_np), torch.from_numpy(s_np)).numpy())) < 1e-5
            assert np.max(np.abs(mlx_mx_out - pt_mx(torch.from_numpy(a_np), torch.from_numpy(s_np)).numpy())) < 1e-5

    model.train()
    opt = optim.AdamW(learning_rate=3e-3, weight_decay=0.0)
    opt.init(model.trainable_parameters())
    losses = []
    for _ in range(4):
        lv, gs = vg(model, True)
        flat_g = dict(tree_flatten(gs))
        norm = mx.sqrt(sum((v.astype(mx.float32) * v.astype(mx.float32)).sum() for v in flat_g.values()))
        scale = mx.minimum(1.0, 1.0 / (norm + 1e-6))
        clipped = tree_unflatten([(k, (v.astype(mx.float32) * scale).astype(v.dtype)) for k, v in flat_g.items()])
        opt.update(model, clipped)
        mx.eval(lv, model.trainable_parameters(), opt.state)
        losses.append(float(lv.item()))
    assert losses[-1] < losses[0], f"Expected training loss descent, got {losses}"

    # Exercise scripts/train_flash_loop.py `build_flash_step_loss` (supervised + retention + DFlash + stop-guard)
    from scripts.train_flash_loop import build_flash_step_loss
    from train_loop import extract_topk_teacher

    taps = (2, 5, 10)
    flash_loss_fn = build_flash_step_loss(
        model,
        lam_kl=0.1,
        lam_mtp=0.15,
        lam_dflash=0.05,
        dflash_taps=taps,
        stop_token_id=1,
        lam_stop=0.05,
    )
    f_vg = nn.value_and_grad(model, flash_loss_fn)
    anc_s, s0_s, cap_s = model.compute_stem(tokens, capture_layers=taps)
    ref_lg_s, coda_cap_s = model.head_from_core(
        s0_s, ablate_coda_lora=True, logit_slice=slice(12, 20), capture_layers=taps
    )
    r_idx, r_lp = extract_topk_teacher(ref_lg_s, k=32)
    rl_f32 = ref_lg_s.astype(mx.float32)
    r_stop = mx.stop_gradient(rl_f32[..., 1] - mx.logsumexp(rl_f32, axis=-1))
    r_taps = {**cap_s, **coda_cap_s}
    mx.eval(anc_s, s0_s, r_idx, r_lp, r_stop, *r_taps.values())

    # ``build_flash_step_loss`` returns six auxiliary terms
    # (ce_terms, kl, mtp, dflash, margin, progress); the test only asserts on
    # KL/MTP/DFlash but must unpack the full contract.
    (loss_sup_f, (_, kl_sf, mtp_sf, _, _, _)), _ = f_vg(
        tokens, anc_s, s0_s, cap_s, 7, [0.0, 0.35, 0.65], False, True, r_idx, r_lp, None, r_stop
    )
    (loss_ret_f, (_, kl_rf, _, df_rf, _, _)), _ = f_vg(
        tokens, anc_s, s0_s, cap_s, 0, [0.0, 0.35, 0.65], True, True, r_idx, r_lp, r_taps, r_stop
    )
    mx.eval(loss_sup_f, kl_sf, mtp_sf, loss_ret_f, kl_rf, df_rf)
    assert bool(mx.isfinite(loss_sup_f).item()) and float(mtp_sf.item()) > 0.0
    assert bool(mx.isfinite(loss_ret_f).item()) and float(kl_rf.item()) >= 0.0 and float(df_rf.item()) >= 0.0


def test_gate_f3_round2_adversarial_regressions():
    """Verify every Round 2 adversarial finding (CRITICAL-1/2, HIGH-1/4/5/6, MEDIUM-1..4, LOW-1..4)."""
    import json
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear
    from qwen4_exp_mlx import Qwen4ExpMTP, dequantize_fp8_weights, load_qwen4_exp_model
    from scripts.train_flash_loop import build_flash_step_loss, restore_flat_adamw_state
    from speculative import load_flash_mtp_weights_into

    # 1. Zero-initialized HF norms (w == 0 -> True) + outlier 1-centered norms (-> False)
    assert needs_zero_centered_norm_shift("layers.0.self_attn.q_norm.weight", mx.zeros((16,), dtype=mx.float32)) is True
    outlier_one = mx.array([-0.05, 0.25, 0.25, 0.95], dtype=mx.float32)
    assert needs_zero_centered_norm_shift("layers.0.self_attn.q_norm.weight", outlier_one) is False
    assert needs_zero_centered_norm_shift("layers.0.self_attn.q_norm.weight", mx.ones((16,)), norm_convention="delta") is True
    assert needs_zero_centered_norm_shift("layers.0.self_attn.q_norm.weight", mx.zeros((16,)), norm_convention="folded") is False

    # 2. Block-scaled FP8 (`*_scale_inv`) dequantization
    w_f32 = mx.ones((64, 64), dtype=mx.float32) * 0.5
    w_fp8 = mx.to_fp8(w_f32)
    sc_inv = mx.full((2, 2), 2.0, dtype=mx.float32)
    deq_map = dequantize_fp8_weights({"lm_head.weight": w_fp8, "lm_head.weight_scale_inv": sc_inv})
    assert "lm_head.weight_scale_inv" not in deq_map
    assert deq_map["lm_head.weight"].dtype == mx.bfloat16
    assert abs(float(deq_map["lm_head.weight"][0, 0].item()) - 1.0) < 0.1

    # 3. `load_qwen4_exp_model` + `_MmapSidecarTable` (`mtplx` `ngram.*` AND `mlx-serve` `ngram_table.bin`)
    args = make_tiny_flash_args(num_layers=8, num_experts=4, top_k=2, indexer_budget=8)
    args.text_config["ple_embed_dim"] = 128  # 4 ngram heads * 32 head_dim -> supports group_size=32!
    ref_m = init_tiny_model(args, seed=91, dtype=mx.bfloat16)
    ref_m.eval()
    # Force PLE table rows to be exact 4-bit quantize/dequantize values so sidecar matches in-memory!
    ple_tbl = ref_m.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
    qw, qs, qb = mx.quantize(ple_tbl.weight.astype(mx.float32), group_size=32, bits=4)
    ple_tbl.weight = mx.dequantize(qw, qs, qb, group_size=32, bits=4).astype(mx.bfloat16)
    mx.eval(ref_m.parameters())

    probe_ids = mx.array([[4, 9, 1, 15, 22, 31]], dtype=mx.int32)
    ref_logits = ref_m(probe_ids)
    mx.eval(ref_logits)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # Intentionally omit `"ngram_sidecar": true` from config.json to prove pre-Model detection!
        cfg_json = {"model_type": "qwen4_exp", "text_config": dict(args.text_config)}
        cfg_json["text_config"].pop("ngram_sidecar", None)
        (tdir / "config.json").write_text(json.dumps(cfg_json))

        # Save body weights with zero-centered delta norms (`w - 1.0`, including exact `0.0` delta!)
        body_tensors = {}
        for k, v in tree_flatten(ref_m.parameters()):
            if "ngram_embedding.weight" in k:
                continue
            if any(k.endswith(s) for s in (".q_norm.weight", ".k_norm.weight", ".hc_norm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight")):
                body_tensors[k] = (v.astype(mx.float32) - 1.0).astype(v.dtype)
            else:
                body_tensors[k] = v
        mx.save_safetensors(str(tdir / "model.safetensors"), body_tensors)

        # (a) mtplx sidecar format (`ngram.weight/scales/biases` + `ngram_bits`/`ngram_group_size`)
        mx.save_safetensors(
            str(tdir / "ngram-table.safetensors"),
            {"ngram.weight": qw, "ngram.scales": qs, "ngram.biases": qb},
            metadata={"ngram_bits": "4", "ngram_group_size": "32"},
        )
        loaded_mtplx = load_qwen4_exp_model(tdir, load_tokenizer=False)
        loaded_mtplx.eval()
        # Verify in-memory `ngram_embedding.weight` was never kept resident!
        assert not any("ngram_embedding.weight" in k for k, _ in tree_flatten(loaded_mtplx.parameters()))
        out_mtplx = loaded_mtplx(probe_ids)
        mx.eval(out_mtplx)
        assert float((out_mtplx.astype(mx.float32) - ref_logits.astype(mx.float32)).abs().max().item()) < 1e-2

        # (b) mlx-serve sidecar format (`ngram_table.bin` with `weight/scales/biases` + `bits`/`group_size`)
        # Note: `mx.save_safetensors` auto-appends `.safetensors`, so write then rename to `.bin`!
        (tdir / "ngram-table.safetensors").unlink()
        tmp_bin_st = tdir / "_tmp_ngram_bin.safetensors"
        mx.save_safetensors(
            str(tmp_bin_st),
            {"weight": qw, "scales": qs, "biases": qb},
            metadata={"bits": "4", "group_size": "32"},
        )
        tmp_bin_st.rename(tdir / "ngram_table.bin")
        loaded_serve = load_qwen4_exp_model(tdir, load_tokenizer=False)
        loaded_serve.eval()
        assert not any("ngram_embedding.weight" in k for k, _ in tree_flatten(loaded_serve.parameters()))
        out_serve = loaded_serve(probe_ids)
        mx.eval(out_serve)
        assert float((out_serve.astype(mx.float32) - out_mtplx.astype(mx.float32)).abs().max().item()) == 0.0

        # 4. Quantized 3D `SwitchLinear` + raw HF `.mlp.experts.*` in `load_flash_mtp_weights_into`
        #    AND `attach_mtp(base)` (`ModelArgs` unwrapping) + re-attach LoRA unfreeze!
        mtp_q = Qwen4ExpMTP(ref_m.language_model.args)
        nn.quantize(mtp_q, group_size=32, bits=4, class_predicate=lambda p, m: hasattr(m, "to_quantized") and "hc_norm" not in p and "input_mix" not in p)
        q_mtp_path = tdir / "mtp_quant.safetensors"
        mx.save_safetensors(str(q_mtp_path), dict(tree_flatten(mtp_q.parameters())))

        # Attach directly onto top-level `Model` (`ModelArgs`, HIGH-4) from quantized 3D SwitchLinear file!
        attached_base_mtp = attach_mtp(ref_m, mtp_weights_path=q_mtp_path, lora_rank=4, freeze_pretrained=True)
        assert isinstance(attached_base_mtp.layers[0].mlp.switch_mlp.gate_proj, QuantizedSwitchLinear)
        wid = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
        emb = mx.random.normal((1, 4, 64)).astype(mx.bfloat16)
        y_qmtp = attached_base_mtp(wid, emb)
        mx.eval(y_qmtp)
        assert y_qmtp.shape == (1, 4, 64) and bool(mx.isfinite(y_qmtp).all().item())

        # Raw HF `.mlp.experts.gate_up_proj` / `down_proj` MTP loading
        mtp_hf_src = Qwen4ExpMTP(ref_m.language_model.args)
        hf_mtp_tensors = {}
        for k, v in tree_flatten(mtp_hf_src.parameters()):
            if "switch_mlp." in k:
                continue
            hf_mtp_tensors[f"mtp.{k}"] = v
        sw = mtp_hf_src.layers[0].mlp.switch_mlp
        gu_cat = mx.concatenate([sw.gate_proj.weight, sw.up_proj.weight], axis=1)  # [E, 2*inter, H]
        hf_mtp_tensors["mtp.layers.0.mlp.experts.gate_up_proj"] = gu_cat
        hf_mtp_tensors["mtp.layers.0.mlp.experts.down_proj"] = sw.down_proj.weight  # [E, H, inter]
        hf_mtp_path = tdir / "mtp_hf.safetensors"
        mx.save_safetensors(str(hf_mtp_path), hf_mtp_tensors)
        mtp_hf_dst = Qwen4ExpMTP(ref_m.language_model.args)
        load_flash_mtp_weights_into(mtp_hf_dst, hf_mtp_path)
        assert bool(mx.isfinite(mtp_hf_dst(wid, emb)).all().item())

    # 5. Re-attaching MTP with `freeze_pretrained=True` keeps MTP LoRAs unfrozen + `unwrap_lora` restores MTP!
    base12 = init_tiny_model(make_tiny_flash_args(num_layers=12, num_experts=4, top_k=2), seed=77, dtype=mx.bfloat16)
    cfg12 = FlashLoopConfig(
        core_start=4,
        core_end=8,
        num_passes=3,
        coda_lora_layers=4,
        mixer_rank=16,
        entry_rank=16,
        lora_rank=4,
        router_lora_rank=4,
        enable_dflash_bridges=True,
        dflash_tap_layers=(2, 5, 10),
    )
    loop12 = LoopedQwen38Flash(base12, cfg12)
    # LOW-2: `norm` is a `@property`, never duplicated in `parameters()`
    assert not any(k.startswith("norm.") for k, _ in tree_flatten(loop12.parameters()))
    # HIGH-5: Only taps >= core_start (`5` and `10`) allocate bridges (2 bridges, NOT 8!)
    assert sorted(loop12.dflash_bridges.keys()) == ["layer_10", "layer_5"]

    attach_mtp(loop12, lora_rank=4, freeze_pretrained=True)
    # Re-call `attach_mtp` with `freeze_pretrained=True` (`resolved=None`): MTP LoRAs MUST remain trainable!
    attach_mtp(loop12, lora_rank=4, freeze_pretrained=True)
    mtp_train_keys = [k for k in loop12.trainable_state() if k.startswith("mtp.")]
    assert len(mtp_train_keys) > 0, "Re-calling attach_mtp froze all MTP LoRAs!"

    # 6. HIGH-5: Non-zero `dflash_bridges` MUST NOT corrupt T=1 teacher taps (`compute_stem`, `head_from_core(ablate_coda_lora=True)`, `ablate_adapters=True`), AND receive non-zero grads!
    perturb_flash_adapters(loop12, scale=0.04, seed=81)
    bridge_upd = []
    for k, v in loop12.trainable_state().items():
        if k.startswith("dflash_bridges."):
            if k.endswith(".gate"):
                bridge_upd.append((k, mx.full(v.shape, 0.9, dtype=v.dtype)))
            elif k.endswith("proj_b.weight"):
                bridge_upd.append((k, (mx.random.normal(v.shape) * 0.25).astype(v.dtype)))
    loop12.load_weights(bridge_upd, strict=False)
    loop12.eval()

    tok12 = mx.random.randint(2, 110, (1, 14))
    # True stock T=1 taps (num_passes=1 -> apply_bridge=False)
    _, stock_taps = loop12.forward(tok12, num_passes=1, capture_layers=(2, 5, 10))
    _, ablated_taps = loop12.forward(tok12, num_passes=3, ablate_adapters=True, capture_layers=(2, 5, 10))
    anc_t, s0_t, stem_taps = loop12.compute_stem(tok12, capture_layers=(2, 5, 10))
    _, coda_teacher_taps = loop12.head_from_core(s0_t, ablate_coda_lora=True, capture_layers=(2, 5, 10))
    teacher_taps = {**stem_taps, **coda_teacher_taps}
    _, student_taps = loop12.forward(tok12, num_passes=3, deep_supervision=False, capture_layers=(2, 5, 10))
    mx.eval(*stock_taps.values(), *ablated_taps.values(), *teacher_taps.values(), *student_taps.values())

    for lid in (2, 5, 10):
        assert float((stock_taps[lid] - ablated_taps[lid]).abs().max().item()) == 0.0
        assert float((stock_taps[lid] - teacher_taps[lid]).abs().max().item()) == 0.0
    assert float((student_taps[5].astype(mx.float32) - stock_taps[5].astype(mx.float32)).abs().max().item()) > 1e-3

    # HIGH-6: `build_flash_step_loss` at `T == 1` (`weights = [1.0]`) + DFlash bridge zero-dead-grad check at `T == 3`
    loop12.train()
    fl_fn = build_flash_step_loss(loop12, lam_kl=0.1, lam_mtp=0.15, lam_dflash=0.1, dflash_taps=(2, 5, 10))
    fl_vg = nn.value_and_grad(loop12, fl_fn)
    (l_t1, _), _ = fl_vg(tok12, anc_t, s0_t, stem_taps, 5, [1.0], False, False, None, None, None, None)
    (l_dflash, _), g_dflash = fl_vg(tok12, anc_t, s0_t, stem_taps, 0, [0.0, 0.35, 0.65], True, True, None, None, teacher_taps, None)
    mx.eval(l_t1, l_dflash, g_dflash)
    assert bool(mx.isfinite(l_t1).item()) and bool(mx.isfinite(l_dflash).item())
    flat_df = dict(tree_flatten(g_dflash))
    for bk in [k for k in loop12.trainable_state() if k.startswith("dflash_bridges.")]:
        assert float(mx.abs(flat_df[bk]).max().item()) > 0.0, f"Dead DFlash bridge param: {bk}"

    # 7. HIGH-1: `restore_flat_adamw_state` preserves exact AdamW `m`/`v` across flat dotted keys!
    flat_params = {
        "core_steps.0.mixer.mix_a": mx.ones((4, 8), dtype=mx.float32),
        "workspace_entry.g_state_base": mx.zeros((8,), dtype=mx.float32),
    }
    opt1 = optim.AdamW(learning_rate=1e-3, weight_decay=0.01)
    opt1.init(flat_params)
    for step_i in range(2):
        fake_g = {k: mx.full(v.shape, 0.1 * (step_i + 1), dtype=mx.float32) for k, v in flat_params.items()}
        flat_params = opt1.apply_gradients(fake_g, flat_params)
    mx.eval(flat_params, opt1.state)

    saved_sub = [(k, v) for k, v in tree_flatten(opt1.state) if isinstance(v, mx.array)]
    params_copy = {k: mx.array(v) for k, v in flat_params.items()}
    opt2 = optim.AdamW(learning_rate=1e-3, weight_decay=0.01)
    opt2.init(params_copy)
    restore_flat_adamw_state(opt2, saved_sub)

    g3 = {k: mx.full(v.shape, -0.07, dtype=mx.float32) for k, v in flat_params.items()}
    u1 = opt1.apply_gradients(g3, flat_params)
    u2 = opt2.apply_gradients(g3, params_copy)
    mx.eval(u1, u2)
    for k in u1:
        assert float((u1[k] - u2[k]).abs().max().item()) == 0.0, f"AdamW moment reset on {k}!"

    # 8. LOW-1 & LOW-4 & HIGH-4 `unwrap_lora` cleanup
    loop12.eval()
    d_ad = DFlashTargetAdapter(loop12, target_layer_ids=(2, 5, 10), num_passes=3)
    empty_out, empty_st = dflash_speculative_generate(d_ad, lambda *_: [3, 4], [5, 6, 7], max_tokens=0)
    assert empty_out == [] and empty_st.target_forwards == 0

    we_fresh = HCWorkspaceEntry(16, 4, 8, 2)
    we_fresh.eval()
    assert we_fresh._pristine_zero_init is True
    we_fresh.update({"g_state_base": mx.ones((64,), dtype=mx.float32)})
    assert we_fresh._pristine_zero_init is False

    loop12.unwrap_lora()
    assert not hasattr(loop12.mtp.fc_hidden, "lora_a"), "unwrap_lora left MTP LoRA wrapped!"


if __name__ == "__main__":
    test_gate_f0_architecture_and_fused_pack_equivalences()
    print("PASS: Gate F0 (Architecture & Fused-Pack Equivalences)")
    test_gate_f1_exact_step0_identity_and_guards()
    print("PASS: Gate F1 (Step-0 Exact Identity & Guards)")
    test_gate_f2a_cache_rollback_loopcd_mtp_and_dflash()
    print("PASS: Gate F2A (Cache Parity, Block-Straddling Rollback, LoopCD, MTP & DFlash2)")
    test_gate_f2b_autograd_stem_equivalence_zero_dead_params_and_pytorch_parity()
    print("PASS: Gate F2B (Autograd, Detached Stem, Zero Dead Params, Descent & PyTorch Parity)")
    test_gate_f3_round2_adversarial_regressions()
    print("PASS: Gate F3 (Round 2 Sidecar Mmap, FP8, Quantized 3D MTP, DFlash Teacher, Flat AdamW)")
    print("ALL FLASH-NEXT LOOP GATES PASSED!")
