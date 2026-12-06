"""Comprehensive pytest suite for Looped Qwen3.8 v2, MTP, DFlash2, and trainer.

Runs in seconds on CPU or Apple Silicon using a miniature 12-layer quantized
``mlx_lm.models.qwen3_5.Model`` (3 macro-blocks of 3x Gated DeltaNet + 1x Full
Attention: prelude 0..3, core 4..7, coda 8..11) without requiring the 29 GB weights.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3_5 import Model, ModelArgs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from data.coding_tasks import build_coding_split, run_code_tests
from looped_qwen38 import LoopedQwen38, LoopConfig
from speculative import (
    DFlashTargetAdapter,
    attach_mtp,
    clone_cache,
    dflash_speculative_generate,
    extract_mtp_weights,
    mtp_speculative_generate,
    restore_cache,
    snapshot_cache,
)
from test_loop_invariants import perturb
from train_drafter import _warmstart_mtp_from_last_fa_layer, export_merged_mtp_safetensors
from train_loop import (
    build_step_loss,
    extract_topk_teacher,
    pass_weights,
    sparse_kl_div,
)


def make_mini_qwen38(quantize_8bit: bool = True, seed: int = 42) -> Model:
    mx.random.seed(seed)
    args = ModelArgs(
        model_type="qwen3_5",
        text_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 12,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 512,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "tie_word_embeddings": False,
        },
    )
    m = Model(args)
    if quantize_8bit:
        nn.quantize(m, group_size=64, bits=8)
    m.eval()
    mx.eval(m.parameters())
    return m


def make_loop_cfg(mode: str = "gated_workspace", num_passes: int = 3, **kw) -> LoopConfig:
    return LoopConfig(
        core_start=4,
        core_end=8,
        num_passes=num_passes,
        mode=mode,
        mixer_rank=32,
        entry_rank=32,
        lora_rank=8,
        coda_lora_rank=8,
        coda_lora_layers=4,
        max_passes=6,
        **kw,
    )


def greedy_reference(model: LoopedQwen38, prompt: list[int], T: int, max_tokens: int) -> list[int]:
    cache = model.make_loop_cache(T)
    logits = model.forward(mx.array([prompt], dtype=mx.int32), cache=cache, num_passes=T, deep_supervision=False)
    cur = logits[:, -1:]
    out = []
    for step in range(max_tokens):
        nxt = mx.argmax(cur, axis=-1)
        mx.eval(nxt)
        out.append(int(nxt.item()))
        if step + 1 < max_tokens:
            logits = model.forward(nxt, cache=cache, num_passes=T, deep_supervision=False)
            cur = logits[:, -1:]
    return out


# ---------------------------------------------------------------------------
# 1. Gate 1 & Mode Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["gated_workspace", "anchor_reset", "residual_refine"])
def test_zero_init_identity_across_modes_and_depths(mode: str):
    base = make_mini_qwen38(quantize_8bit=True)
    ids = mx.random.randint(10, 400, (1, 20))
    ref = base(ids)
    mx.eval(ref)

    for T in (1, 2, 3, 4):
        looped = LoopedQwen38(base, make_loop_cfg(mode=mode, num_passes=T))
        looped.eval()
        out = looped(ids, deep_supervision=False)
        mx.eval(out)
        diff = float((out - ref).abs().max().item())
        assert diff == 0.0, f"mode={mode} T={T} broke zero-init bit-identity: {diff}"
        looped.unwrap_lora()

    # T=1 must STILL equal stock even after adapters are perturbed!
    looped = LoopedQwen38(base, make_loop_cfg(mode=mode, num_passes=4))
    perturb(looped, scale=5e-2, seed=9)
    looped.eval()
    out_t1 = looped(ids, num_passes=1, deep_supervision=False)
    out_t3 = looped(ids, num_passes=3, deep_supervision=False)
    mx.eval(out_t1, out_t3)
    assert float((out_t1 - ref).abs().max().item()) == 0.0
    assert float((out_t3 - ref).abs().max().item()) > 1e-3
    # Distinct pass conditioning makes T=3 differ meaningfully from T=2
    out_t2 = looped(ids, num_passes=2, deep_supervision=False)
    mx.eval(out_t2)
    assert float((out_t3 - out_t2).abs().max().item()) > 1e-4
    looped.unwrap_lora()


# ---------------------------------------------------------------------------
# 2. Gate 2B: Checkpointing, Detached Stem, and Pre-lm_head Slicing Parity
# ---------------------------------------------------------------------------
def test_checkpoint_and_detached_stem_exact_gradients():
    base = make_mini_qwen38(quantize_8bit=False, seed=7)
    cfg_ckpt = make_loop_cfg(mode="gated_workspace", num_passes=4, grad_checkpoint=True)
    model = LoopedQwen38(base, cfg_ckpt)
    perturb(model, scale=1e-2, seed=3)
    model.train()

    ids = mx.random.randint(5, 300, (1, 18))
    prompt_len = 10
    tgt = ids[:, prompt_len:]
    weights = pass_weights(4)

    def loss_uncached(m, use_stem: bool, use_ckpt: bool):
        m.cfg.grad_checkpoint = use_ckpt
        logits = m.forward(
            ids,
            num_passes=4,
            deep_supervision=True,
            decode_passes=[1, 2, 3],
            logit_slice=slice(prompt_len - 1, -1),
            cache_prelude=use_stem,
            cut_frozen=True,
        )
        total = mx.array(0.0)
        for p, lg in enumerate(logits):
            if lg is None or weights[p] == 0:
                continue
            ce = nn.losses.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1)).mean()
            total = total + weights[p] * ce
        return total

    vg = nn.value_and_grad(model, loss_uncached)
    l_ref, g_ref = vg(model, False, False)
    l_ckpt, g_ckpt = vg(model, False, True)
    l_stem, g_stem = vg(model, True, True)
    mx.eval(l_ref, l_ckpt, l_stem, g_ref, g_ckpt, g_stem)

    assert abs(float(l_ref.item()) - float(l_ckpt.item())) < 1e-5
    assert abs(float(l_ref.item()) - float(l_stem.item())) < 1e-5

    flat_ref = dict(tree_flatten(g_ref))
    flat_ckpt = dict(tree_flatten(g_ckpt))
    flat_stem = dict(tree_flatten(g_stem))
    train_keys = set(model.trainable_state())

    max_diff_ckpt = max(float((flat_ref[k] - flat_ckpt[k]).abs().max().item()) for k in train_keys)
    max_diff_stem = max(float((flat_ref[k] - flat_stem[k]).abs().max().item()) for k in train_keys)
    assert max_diff_ckpt < 1e-4, f"checkpoint recompute gradient mismatch across passes: {max_diff_ckpt}"
    assert max_diff_stem < 1e-4, f"detached stem gradient mismatch: {max_diff_stem}"

    # Verify non-finite = 0 and core base parameters all receive non-zero gradients
    for k in train_keys:
        assert bool(mx.isfinite(flat_stem[k]).all()), f"non-finite grad in {k}"
        if any(s in k for s in ("g_state_base", "g_mix_base", "lora_b", "mix_b")):
            assert float(mx.abs(flat_stem[k]).max().item()) > 0.0, f"unexpected zero grad in {k}"

    model.unwrap_lora()


# ---------------------------------------------------------------------------
# 3. Hybrid Cache Snapshot / Restore & Prefix Clone
# ---------------------------------------------------------------------------
def test_hybrid_cache_snapshot_restore_and_clone():
    base = make_mini_qwen38(quantize_8bit=False, seed=12)
    model = LoopedQwen38(base, make_loop_cfg(num_passes=3))
    perturb(model, scale=2e-2, seed=5)
    model.eval()

    prefix = mx.array([[11, 22, 33, 44, 55, 66]], dtype=mx.int32)
    cache = model.make_loop_cache(3)
    _ = model.forward(prefix, cache=cache, num_passes=3, deep_supervision=False)
    snap = snapshot_cache(cache)
    cloned = clone_cache(cache)

    # Corrupt cache with rejected draft tokens, then restore in O(1)
    junk = mx.array([[99, 100, 101, 102]], dtype=mx.int32)
    _ = model.forward(junk, cache=cache, num_passes=3, deep_supervision=False)
    restore_cache(cache, snap)

    real_next = mx.array([[77, 88]], dtype=mx.int32)
    out_restored = model.forward(real_next, cache=cache, num_passes=3, deep_supervision=False)
    out_cloned = model.forward(real_next, cache=cloned, num_passes=3, deep_supervision=False)
    out_full = model.forward(mx.concatenate([prefix, real_next], axis=1), num_passes=3, deep_supervision=False)
    mx.eval(out_restored, out_cloned, out_full)

    assert float((out_restored - out_full[:, -2:, :]).abs().max().item()) < 1e-4
    assert float((out_cloned - out_full[:, -2:, :]).abs().max().item()) < 1e-4
    model.unwrap_lora()


# ---------------------------------------------------------------------------
# 4. Native MTP Weight Extraction, Merge, Think-Cap, and Lossless Speculation
# ---------------------------------------------------------------------------
def test_mtp_extraction_lora_merge_and_lossless_speculative_decoding(tmp_path: Path):
    base = make_mini_qwen38(quantize_8bit=False, seed=21)
    model = LoopedQwen38(base, make_loop_cfg(num_passes=2))
    perturb(model, scale=1e-2, seed=8)
    model.eval()

    # Attach warm-started MTP head, add LoRA, perturb LoRA, export merged BF16 MTP, and reload!
    mtp = attach_mtp(model, lora_rank=8, freeze_pretrained=False)
    _warmstart_mtp_from_last_fa_layer(mtp, model)
    mtp.fc.lora_b = mx.random.normal(mtp.fc.lora_b.shape).astype(mx.float32) * 0.02
    mx.eval(mtp.parameters())

    prompt = [12, 24, 36, 48, 60, 72]
    _, hid = model.forward(mx.array([prompt], dtype=mx.int32), num_passes=2, return_hidden=True)
    logits_before = model.mtp_forward(hid[:, :-1, :], mx.array([prompt[1:]], dtype=mx.int32))
    mx.eval(logits_before)

    merged_path = tmp_path / "raw_hf" / "model.safetensors"
    n_tensors = export_merged_mtp_safetensors(mtp, merged_path)
    assert n_tensors >= 15

    # Test extract_mtp_weights on HF-prefixed safetensors
    extracted_path = tmp_path / "out_model" / "model-mtp.safetensors"
    n_ext = extract_mtp_weights(merged_path.parent, extracted_path)
    assert n_ext == n_tensors

    attach_mtp(model, mtp_weights_path=extracted_path, lora_rank=0)
    model.eval()
    logits_after = model.mtp_forward(hid[:, :-1, :], mx.array([prompt[1:]], dtype=mx.int32))
    mx.eval(logits_after)
    assert float((logits_before - logits_after).abs().max().item()) < 5e-2

    # Verify lossless greedy equivalence between standard AR and MTP speculative decoding!
    ref_tokens = greedy_reference(model, prompt, T=2, max_tokens=18)
    for n_draft in (1, 2):
        spec_tokens, stats = mtp_speculative_generate(
            model,
            prompt,
            num_passes=2,
            max_tokens=18,
            num_draft=n_draft,
            max_deferred=3,
        )
        assert spec_tokens == ref_tokens, f"MTP num_draft={n_draft} diverged from greedy AR!"
        assert stats.emitted_tokens == 18

    # Verify think_cap graceful </think> closure
    end_seq = [499, 500]
    capped_tokens, cap_stats = mtp_speculative_generate(
        model,
        prompt,
        num_passes=2,
        max_tokens=14,
        num_draft=1,
        think_end_tokens=end_seq,
        think_cap=5,
    )
    assert cap_stats.think_capped is True
    assert capped_tokens[5:7] == end_seq
    assert len(capped_tokens) == 14
    model.unwrap_lora()


# ---------------------------------------------------------------------------
# 5. DFlash2 Hidden-State Taps & Lossless Block Speculative Decoding
# ---------------------------------------------------------------------------
def test_dflash2_taps_and_lossless_block_verification():
    base = make_mini_qwen38(quantize_8bit=False, seed=33)
    cfg = make_loop_cfg(num_passes=3, enable_dflash_bridges=True)
    model = LoopedQwen38(base, cfg)
    perturb(model, scale=1e-2, seed=4)
    model.eval()

    # For 12-layer mini model (prelude 0..3, core 4..7, coda 8..11), tap 1 layer in each zone
    taps = (1, 2, 5, 9, 11)
    adapter = DFlashTargetAdapter(model, target_layer_ids=taps, num_passes=3)
    prompt = [7, 14, 21, 28, 35]
    ref_tokens = greedy_reference(model, prompt, T=3, max_tokens=20)

    # Simulate an oracle-mixed DFlash2 block drafter (~65% exact match + ~35% wrong tokens)
    cursor = {"pos": 1}  # first token is emitted by prefill

    def mixed_drafter(feats: mx.array, anchor_tok: int, num_draft: int) -> list[int]:
        assert feats.shape[-1] == len(taps) * model.args.hidden_size
        # Locate current position from anchor_tok alignment
        out = []
        idx = cursor["pos"]
        for k in range(num_draft):
            if idx + k < len(ref_tokens) and (idx + k) % 3 != 2:
                out.append(ref_tokens[idx + k])
            else:
                out.append((anchor_tok + 17 * (k + 1)) % 400)
        return out

    # Track true position via wrapper that counts emitted tokens
    emitted_tracker = [ref_tokens[0]]

    def stateful_drafter(feats: mx.array, anchor_tok: int, num_draft: int) -> list[int]:
        assert feats.shape[-1] == len(taps) * model.args.hidden_size
        # Find where we are in ref_tokens by matching prefix
        cur_idx = next(
            (i for i in range(len(ref_tokens), 0, -1) if ref_tokens[i - 1] == anchor_tok),
            1,
        )
        cursor["pos"] = cur_idx
        return mixed_drafter(feats, anchor_tok, num_draft)

    dflash_tokens, stats = dflash_speculative_generate(
        adapter,
        stateful_drafter,
        prompt,
        block_size=5,
        max_tokens=20,
        max_deferred=4,
    )
    assert dflash_tokens == ref_tokens, "DFlash2 block verification diverged from greedy AR!"
    assert stats.accepted_tokens > 0
    assert stats.target_forwards < 20  # Must genuinely save target forward passes!
    model.unwrap_lora()


# ---------------------------------------------------------------------------
# 6. End-to-End v2 Coding Trainer Step (Stem + Sparse KL + LoopMTP + DFlash + Zero-WD)
# ---------------------------------------------------------------------------
def test_v2_trainer_step_and_zero_weight_decay_on_gates():
    base = make_mini_qwen38(quantize_8bit=True, seed=99)
    model = LoopedQwen38(base, make_loop_cfg(num_passes=3))
    attach_mtp(model, lora_rank=0, freeze_pretrained=True)
    model.train()

    taps = (5, 9, 11)
    loss_fn = build_step_loss(model, lam_kl=0.1, lam_mtp=0.15, lam_dflash=0.05, dflash_taps=taps)
    vg = nn.value_and_grad(model, loss_fn)

    ids = mx.random.randint(10, 300, (1, 24))
    prompt_len = 12
    weights = pass_weights(3)

    # 1. Supervised step with LoopMTP active
    anchor, s0, _ = model.compute_stem(ids)
    mx.eval(anchor, s0)
    (loss_sup, (ce_terms, kl_v, mtp_v, _)), grads_sup = vg(
        anchor, s0, ids, prompt_len, weights, False, 16, None, None, None
    )
    mx.eval(loss_sup, mtp_v, grads_sup)
    assert float(loss_sup.item()) > 0.0
    assert float(mtp_v.item()) > 0.0
    assert len(ce_terms) == 2

    # 2. Retention step at T=3 (proving T=3 retention works!) with DFlash tap alignment
    anchor_r, s0_r, stem_cap = model.compute_stem(ids, capture_layers=taps)
    ref_logits, coda_cap = model.head_from_core(
        s0_r, ablate_coda_lora=True, logit_slice=slice(8, 24), capture_layers=taps
    )
    ref_idx, ref_lp = extract_topk_teacher(ref_logits, k=64)
    ref_taps = {**stem_cap, **coda_cap}
    mx.eval(anchor_r, s0_r, ref_idx, ref_lp, *ref_taps.values())

    (loss_ret, (_, kl_r, _, tap_r)), grads_ret = vg(
        anchor_r, s0_r, ids, 0, weights, True, 16, ref_idx, ref_lp, ref_taps
    )
    mx.eval(loss_ret, kl_r, tap_r, grads_ret)
    # At zero-init adapters, T=3 equals T=1 so KL and tap distance should be ~0!
    assert float(kl_r.item()) < 1e-4
    assert float(tap_r.item()) < 1e-4

    # 3. Verify 1D norms & delta_kappa are flagged as no-weight-decay
    assert LoopedQwen38.is_no_weight_decay_key("core_steps.0.mixer.delta_kappa")
    assert LoopedQwen38.is_no_weight_decay_key("core_steps.0.mixer.norm.weight")
    assert LoopedQwen38.is_no_weight_decay_key("workspace_entry.g_state_base")
    assert not LoopedQwen38.is_no_weight_decay_key("core_steps.0.mixer.mix_a")
    assert not LoopedQwen38.is_no_weight_decay_key("core_steps.0.layer.self_attn.q_proj.lora_a")
    model.unwrap_lora()


def test_coding_tasks_runtime_verification():
    items = build_coding_split("test", 25, seed=7)
    assert len(items) == 25
    for it in items:
        assert not run_code_tests(it["buggy_code"], it["tests"])
        assert run_code_tests(it["gold_code"], it["tests"])
        assert it["reasoning"]


def test_v1_checkpoint_metadata_and_warmstart_migration(tmp_path: Path):
    import json

    gate4_meta = json.loads((ROOT / "runs/gate4_cotret/ckpt_300.json").read_text())
    parsed_v1 = LoopConfig.from_metadata(gate4_meta)
    assert parsed_v1.mode == "anchor_reset"
    assert parsed_v1.lora_targets == "out_only"
    assert parsed_v1.per_pass_conditioning is False
    assert parsed_v1.lora_alpha == 0.0
    assert parsed_v1.fp32_lora_eval is True

    # Simulate a v1 checkpoint with legacy `mixer.kappa` keys and mixer_rank=16 -> warmstart into v2 mixer_rank=32
    base = make_mini_qwen38(quantize_8bit=True, seed=77)
    v1_cfg = LoopConfig(
        core_start=4,
        core_end=8,
        num_passes=2,
        mode="anchor_reset",
        mixer_rank=16,
        lora_rank=8,
        lora_alpha=0.0,
        lora_targets="out_only",
        coda_lora_rank=4,
        coda_lora_layers=2,
        per_pass_conditioning=False,
        fp32_lora_eval=True,
    )
    m_v1 = LoopedQwen38(base, v1_cfg)
    perturb(m_v1, scale=2e-2, seed=11)
    v1_state = {}
    snapped_dk = []
    for k, v in m_v1.trainable_state().items():
        if k.endswith(".mixer.delta_kappa"):
            kappa = (v + 1.0).astype(mx.float32)
            v1_state[k[:-11] + "kappa"] = kappa
            snapped_dk.append((k, kappa - 1.0))
        else:
            v1_state[k] = v
    m_v1.load_weights(snapped_dk, strict=False)
    ckpt_file = tmp_path / "v1_ckpt.safetensors"
    mx.save_safetensors(str(ckpt_file), v1_state)

    ids = mx.array([[10, 20, 30, 40]], dtype=mx.int32)
    m_v1.eval()
    ref_out = m_v1(ids, num_passes=2)
    mx.eval(ref_out)
    m_v1.unwrap_lora()

    # 1. Exact v1 reload with strict=True via automatic kappa -> delta_kappa translation
    m_reload = LoopedQwen38(base, v1_cfg)
    m_reload.load_adapters(str(ckpt_file), strict=True)
    m_reload.eval()
    got_out = m_reload(ids, num_passes=2)
    mx.eval(got_out)
    assert bool(mx.array_equal(ref_out, got_out).item())
    m_reload.unwrap_lora()

    # 2. Warm-start into full v2 gated_workspace (mixer_rank=32, routing_and_out, per_pass_conditioning=True)
    m_v2 = LoopedQwen38(base, make_loop_cfg(mode="gated_workspace", num_passes=2))
    m_v2.load_adapters(str(ckpt_file), strict=False)
    m_v2.eval()
    v2_out = m_v2(ids, num_passes=2)
    mx.eval(v2_out)
    assert bool(mx.isfinite(v2_out).all())
    m_v2.unwrap_lora()


def test_archive_bundle_and_archive_adapter_cli(tmp_path: Path):
    import hashlib
    import json
    import subprocess

    # 1. Verify checked-in Gate 4 archive metadata matches runs/gate4_cotret/ckpt_300.json
    archived_json = ROOT / "archive/gate4_cotret_300/ckpt_300.json"
    active_json = ROOT / "runs/gate4_cotret/ckpt_300.json"
    sums_file = ROOT / "archive/gate4_cotret_300/SHA256SUMS"
    assert archived_json.read_bytes() == active_json.read_bytes()
    json_sha = hashlib.sha256(archived_json.read_bytes()).hexdigest()
    assert f"{json_sha}  runs/gate4_cotret/ckpt_300.json" in sums_file.read_text()

    # 2. Exercise scripts/archive_adapter.py end-to-end on a saved checkpoint
    base = make_mini_qwen38(quantize_8bit=True, seed=91)
    model = LoopedQwen38(base, make_loop_cfg(mode="gated_workspace", num_passes=2))
    ckpt = tmp_path / "ckpt_50.safetensors"
    model.save_adapters(str(ckpt), extra={"step": 50, "T_max": 4})
    model.unwrap_lora()

    dest = tmp_path / "archived_bundle"
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "scripts/archive_adapter.py"),
            "--checkpoint",
            str(ckpt),
            "--name",
            "unit_test_bundle",
            "--dest-dir",
            str(dest),
            "--notes",
            "smoke test archive",
        ]
    )
    manifest = json.loads((dest / "MANIFEST.json").read_text())
    assert manifest["schema_version"] == 2
    assert manifest["step"] == 50
    assert (dest / "ckpt_50.safetensors").exists()
    assert (dest / "ckpt_50.json").exists()
    assert (dest / "SHA256SUMS").exists()
    assert (dest / "RUNBOOK.md").exists()


def test_wy_chunked_gated_delta_exact_forward_and_backward():
    import mlx_lm.models.gated_delta as gd
    import mlx_lm.models.qwen3_5 as q35
    from looped_qwen38 import (
        _ORIG_GATED_DELTA_OPS,
        _ORIG_GATED_DELTA_UPDATE,
        install_chunked_gated_delta_training,
    )

    orig_ops = _ORIG_GATED_DELTA_OPS or gd.gated_delta_ops
    orig_upd = _ORIG_GATED_DELTA_UPDATE or gd.gated_delta_update
    install_chunked_gated_delta_training(chunk_size=16)
    patched_upd = q35.gated_delta_update
    try:
        mx.random.seed(123)
        # Include extreme decays (a up to +25, A up to 16 -> exp(-400) == 0.0 in FP32!)
        A_log = mx.log(mx.array([0.5, 4.0, 10.0, 15.5], dtype=mx.float32))
        dt_bias = mx.ones((4,), dtype=mx.float32)
        for seq_len in (32, 45):
            q = mx.random.normal((1, seq_len, 2, 32)).astype(mx.float32) * 0.15
            k = mx.random.normal((1, seq_len, 2, 32)).astype(mx.float32) * 0.15
            v = mx.random.normal((1, seq_len, 4, 32)).astype(mx.float32) * 0.25
            a = mx.random.uniform(-4.0, 25.0, (1, seq_len, 4)).astype(mx.float32)
            b = mx.random.normal((1, seq_len, 4)).astype(mx.float32)
            dy = mx.random.normal((1, seq_len, 4, 32)).astype(mx.float32)

            def f_ref(q, k, v, a, b):
                y, st = orig_upd(q, k, v, a, b, A_log, dt_bias, use_kernel=False)
                return mx.sum(y * dy) + 0.1 * mx.sum(st)

            def f_wy(q, k, v, a, b):
                y, st = patched_upd(q, k, v, a, b, A_log, dt_bias, use_kernel=False)
                return mx.sum(y * dy) + 0.1 * mx.sum(st)

            l_r, g_r = mx.value_and_grad(f_ref, argnums=(0, 1, 2, 3, 4))(q, k, v, a, b)
            l_w, g_w = mx.value_and_grad(f_wy, argnums=(0, 1, 2, 3, 4))(q, k, v, a, b)
            mx.eval(l_r, l_w, *g_r, *g_w)
            assert bool(mx.isfinite(l_w).item())
            assert abs(float(l_r.item()) - float(l_w.item())) < 1e-4
            for gr, gw in zip(g_r, g_w):
                assert bool(mx.isfinite(gw).all().item())
                assert float(mx.max(mx.abs(gr - gw)).item()) < 1e-4
    finally:
        gd.gated_delta_ops = orig_ops
        gd.gated_delta_update = orig_upd
        q35.gated_delta_update = orig_upd


def test_batch_generator_exact_greedy_parity_across_depths():
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler

    base = make_mini_qwen38(quantize_8bit=True, seed=42)
    model = LoopedQwen38(base, make_loop_cfg(num_passes=3))
    perturb(model, scale=3e-2, seed=7)
    model.eval()

    prompts = [[11, 22, 33, 44], [55, 66, 77, 88, 99, 101, 102], [12, 13, 14, 15, 16], [201, 202, 203]]
    for T in (1, 2, 3):
        model.cfg.num_passes = T
        refs = [greedy_reference(model, p, T=T, max_tokens=15) for p in prompts]
        bg = BatchGenerator(
            model,
            max_tokens=15,
            stop_tokens=[],
            sampler=make_sampler(temp=0.0),
            completion_batch_size=4,
            prefill_batch_size=1,
        )
        uids = bg.insert(prompts, [15] * len(prompts))
        got = {u: [] for u in uids}
        while True:
            resps = bg.next_generated()
            if not resps:
                break
            for r in resps:
                if r.finish_reason != "stop":
                    got[r.uid].append(r.token)
        bg.close()
        assert [got[u] for u in uids] == refs, f"BatchGenerator diverged at T={T}"
    model.unwrap_lora()




