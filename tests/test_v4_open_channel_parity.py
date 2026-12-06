"""Unit and MLX <-> PyTorch/vLLM parity tests for v4 Wide-Open-Channel & control_t1.

Supports both single-interpreter mode (when both `mlx` and `torch` are installed)
and split-venv mode on RunPod (`--dump-npz <path>` under MLX `python3` followed by
`--verify-npz <path>` under `/opt/vllm/bin/python`).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vllm_looped_qwen38"))


def run_mlx_tests(dump_npz: str = "") -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    from looped_qwen38 import (
        CrossPassMixer,
        LoopConfig,
        LoopedQwen38,
        WorkspaceEntry,
    )

    class _TinyAttention(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.k_proj = nn.Linear(hidden, hidden, bias=False)
            self.v_proj = nn.Linear(hidden, hidden, bias=False)
            self.o_proj = nn.Linear(hidden, hidden, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            scale = 1.0 / math.sqrt(x.shape[-1])
            scores = (q @ k.swapaxes(-1, -2)) * scale
            L = x.shape[1]
            causal = mx.triu(mx.full((L, L), -1e9, dtype=scores.dtype), k=1)
            probs = mx.softmax(scores + causal, axis=-1)
            return self.o_proj(probs @ v)

    class _TinyMLP(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.gate_proj = nn.Linear(hidden, hidden * 2, bias=False)
            self.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
            self.down_proj = nn.Linear(hidden * 2, hidden, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _TinyDecoderLayer(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.is_linear = False
            self.norm1 = nn.RMSNorm(hidden)
            self.self_attn = _TinyAttention(hidden)
            self.norm2 = nn.RMSNorm(hidden)
            self.mlp = _TinyMLP(hidden)

        def __call__(self, h: mx.array, mask=None, cache=None) -> mx.array:
            h = h + self.self_attn(self.norm1(h))
            return h + self.mlp(self.norm2(h))

    class _TinyBaseQwen(nn.Module):
        def __init__(self, vocab: int = 64, hidden: int = 32, n_layers: int = 12):
            super().__init__()
            self.args = SimpleNamespace(
                hidden_size=hidden,
                vocab_size=vocab,
                full_attention_interval=4,
                tie_word_embeddings=False,
            )
            self.model = SimpleNamespace(
                embed_tokens=nn.Embedding(vocab, hidden),
                layers=[_TinyDecoderLayer(hidden) for _ in range(n_layers)],
                norm=nn.RMSNorm(hidden),
            )
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

    # 1. Step-0 bit-exact identity
    mx.random.seed(7)
    base = _TinyBaseQwen(vocab=64, hidden=32, n_layers=12)
    cfg = LoopConfig(
        core_start=4,
        core_end=8,
        num_passes=3,
        mixer_rank=8,
        entry_rank=8,
        lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=2,
        delta_rms_match=True,
    )
    model = LoopedQwen38(base, cfg)
    model.eval()
    toks = mx.array([[1, 5, 9, 13, 21]], dtype=mx.int32)
    lg_t1 = model(toks, num_passes=1)
    lg_t2 = model(toks, num_passes=2)
    lg_t3 = model(toks, num_passes=3)
    lg_ctrl = model(toks, control_t1=True)
    mx.eval(lg_t1, lg_t2, lg_t3, lg_ctrl)
    assert float(mx.max(mx.abs(lg_t1 - lg_t2)).item()) == 0.0
    assert float(mx.max(mx.abs(lg_t1 - lg_t3)).item()) == 0.0
    assert float(mx.max(mx.abs(lg_t1 - lg_ctrl)).item()) == 0.0

    # 2. control_t1 == anchor_only_t2 with active LoRAs & open gates
    st = model.trainable_state()
    upd = []
    for k, v in st.items():
        if "lora_b" in k or "pass_delta" in k or "rem_delta" in k:
            upd.append((k, mx.random.normal(v.shape) * 0.25))
        elif "g_state" in k or "gamma" in k or "g_mix" in k:
            upd.append((k, mx.random.normal(v.shape) * 0.8))
    model.load_weights(upd, strict=False)
    model.eval()
    anchor, s0, _ = model.compute_stem(toks)
    lg_ao = model.forward_from_stem(anchor, s0, num_passes=2, deep_supervision=False, anchor_only=True)
    lg_ctrl_stem = model.forward_control_t1(anchor)
    lg_ctrl_full = model(toks, control_t1=True)
    lg_loop_t2 = model(toks, num_passes=2)
    mx.eval(lg_ao, lg_ctrl_stem, lg_ctrl_full, lg_loop_t2)
    assert float(mx.max(mx.abs(lg_ao - lg_ctrl_stem)).item()) < 1e-5
    assert float(mx.max(mx.abs(lg_ao - lg_ctrl_full)).item()) < 1e-5
    assert float(mx.max(mx.abs(lg_loop_t2 - lg_ctrl_full)).item()) > 1e-2

    # 3. Phase-A LoRA-frozen scaffold warmup opens gates cleanly
    mx.random.seed(99)
    base2 = _TinyBaseQwen(vocab=64, hidden=32, n_layers=12)
    model2 = LoopedQwen38(base2, cfg)
    model2.train()
    toks2 = mx.array([[3, 8, 12, 17, 25, 33, 41, 52]], dtype=mx.int32)
    anc2, s02, _ = model2.compute_stem(toks2)
    mx.eval(anc2, s02)
    params2 = model2.trainable_state()
    gate_keys = [k for k in params2 if "lora_" not in k and "pass_delta" not in k and "rem_delta" not in k]
    opt = optim.AdamW(learning_rate=8e-3, weight_decay=0.0)
    opt.init({k: params2[k] for k in gate_keys})

    def _loss(m: LoopedQwen38):
        h = m.forward_from_stem(
            anc2, s02, num_passes=2, deep_supervision=False, logit_slice=slice(0, -1), skip_lm_head=True
        )
        return m.chunked_lm_ce_loss(h, toks2[:, 1:], chunk_size=16)

    vg = nn.value_and_grad(model2, _loss)
    l0 = l_last = 0.0
    for step in range(12):
        loss, grads = vg(model2)
        flat_g = dict(tree_flatten(grads))
        cur_p = model2.trainable_state()
        upd2 = opt.apply_gradients({k: flat_g[k] for k in gate_keys}, {k: cur_p[k] for k in gate_keys})
        model2.load_weights(list(upd2.items()), strict=False)
        mx.eval(loss, model2.trainable_parameters())
        if step == 0:
            l0 = float(loss.item())
        l_last = float(loss.item())
    diag = model2.gate_diagnostics()
    assert l_last < l0
    assert diag["mean_lora_b_rms"] == 0.0
    assert diag["mean_abs_tanh_gs"] > 0.05
    assert diag["mean_abs_gamma"] > 0.03

    # 3b. v4.1 CoT-clause elision + progressive T=3 < T=2 margin gradient flow onto pass_delta[1] / g_state_pass[1]
    from train_loop import _elide_reasoning_span, build_step_loss
    import random as _rnd

    long_cot = " ".join([f"Step {i} verifies condition {i} carefully across edge cases." for i in range(1, 14)])
    elided_cot, did_elide = _elide_reasoning_span(long_cot, 0.25, _rnd.Random(42))
    assert did_elide is True and len(elided_cot) < len(long_cot)
    assert "Step 1 " in elided_cot and "Step 13 " in elided_cot

    loss_prog_fn = build_step_loss(
        model2,
        0.0,
        0.0,
        0.0,
        (),
        lam_margin=0.35,
        state_margin=0.025,
        lam_prog=0.45,
        prog_margin=0.012,
    )
    vg_prog = nn.value_and_grad(model2, loss_prog_fn)
    model2.eval()
    h_ao_p = model2.forward_control_t1(anc2, logit_slice=slice(0, -1), skip_lm_head=True)
    ce_ao_p = mx.stop_gradient(model2.chunked_lm_ce_loss(h_ao_p, toks2[:, 1:], chunk_size=16))
    h_t2_p = model2.forward_from_stem(anc2, s02, num_passes=2, deep_supervision=False, logit_slice=slice(0, -1), skip_lm_head=True)
    ce_t2_p = mx.stop_gradient(model2.chunked_lm_ce_loss(h_t2_p, toks2[:, 1:], chunk_size=16))
    mx.eval(ce_ao_p, ce_t2_p)
    model2.train()
    (lp_val, _), g_prog = vg_prog(
        anc2, s02, toks2, 1, [0.0, 0.0, 1.0], False, 16, None, None, None, None, False, ce_ao_p, ce_t2_p
    )
    fg_prog = dict(tree_flatten(g_prog))
    mx.eval(lp_val, *fg_prog.values())
    assert float(mx.max(mx.abs(fg_prog["workspace_entry.g_state_pass"][1])).item()) > 0.0

    # 4. Generate parity bundle for PyTorch/vLLM PreFolded modules
    # Run bundle generation on CPU stream so Hopper CUDA TF32 Tensor Core rounding (~8e-4 rel)
    # does not confound IEEE FP32 bit-level (<3e-5) formula verification against PyTorch CPU!
    bundle = {}
    hidden, rank, max_extra = 32, 8, 3
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        for drms in (False, True):
            pfx = "v4" if drms else "v3"
            mx.random.seed(11 + int(drms))
            we_mx = WorkspaceEntry(hidden, rank, max_extra, delta_rms_match=drms)
            we_mx.g_state_base = mx.random.normal((hidden,)) * 0.6
            we_mx.g_mix_base = mx.random.normal((hidden,)) * 0.5
            we_mx.g_state_pass = mx.random.normal((max_extra, hidden)) * 0.2
            we_mx.g_state_rem = mx.random.normal((max_extra, hidden)) * 0.2
            we_mx.g_mix_pass = mx.random.normal((max_extra, hidden)) * 0.2
            we_mx.g_mix_rem = mx.random.normal((max_extra, hidden)) * 0.2

            mix_mx = CrossPassMixer(hidden, rank, max_extra, delta_rms_match=drms)
            mix_mx.gamma = mx.random.normal((hidden,)) * 0.7
            mix_mx.delta_kappa = mx.random.normal((hidden,)) * 0.15
            mix_mx.gamma_pass = mx.random.normal((max_extra, hidden)) * 0.2
            mix_mx.gamma_rem = mx.random.normal((max_extra, hidden)) * 0.2
            mix_mx.dkappa_pass = mx.random.normal((max_extra, hidden)) * 0.05
            mix_mx.dkappa_rem = mx.random.normal((max_extra, hidden)) * 0.05

            anchor_mx = mx.random.normal((2, 6, hidden)) * 22.0
            s_prev_mx = mx.random.normal((2, 6, hidden)) * 26.0
            out_we_mx = we_mx(anchor_mx, s_prev_mx, p_idx=1, rem_idx=0)
            out_mix_mx = mix_mx(out_we_mx, s_prev_mx, p_idx=1, rem_idx=0)
            mx.eval(out_we_mx, out_mix_mx)

            bundle[f"{pfx}__anchor"] = np.array(anchor_mx.astype(mx.float32))
            bundle[f"{pfx}__s_prev"] = np.array(s_prev_mx.astype(mx.float32))
            bundle[f"{pfx}__out_we"] = np.array(out_we_mx.astype(mx.float32))
            bundle[f"{pfx}__out_mix"] = np.array(out_mix_mx.astype(mx.float32))
            for k, v in tree_flatten(we_mx.parameters()):
                mx.eval(v)
                bundle[f"{pfx}__workspace_entry.{k}"] = np.array(v.astype(mx.float32))
            for k, v in tree_flatten(mix_mx.parameters()):
                mx.eval(v)
                bundle[f"{pfx}__core_steps.0.mixer.{k}"] = np.array(v.astype(mx.float32))
    finally:
        mx.set_default_device(prev_dev)

    if dump_npz:
        np.savez(dump_npz, **bundle)
        print(f"[MLX-TESTS PASS] Saved parity bundle -> {dump_npz}", flush=True)
    else:
        verify_torch_bundle(bundle)
        print("ALL V4 MLX + PYTORCH PARITY TESTS PASSED!", flush=True)


def verify_torch_bundle(bundle: dict) -> None:
    import torch
    from vllm_looped_qwen38.layers import (
        PreFoldedCrossPassMixer,
        PreFoldedWorkspaceEntry,
    )

    hidden, rank = 32, 8
    for drms in (False, True):
        pfx = "v4" if drms else "v3"
        tensors = {
            k[len(f"{pfx}__") :]: torch.from_numpy(np.array(v))
            for k, v in bundle.items()
            if k.startswith(f"{pfx}__") and ("workspace_entry." in k or "core_steps." in k)
        }
        we_pt = PreFoldedWorkspaceEntry(hidden, rank)
        we_pt.load_from_ckpt(tensors, p_idx=1, rem_idx=0, per_pass=True, delta_rms_match=drms)
        mix_pt = PreFoldedCrossPassMixer(hidden, rank)
        mix_pt.load_from_ckpt(
            tensors, step_idx=0, p_idx=1, rem_idx=0, per_pass=True, delta_rms_match=drms
        )
        anc = torch.from_numpy(np.array(bundle[f"{pfx}__anchor"]))
        sp = torch.from_numpy(np.array(bundle[f"{pfx}__s_prev"]))
        out_we = we_pt(anc, sp)
        out_mix = mix_pt(out_we, sp)
        diff_we = float((out_we - torch.from_numpy(np.array(bundle[f"{pfx}__out_we"]))).abs().max().item())
        diff_mix = float((out_mix - torch.from_numpy(np.array(bundle[f"{pfx}__out_mix"]))).abs().max().item())
        assert diff_we < 2e-5, f"WorkspaceEntry mismatch ({pfx}): {diff_we}"
        assert diff_mix < 3e-5, f"CrossPassMixer mismatch ({pfx}): {diff_mix}"
    print("[TORCH-PARITY PASS] v3 & v4 PreFolded layers match MLX within <3e-5!", flush=True)


def run_torch_standalone_and_grader_smoke() -> None:
    import torch
    from vllm_looped_qwen38.layers import (
        PreFoldedCrossPassMixer,
        PreFoldedWorkspaceEntry,
    )
    sys.path.insert(0, str(ROOT / "scripts"))
    from vllm_eval_v4_six_arm import (
        build_stateful_agent_bench,
        grade_bfcl_item,
        grade_stateful_agent,
    )

    # Test PreFolded hot-swap between v3 (rms_flag=0) and v4 (rms_flag=1) preserving buffer data_ptr()!
    hidden, rank = 32, 8
    we = PreFoldedWorkspaceEntry(hidden, rank)
    mx_mod = PreFoldedCrossPassMixer(hidden, rank)
    ptr_gs = we.gs_eff.data_ptr()
    ptr_rms = we.rms_flag.data_ptr()
    ptr_mrms = mx_mod.rms_flag.data_ptr()
    fake = {
        "workspace_entry.norm_s.weight": torch.ones(hidden),
        "workspace_entry.norm_a.weight": torch.ones(hidden),
        "workspace_entry.entry_a": torch.randn(rank, hidden * 2) * 0.1,
        "workspace_entry.entry_b": torch.randn(hidden, rank) * 0.3,
        "workspace_entry.g_state_base": torch.full((hidden,), 0.4),
        "workspace_entry.g_mix_base": torch.full((hidden,), 0.5),
        "core_steps.0.mixer.norm.weight": torch.ones(hidden),
        "core_steps.0.mixer.mix_a": torch.randn(rank, hidden) * 0.1,
        "core_steps.0.mixer.mix_b": torch.randn(hidden, rank) * 0.3,
        "core_steps.0.mixer.gamma": torch.full((hidden,), 0.6),
        "core_steps.0.mixer.delta_kappa": torch.full((hidden,), 0.1),
    }
    we.load_from_ckpt(fake, p_idx=0, rem_idx=0, per_pass=False, delta_rms_match=False)
    mx_mod.load_from_ckpt(fake, step_idx=0, p_idx=0, rem_idx=0, per_pass=False, delta_rms_match=False)
    assert float(we.rms_flag.item()) == 0.0
    we.load_from_ckpt(fake, p_idx=0, rem_idx=0, per_pass=False, delta_rms_match=True)
    mx_mod.load_from_ckpt(fake, step_idx=0, p_idx=0, rem_idx=0, per_pass=False, delta_rms_match=True)
    assert float(we.rms_flag.item()) == 1.0
    assert we.gs_eff.data_ptr() == ptr_gs
    assert we.rms_flag.data_ptr() == ptr_rms
    assert mx_mod.rms_flag.data_ptr() == ptr_mrms

    # Test BFCL & Stateful Agentic Benchmark graders
    items = build_stateful_agent_bench(6, seed=2026)
    assert len(items) == 6
    bfcl_ok = grade_bfcl_item(
        {"ground_truth": [{"get_weather": {"city": ["Seattle", "Seattle, WA"], "unit": ["celsius", ""]}}]},
        '<think>plan</think>\n```json\n[{"name": "get_weather", "arguments": {"city": "Seattle"}}]\n```',
        True,
    )
    assert bfcl_ok is True
    print("[STANDALONE TORCH + GRADER SMOKE PASS]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-npz", default="")
    ap.add_argument("--verify-npz", default="")
    ap.add_argument("--torch-standalone", action="store_true")
    args = ap.parse_args()

    if args.torch_standalone:
        run_torch_standalone_and_grader_smoke()
    elif args.verify_npz:
        verify_torch_bundle(dict(np.load(args.verify_npz)))
        run_torch_standalone_and_grader_smoke()
    else:
        run_mlx_tests(dump_npz=args.dump_npz)


if __name__ == "__main__":
    main()
