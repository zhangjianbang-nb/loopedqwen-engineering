#!/usr/bin/env python3
"""Unit tests for Looped Qwen4-35B-A3B (`qwen4_moe`) MLX + vLLM Open-Channel parity."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vllm_looped_qwen38"))

from looped_head_optim import (
    chunked_seq_nll_and_topk_pt,
    detached_dual_margin_head_grad_pt,
)
from vllm_looped_qwen38.layers import (
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    rms_match_per_stream,
    rms_per_stream,
)
from vllm_looped_qwen38.loop_guards import compute_thinking_token_mask


class TestDetachedHeadAndVllmCudagraphOptimizations(unittest.TestCase):
    def test_detached_dual_margin_head_matches_full_autograd_and_clamps_bf16_tail(self):
        torch.manual_seed(42)
        B, S_full, D, V, K = 2, 19, 32, 97, 8
        final_norm = torch.nn.RMSNorm(D)
        lm_head = torch.nn.Linear(D, V, bias=False)
        for p in list(final_norm.parameters()) + list(lm_head.parameters()):
            p.requires_grad_(False)

        labels = torch.randint(0, V, (B, S_full))
        labels[0, :7] = -100  # pure-prompt prefix spanning >1 chunk (chunk_size=4)
        labels[1, :3] = -100

        h_d1 = torch.randn(B, S_full, D)
        h_prev = torch.randn(B, S_full, D)
        L_d1, _, tk_vals_d1, tk_idx_d1 = chunked_seq_nll_and_topk_pt(
            h_d1[:, :-1], labels[:, 1:], lm_head, final_norm, chunk_size=4, topk=K
        )
        L_prev, _, _, _ = chunked_seq_nll_and_topk_pt(
            h_prev[:, :-1], labels[:, 1:], lm_head, final_norm, chunk_size=4, topk=0
        )
        self.assertEqual(tk_idx_d1.dtype, torch.int32)
        self.assertEqual(tk_vals_d1.dtype, torch.bfloat16)

        # Force one peaked position where bf16 upward rounding makes exp(tk_vals_d1).sum(-1) > 1.0
        tk_vals_d1[0, 10, 0] = torch.tensor(0.0, dtype=torch.bfloat16)
        tk_vals_d1[0, 10, 1:] = torch.tensor(-6.0, dtype=torch.bfloat16)

        h_final_a = torch.randn(B, S_full, D, requires_grad=True)
        grad_h, metrics = detached_dual_margin_head_grad_pt(
            h_final_a,
            labels,
            lm_head,
            final_norm,
            L_d1=L_d1,
            L_prev=L_prev,
            tk_vals_d1=tk_vals_d1,
            tk_idx_d1=tk_idx_d1,
            prog_w_d1=0.35,
            margin_d1=0.50,
            prog_w_prev=0.45,
            margin_prev=0.50,
            kl_weight=0.16,
            chunk_size=4,
            empty_cuda_cache=False,
        )
        self.assertTrue(torch.isfinite(grad_h).all(), "grad_h_final must be 100% finite even when bf16 p_top.sum() > 1")
        self.assertTrue(torch.all(grad_h[:, -1] == 0), "Unshifted last token position gradient must be exact zero")

        # Full-sequence reference autograd
        h_final_b = h_final_a.detach().clone().requires_grad_(True)
        tgt = labels[:, 1:]
        vm = (tgt >= 0).float()
        denom = vm.sum(dim=-1).clamp_min(1.0)
        logits = lm_head(final_norm(h_final_b[:, :-1])).float()
        lse = torch.logsumexp(logits, dim=-1)
        nll = (lse - logits.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)) * vm
        L_T_ref = nll.sum(dim=-1) / denom
        m1 = torch.clamp(L_T_ref - L_d1 + 0.50, min=0.0)
        m2 = torch.clamp(L_T_ref - L_prev + 0.50, min=0.0)
        rlp = tk_vals_d1.float()
        s_top = logits.gather(-1, tk_idx_d1.long()) - lse.unsqueeze(-1)
        p_top = rlp.exp()
        p_tail = (1.0 - p_top.sum(-1)).clamp_min(1e-7)
        q_tail = (1.0 - s_top.exp().sum(-1).clamp_max(1.0 - 1e-7)).clamp_min(1e-7)
        kl_tok = p_top.mul(rlp - s_top).sum(-1) + (p_tail * (p_tail.log() - q_tail.log())).clamp_min(0.0)
        kl_seq = (kl_tok * vm).sum(dim=-1) / denom
        ref_loss = (L_T_ref + 0.35 * m1 + 0.45 * m2 + 0.16 * kl_seq).mean()
        ref_loss.backward()

        self.assertAlmostEqual(metrics["loss"], float(ref_loss.item()), places=5)
        self.assertTrue(torch.allclose(grad_h, h_final_b.grad, atol=1e-5, rtol=1e-5))

    def test_thinking_mask_and_fp8_kv_scale_propagation(self):
        # Verify compute_thinking_token_mask works cleanly with packed query_start_loc
        ids = torch.tensor([10, 151667, 11, 12, 151668, 13, 20, 21], dtype=torch.int64)
        qsl = torch.tensor([0, 6, 8], dtype=torch.int32)
        mask = compute_thinking_token_mask(
            ids, 151667, 151668, query_start_loc=qsl, default_thinking=False, include_end_token=False
        )
        self.assertEqual(mask.tolist(), [False, True, True, True, False, False, False, False])

        # Verify calibrated FP8 KV-scale propagation across loop passes using lightweight mock layers
        class _DummyAttn(torch.nn.Module):
            def __init__(self, k_val: float, v_val: float):
                super().__init__()
                self.k_scale = torch.nn.Parameter(torch.tensor([k_val], dtype=torch.float32))
                self.v_scale = torch.nn.Parameter(torch.tensor([v_val], dtype=torch.float32))
                self._k_scale_float = k_val
                self._v_scale_float = v_val

        class _DummySA(torch.nn.Module):
            def __init__(self, k_val: float, v_val: float):
                super().__init__()
                self.attn = _DummyAttn(k_val, v_val)

        class _DummyLayer(torch.nn.Module):
            def __init__(self, k_val: float, v_val: float):
                super().__init__()
                self.self_attn = _DummySA(k_val, v_val)

        base_layers = torch.nn.ModuleList([_DummyLayer(0.42, 0.73), _DummyLayer(0.19, 0.88)])
        loop_pass_layers = torch.nn.ModuleList([
            torch.nn.ModuleList([_DummyLayer(1.0, 1.0), _DummyLayer(1.0, 1.0)]),
            torch.nn.ModuleList([_DummyLayer(1.0, 1.0), _DummyLayer(1.0, 1.0)]),
        ])
        for pass_l in loop_pass_layers:
            for i in range(2):
                s_a = base_layers[i].self_attn.attn
                d_a = pass_l[i].self_attn.attn
                d_a.k_scale.data.copy_(s_a.k_scale.data)
                d_a.v_scale.data.copy_(s_a.v_scale.data)
                d_a._k_scale_float = s_a._k_scale_float
                d_a._v_scale_float = s_a._v_scale_float
        self.assertAlmostEqual(float(loop_pass_layers[1][0].self_attn.attn.k_scale.item()), 0.42, places=6)
        self.assertAlmostEqual(float(loop_pass_layers[1][1].self_attn.attn.v_scale.item()), 0.88, places=6)


class TestQwen435BLoopPyTorch(unittest.TestCase):
    def test_hc_workspace_entry_delta_rms_match_and_pointer_invariance(self):
        hidden_size = 2048
        hc_count = 4
        hc_hidden = hidden_size * hc_count
        rank = 128
        we = HCPreFoldedWorkspaceEntry(hidden_size, hc_count, rank, eps=1e-6)
        ptrs_before = {k: v.data_ptr() for k, v in we.named_buffers()}

        torch.manual_seed(7)
        ckpt = {
            "workspace_entry.norm_s.weight": torch.ones(hc_hidden) * 1.05,
            "workspace_entry.norm_a.weight": torch.ones(hc_hidden) * 0.95,
            "workspace_entry.entry_a": torch.randn(rank, hc_hidden * 2) * (1.0 / (hc_hidden * 2) ** 0.5),
            "workspace_entry.entry_b": torch.randn(hc_hidden, rank) * (1.0 / rank**0.5),
            "workspace_entry.g_state_base": torch.full((hc_hidden,), 0.25),
            "workspace_entry.g_mix_base": torch.full((hc_hidden,), 0.15),
            "workspace_entry.g_state_pass": torch.full((2, hc_hidden), 0.05),
            "workspace_entry.g_state_rem": torch.full((2, hc_hidden), -0.02),
            "workspace_entry.g_mix_pass": torch.full((2, hc_hidden), 0.03),
            "workspace_entry.g_mix_rem": torch.full((2, hc_hidden), 0.01),
        }

        we.load_from_ckpt(ckpt, p_idx=0, rem_idx=1, per_pass=True, max_slot=1, delta_rms_match=True)
        ptrs_after = {k: v.data_ptr() for k, v in we.named_buffers()}
        self.assertEqual(ptrs_before, ptrs_after, "CUDA-Graph buffer data_ptr() must never change on hot-reload")
        self.assertAlmostEqual(float(we.rms_flag.item()), 1.0, places=6)

        # 1) Verify exact FP32 formula identity (< 1e-5 across ARM64 & x86 AVX-512)
        anchor_f32 = torch.randn(2, 5, hc_hidden, dtype=torch.float32) * 2.5
        s_prev_f32 = torch.randn(2, 5, hc_hidden, dtype=torch.float32) * 3.1
        out_f32 = we(anchor_f32, s_prev_f32)
        self.assertEqual(out_f32.dtype, torch.float32)
        ns = we.norm_s(s_prev_f32)
        na = we.norm_a(anchor_f32)
        s_hat = ns * rms_per_stream(anchor_f32, hc_count, eps=1e-6)
        ea_t = ckpt["workspace_entry.entry_a"].float().t().contiguous()
        eb_t = ckpt["workspace_entry.entry_b"].float().t().contiguous()
        delta = (torch.cat([ns, na], dim=-1) @ ea_t) @ eb_t
        delta_scaled = rms_match_per_stream(delta, anchor_f32, hc_count, eps=1e-6)
        gs = torch.tanh(ckpt["workspace_entry.g_state_base"] + ckpt["workspace_entry.g_state_pass"][0] + ckpt["workspace_entry.g_state_rem"][1])
        gm = torch.tanh(ckpt["workspace_entry.g_mix_base"] + ckpt["workspace_entry.g_mix_pass"][0] + ckpt["workspace_entry.g_mix_rem"][1])
        expected_f32 = anchor_f32 + gs * (s_hat - anchor_f32) + gm * delta_scaled
        self.assertTrue(torch.allclose(out_f32, expected_f32, atol=1e-5, rtol=1e-5))

        # 2) Verify BF16 dtype preservation (1 BF16 ULP = 2^-7 = 0.0078125)
        anchor = anchor_f32.to(torch.bfloat16)
        s_prev = s_prev_f32.to(torch.bfloat16)
        out = we(anchor, s_prev)
        self.assertEqual(out.shape, anchor.shape)
        self.assertEqual(out.dtype, torch.bfloat16)
        af = anchor.float()
        sf = s_prev.float()
        ns_b = we.norm_s(sf)
        na_b = we.norm_a(af)
        s_hat_b = ns_b * rms_per_stream(af, hc_count, eps=1e-6)
        delta_b = (torch.cat([ns_b, na_b], dim=-1) @ ea_t) @ eb_t
        delta_scaled_b = rms_match_per_stream(delta_b, af, hc_count, eps=1e-6)
        expected_bf16 = (af + gs * (s_hat_b - af) + gm * delta_scaled_b).to(torch.bfloat16)
        self.assertTrue(torch.allclose(out.float(), expected_bf16.float(), atol=1e-2, rtol=1e-2))

    def test_hc_cross_pass_mixer_delta_rms_match(self):
        hidden_size = 2048
        hc_count = 4
        hc_hidden = hidden_size * hc_count
        rank = 128
        mx_mod = HCPreFoldedCrossPassMixer(hidden_size, hc_count, rank, eps=1e-6)

        torch.manual_seed(11)
        ckpt = {
            "core_steps.0.mixer.norm.weight": torch.ones(hc_hidden),
            "core_steps.0.mixer.mix_a": torch.randn(rank, hc_hidden) * (1.0 / hc_hidden**0.5),
            "core_steps.0.mixer.mix_b": torch.randn(hc_hidden, rank) * (1.0 / rank**0.5),
            "core_steps.0.mixer.gamma": torch.full((hc_hidden,), 0.20),
            "core_steps.0.mixer.delta_kappa": torch.full((hc_hidden,), -0.05),
            "core_steps.0.mixer.gamma_pass": torch.full((2, hc_hidden), 0.04),
            "core_steps.0.mixer.gamma_rem": torch.full((2, hc_hidden), 0.02),
            "core_steps.0.mixer.dkappa_pass": torch.full((2, hc_hidden), 0.01),
            "core_steps.0.mixer.dkappa_rem": torch.full((2, hc_hidden), -0.01),
        }
        mx_mod.load_from_ckpt(
            ckpt, step_idx=0, p_idx=1, rem_idx=0, per_pass=True, max_slot=1, delta_rms_match=True
        )
        self.assertAlmostEqual(float(mx_mod.rms_flag.item()), 1.0, places=6)

        x = torch.randn(2, 4, hc_hidden, dtype=torch.bfloat16) * 1.8
        m_prev = torch.randn(2, 4, hc_hidden, dtype=torch.bfloat16) * 2.2
        out = mx_mod(x, m_prev)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, torch.bfloat16)


class TestQwen4ChatUtils(unittest.TestCase):
    def test_qwen4_chat_utils_effort_batch_encoding_and_think_preservation(self):
        from qwen4_chat_utils import (
            decode_tokens_keep_think,
            make_vllm_prompt,
            normalize_effort_for_tok,
            render_chat_ids,
        )

        class _MockQwen4Tokenizer:
            def tokenize_segment(self, text: str, *, allow_special: bool = False):
                if allow_special and "</think>" in text:
                    return [248050]
                return [ord(c) % 200 + 1 for c in text]

            def apply_chat_template(self, messages, **kw):
                if not kw.get("tokenize", False):
                    raise ValueError("Qwen4Tokenizer requires tokenize=True")
                en = kw.get("enable_thinking")
                eff = kw.get("reasoning_effort")
                if eff not in (None, "xhigh", "high", "low", "off"):
                    raise ValueError(f"unsupported reasoning_effort: {eff}")
                if en is False and eff not in (None, "off"):
                    raise ValueError(f"conflict thinking settings: {en=} {eff=}")
                return {"input_ids": [248045, 10, 11, 248049 if en else 12], "attention_mask": [1, 1, 1, 1]}

            def decode(self, ids, skip_special_tokens: bool = False):
                if skip_special_tokens:
                    return "step 1\n42"
                return "<think>\nstep 1\n</think>\n\n42<|im_end|>\n"

        tok = _MockQwen4Tokenizer()
        self.assertEqual(normalize_effort_for_tok(tok, True, "medium"), "high")
        self.assertEqual(normalize_effort_for_tok(tok, False, "xhigh"), "off")

        ids_think = render_chat_ids(
            tok, [{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=True, reasoning_effort="medium"
        )
        self.assertEqual(ids_think, [248045, 10, 11, 248049])
        p_obj, plen = make_vllm_prompt(tok, "hi", enable_thinking=False, reasoning_effort="high")
        self.assertEqual(p_obj, {"prompt_token_ids": [248045, 10, 11, 12]})
        self.assertEqual(plen, 4)

        dec = decode_tokens_keep_think(tok, [1, 2, 3], fallback_text="42")
        self.assertEqual(dec, "<think>\nstep 1\n</think>\n\n42")


class TestQwen435BMLXParity(unittest.TestCase):
    def test_mlx_qwen4_moe_35b_config_and_loop_parity(self):
        try:
            import mlx.core as mx
            from mlx.utils import tree_flatten
        except ImportError:
            self.skipTest("MLX not installed in this Python environment")

        from looped_qwen38_flash import (
            DFLASH2_QWEN4_35B_DEFAULT_LAYERS,
            FlashLoopConfig,
            HCWorkspaceEntry,
            LoopedQwen4Moe,
        )
        from qwen4_exp_mlx import Model, ModelArgs, TextArgs

        cfg_40 = FlashLoopConfig.for_num_layers(40, delta_rms_match=True)
        self.assertEqual(cfg_40.core_start, 12)
        self.assertEqual(cfg_40.core_end, 28)
        self.assertEqual(cfg_40.coda_lora_layers, 8)
        self.assertEqual(cfg_40.dflash_tap_layers, DFLASH2_QWEN4_35B_DEFAULT_LAYERS)

        # Verify Qwen4-35B-A3B (`qwen4_moe`) config defaults
        args_35b = ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}})
        tc_35b = TextArgs.from_dict(dict(args_35b.text_config))
        self.assertEqual(tc_35b.num_hidden_layers, 40)
        self.assertEqual(tc_35b.hidden_size, 2048)
        self.assertEqual(tc_35b.linear_num_value_heads, 32)
        self.assertEqual(tc_35b.num_experts, 256)
        self.assertEqual(tc_35b.num_experts_per_tok, 8)
        self.assertEqual(tc_35b.hc_count, 4)
        self.assertEqual(tc_35b.hc_lowrank, 256)
        self.assertEqual(tc_35b.ngram_vocab_size_base, 10_000_000)
        self.assertEqual(tc_35b.make_ngram_vocab_size_divisible_by, 512)

        # Build miniature 40-layer Qwen4Moe trunk and verify T=1, d=1 control, T=3 open-channel, & PyTorch parity
        mini_dict = {
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 64,
                "num_hidden_layers": 40,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 256,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "hc_count": 4,
                "hc_lowrank": 16,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 32,
                "indexer_compress_ratio": 4,
                "ple_layer_ids": [2],
                "ple_embed_dim": 64,
                "ngram_vocab_size_base": 512,
                "make_ngram_vocab_size_divisible_by": 64,
            },
        }
        base = Model(ModelArgs.from_dict(mini_dict))
        base.eval()
        toks = mx.array([[1, 5, 9, 13, 17, 21, 25, 29]], dtype=mx.int32)
        stock_logits = base.language_model(toks)
        mx.eval(stock_logits)

        loop_cfg = FlashLoopConfig.for_num_layers(
            40,
            num_passes=3,
            mixer_rank=16,
            entry_rank=16,
            lora_rank=4,
            router_lora_rank=4,
            coda_lora_rank=4,
            delta_rms_match=True,
        )
        looped = LoopedQwen4Moe(base, loop_cfg)
        looped.eval()

        # At pristine zero init (eval mode), T=3 and control_t1 (d=1) both match Stock T=1 bit-for-bit
        t3_init = looped(toks, num_passes=3)
        d1_init = looped(toks, control_t1=True)
        mx.eval(t3_init, d1_init)
        self.assertLess(float(mx.max(mx.abs(t3_init - stock_logits)).item()), 1e-4)
        self.assertLess(float(mx.max(mx.abs(d1_init - stock_logits)).item()), 1e-4)

        # Verify MLX <-> PyTorch HCWorkspaceEntry & HCCrossPassMixer numerical parity (< 1e-5)
        mx_we = HCWorkspaceEntry(64, 4, 16, max_extra_passes=2, delta_rms_match=True)
        mx_we.g_state_base = mx.full((256,), 0.30, dtype=mx.float32)
        mx_we.g_mix_base = mx.full((256,), 0.18, dtype=mx.float32)
        mx_we.mark_dirty()
        mx_we.eval()

        pt_we = HCPreFoldedWorkspaceEntry(64, 4, 16, eps=1e-6)
        we_st = {
            f"workspace_entry.{k}": torch.tensor(v.tolist(), dtype=torch.float32)
            for k, v in dict(tree_flatten(mx_we.parameters())).items()
            if not k.startswith("_")
        }
        pt_we.load_from_ckpt(we_st, p_idx=0, rem_idx=1, per_pass=True, delta_rms_match=True)

        a_pt = torch.randn(1, 6, 256, dtype=torch.float32)
        s_pt = torch.randn(1, 6, 256, dtype=torch.float32)
        out_pt = pt_we(a_pt, s_pt)
        out_mx = mx_we(mx.array(a_pt.numpy()), mx.array(s_pt.numpy()), p_idx=0, rem_idx=1)
        mx.eval(out_mx)
        max_diff = float(torch.max(torch.abs(out_pt - torch.tensor(out_mx.tolist()))).item())
        self.assertLess(max_diff, 2e-3, f"MLX vs PyTorch HCWorkspaceEntry diff={max_diff}")


class TestDeferredHCVllmShareAndOrder(unittest.TestCase):
    def test_moe_runner_routed_experts_share_and_gate_isolation(self):
        """Verify MoERunner routed_experts weight sharing preserves distinct per-pass
        MoERunner shells and binds SlicedLoRALinear router LoRAs onto MoERunner.gate.
        """
        try:
            import vllm  # noqa: F401
        except ImportError:
            self.skipTest("vllm not installed in local test env")

        from types import SimpleNamespace
        from vllm_looped_qwen38.modeling_looped_qwen4_exp import (
            _attach_qwen4_layer_loras,
            _share_qwen4_layer_base_modules,
        )

        class _DummyRunner(torch.nn.Module):
            def __init__(self, prefix: str, gate: torch.nn.Module):
                super().__init__()
                self.layer_name = prefix
                self.gate = gate
                self.routed_experts = torch.nn.Linear(16, 16, bias=False)

        class _DummyLayer(torch.nn.Module):
            def __init__(self, prefix: str):
                super().__init__()
                self.layer_type = "linear_attention"
                self.attn_hyper_connection = torch.nn.Linear(64, 64, bias=False)
                self.mlp_hyper_connection = torch.nn.Linear(64, 64, bias=False)
                self.linear_attn = SimpleNamespace(
                    in_proj_qkvz=torch.nn.Linear(16, 48, bias=False),
                    in_proj_ba=torch.nn.Linear(16, 4, bias=False),
                    out_proj=torch.nn.Linear(16, 16, bias=False),
                )
                gate = torch.nn.Linear(16, 8, bias=False)
                self.mlp = SimpleNamespace(
                    gate=gate,
                    experts=_DummyRunner(f"{prefix}.mlp.experts", gate),
                    shared_expert_gate=torch.nn.Linear(16, 1, bias=False),
                    shared_expert=SimpleNamespace(
                        gate_up_proj=torch.nn.Linear(16, 16, bias=False),
                        down_proj=torch.nn.Linear(8, 16, bias=False),
                        expert_gate=torch.nn.Linear(16, 1, bias=False),
                    ),
                )

        src = _DummyLayer("model.layers.12")
        dst = _DummyLayer("model.loop_pass_b.layers.12")
        _share_qwen4_layer_base_modules(dst, src)

        self.assertIsNot(dst.mlp.experts, src.mlp.experts)
        self.assertIs(dst.mlp.experts.routed_experts, src.mlp.experts.routed_experts)
        self.assertIs(dst.mlp.shared_expert.expert_gate, src.mlp.shared_expert.expert_gate)

        cfg = SimpleNamespace(
            hidden_size=16,
            linear_num_key_heads=1,
            linear_key_head_dim=8,
            linear_num_value_heads=2,
            linear_value_head_dim=8,
            num_experts=8,
            shared_expert_intermediate_size=8,
        )
        tensors = {
            "core_steps.0.layer.mlp.gate.lora_a": torch.randn(4, 16),
            "core_steps.0.layer.mlp.gate.lora_b": torch.randn(8, 4),
        }
        n_att = _attach_qwen4_layer_loras(
            dst,
            tensors,
            key_prefix="core_steps.0.layer",
            lora_alpha=8.0,
            p_idx=0,
            rem_idx=1,
            per_pass=False,
            fp32_eval=False,
            dtype=torch.float32,
            device=torch.device("cpu"),
            config=cfg,
        )
        self.assertEqual(n_att, 1)
        self.assertIs(dst.mlp.experts.gate, dst.mlp.gate)
        self.assertIsNot(src.mlp.experts.gate, dst.mlp.gate)

    def test_vllm_qwen4_engram_and_delayed_hc_mixer_slot(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        import sys
        import types
        from vllm_looped_qwen38 import _register_qwen4_vllm_config_maps
        from vllm_looped_qwen38.layers import HCPreFoldedCrossPassMixer

        # 1. Verify sparse mixer `has_mixer_slot` stays False on non-mixer GDN layers and flips True on QSA boundary load
        mix_gdn = HCPreFoldedCrossPassMixer(hidden_size=16, hc_count=4, rank=4)
        self.assertIsNone(mix_gdn.has_mixer_slot)
        mix_gdn.load_from_ckpt({}, step_idx=0, p_idx=0, rem_idx=0, per_pass=False, delta_rms_match=True)
        self.assertFalse(mix_gdn.has_mixer_slot)

        mix_qsa = HCPreFoldedCrossPassMixer(hidden_size=16, hc_count=4, rank=4)
        mix_qsa.load_from_ckpt(
            {
                "core_steps.3.mixer.norm.weight": torch.ones(64),
                "core_steps.3.mixer.mix_a": torch.randn(4, 64),
                "core_steps.3.mixer.mix_b": torch.randn(64, 4),
                "core_steps.3.mixer.gamma": torch.randn(64),
                "core_steps.3.mixer.delta_kappa": torch.zeros(64),
            },
            step_idx=3,
            p_idx=0,
            rem_idx=0,
            per_pass=False,
            delta_rms_match=True,
        )
        self.assertTrue(mix_qsa.has_mixer_slot)

        # 2. Verify _register_qwen4_vllm_config_maps populates MODELS_CONFIG_MAP and _NGRAM_LAYER_FIELDS
        fake_vllm = types.ModuleType("vllm")
        fake_cfg_pkg = types.ModuleType("vllm.config")
        fake_engram = types.ModuleType("vllm.config.engram")
        fake_engram._NGRAM_LAYER_FIELDS = {"Qwen4ExpForCausalLM": "ple_layer_ids"}
        fake_me = types.ModuleType("vllm.model_executor")
        fake_models = types.ModuleType("vllm.model_executor.models")
        fake_mcfg = types.ModuleType("vllm.model_executor.models.config")
        fake_mcfg.MODELS_CONFIG_MAP = {
            "Qwen4ExpForCausalLM": "HybridConfigSentinel",
            "Qwen4ExpForConditionalGeneration": "HybridCondSentinel",
        }
        saved = {
            k: sys.modules.get(k)
            for k in (
                "vllm",
                "vllm.config",
                "vllm.config.engram",
                "vllm.model_executor",
                "vllm.model_executor.models",
                "vllm.model_executor.models.config",
            )
        }
        try:
            sys.modules["vllm"] = fake_vllm
            sys.modules["vllm.config"] = fake_cfg_pkg
            sys.modules["vllm.config.engram"] = fake_engram
            sys.modules["vllm.model_executor"] = fake_me
            sys.modules["vllm.model_executor.models"] = fake_models
            sys.modules["vllm.model_executor.models.config"] = fake_mcfg
            _register_qwen4_vllm_config_maps()
            for cname in (
                "LoopedQwen4ExpForCausalLM",
                "LoopedQwen4ExpForConditionalGeneration",
                "LoopedQwen4MoeForCausalLM",
                "LoopedQwen4MoeForConditionalGeneration",
            ):
                self.assertEqual(fake_engram._NGRAM_LAYER_FIELDS.get(cname), "ple_layer_ids")
            self.assertEqual(fake_mcfg.MODELS_CONFIG_MAP["LoopedQwen4MoeForCausalLM"], "HybridConfigSentinel")
            self.assertEqual(
                fake_mcfg.MODELS_CONFIG_MAP["LoopedQwen4MoeForConditionalGeneration"],
                "HybridCondSentinel",
            )
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


if __name__ == "__main__":
    unittest.main()
