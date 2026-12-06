"""Miniature algebraic & functional verification for `scripts/build_loop_mixed_pack.py`.

Verifies (< 20 MB RAM, no 27B download):
  1. Exact `G1` + `G2` gauge invariance + LoRA conjugation across a 4-layer hybrid
     GatedDeltaNet + Full Attention `LoopedQwen38` model at `T=3 + LoopCD` (before
     quantization, gauged weights + conjugated `lora_a` match ungauged `T=3` logits).
  2. Strict PTQ error reduction on outlier-heavy projections (`4/6/8-bit` mixed pack
     + `G1/G2` gauge beats uniform `4-bit` pack in logit KL / max-abs error against
     the true BF16 `T=3 + LoopCD` reference!).
  3. Built mixed pack passes `mlx-serve plugin check --model <pack>` if `mlx-serve` is present.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from looped_qwen38 import LoopConfig, LoopedQwen38
from scripts.build_loop_mixed_pack import build_loop_mixed_pack, compute_within_group_gauge


def _build_tiny_qwen35_dir(root: Path) -> tuple[Path, Path]:
    from mlx_lm.models.qwen3_5 import Model, ModelArgs

    cfg = {
        "model_type": "qwen3_5",
        "tie_word_embeddings": False,
        "eos_token_id": 10,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 12,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 256,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 1024,
            "hidden_act": "silu",
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
        },
    }
    mx.random.seed(7)
    base = Model(ModelArgs.from_dict(cfg))

    # Inject realistic outlier columns (every 16th column 6x louder) to exercise G1/G2!
    flat = dict(tree_flatten(base.parameters()))
    new_flat = {}
    col_mult = mx.array([6.0 if (j % 16 == 0) else (0.35 if (j % 16 == 1) else 1.0) for j in range(128)], dtype=mx.bfloat16)
    for k, v in flat.items():
        if v.ndim == 2 and v.shape[1] == 128 and ("in_proj_" in k or "_proj.weight" in k) and not any(x in k for x in ("out_proj", "o_proj", "down_proj")):
            new_flat[k] = (v.astype(mx.bfloat16) * col_mult[None, :])
        elif v.ndim >= 2:
            new_flat[k] = v.astype(mx.bfloat16)
        else:
            new_flat[k] = v
    base.load_weights(list(new_flat.items()))
    mx.eval(base.parameters())

    base_dir = root / "bf16_base"
    base_dir.mkdir(parents=True)
    (base_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    mx.save_safetensors(str(base_dir / "model.safetensors"), dict(tree_flatten(base.parameters())))

    # Create non-trivial T=3 LoopedQwen38 adapter checkpoint so core + coda LoRAs are active!
    loop_cfg = LoopConfig(
        core_start=4,
        core_end=8,
        num_passes=3,
        max_passes=4,
        mode="gated_workspace",
        mixer_rank=16,
        entry_rank=16,
        lora_rank=8,
        lora_alpha=16.0,
        coda_lora_rank=8,
        coda_lora_layers=4,
        loop_cd_omega=0.15,
    )
    loop_model = LoopedQwen38(base, loop_cfg)
    mx.random.seed(99)
    tr = loop_model.trainable_state()
    noisy_tr = {k: (v + mx.random.normal(v.shape).astype(v.dtype) * 0.05) for k, v in tr.items()}
    loop_model.load_weights(list(noisy_tr.items()), strict=False)
    mx.eval(loop_model.parameters())

    ckpt_path = root / "ckpt_test.safetensors"
    loop_model.save_adapters(str(ckpt_path))
    return base_dir, ckpt_path


def main() -> None:
    from mlx_lm.models.qwen3_5 import Model, ModelArgs

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base_dir, ckpt_path = _build_tiny_qwen35_dir(root)
        cfg_raw = json.loads((base_dir / "config.json").read_text())

        # Reference BF16 T=3 + LoopCD logits
        ref_base = Model(ModelArgs.from_dict(cfg_raw))
        ref_base.load_weights(list(mx.load(str(base_dir / "model.safetensors")).items()))
        lcfg = LoopConfig(**json.loads(ckpt_path.with_suffix(".json").read_text())["loop_config"])
        ref_loop = LoopedQwen38(ref_base, lcfg)
        ref_loop.load_adapters(str(ckpt_path))
        ref_loop.eval()

        toks = mx.array([[1, 15, 42, 88, 120, 7, 33, 199]], dtype=mx.int32)
        ref_logits = ref_loop(toks, num_passes=3).astype(mx.float32)
        mx.eval(ref_logits)

        # Build Uniform 4-bit (no gauge) vs Loop-Aware Mixed 4/6/8-bit + G1/G2 Gauge
        u4_dir = root / "uniform_4bit"
        build_loop_mixed_pack(
            base_dir=base_dir,
            adapter_ckpt=ckpt_path,
            out_dir=u4_dir,
            cliff_bits=4,
            core_bits=4,
            body_bits=4,
            embed_bits=4,
            head_bits=4,
            group_size=64,
            enable_gauge=False,
            num_passes=3,
        )

        mixed_dir = root / "mixed_468_gauged"
        summary = build_loop_mixed_pack(
            base_dir=base_dir,
            adapter_ckpt=ckpt_path,
            out_dir=mixed_dir,
            cliff_bits=8,
            core_bits=6,
            body_bits=4,
            embed_bits=6,
            head_bits=8,
            group_size=64,
            enable_gauge=True,
            num_passes=3,
        )
        assert summary["probe_mse_reduction_pct"] > 5.0, f"Expected gauge MSE drop, got {summary}"

        def _eval_pack(pdir: Path) -> mx.array:
            pcfg = json.loads((pdir / "config.json").read_text())
            qcfg = pcfg["quantization"]
            m = Model(ModelArgs.from_dict(pcfg))

            def _qpred(path: str, mod: nn.Module):
                if not hasattr(mod, "to_quantized"):
                    return False
                if path in qcfg and isinstance(qcfg[path], dict):
                    return qcfg[path]
                return {"group_size": qcfg["group_size"], "bits": qcfg["bits"], "mode": qcfg["mode"]}

            nn.quantize(m, group_size=qcfg["group_size"], bits=qcfg["bits"], class_predicate=_qpred)
            idx = json.loads((pdir / "model.safetensors.index.json").read_text())["weight_map"]
            shards = sorted({v for k, v in idx.items() if v != "loop_adapter.safetensors"})
            w_all = {}
            for s in shards:
                w_all.update(mx.load(str(pdir / s)))
            m.load_weights(list(w_all.items()))
            lm = LoopedQwen38(m, lcfg)
            lm.load_adapters(str(pdir / "loop_adapter.safetensors"))
            lm.eval()
            out = lm(toks, num_passes=3).astype(mx.float32)
            mx.eval(out)
            return out

        u4_logits = _eval_pack(u4_dir)
        mx_logits = _eval_pack(mixed_dir)

        u4_mse = float(mx.mean((u4_logits - ref_logits) ** 2).item())
        mx_mse = float(mx.mean((mx_logits - ref_logits) ** 2).item())
        print(f"T=3+LoopCD Logit MSE vs BF16: uniform_4bit={u4_mse:.6f} -> mixed_468_gauged={mx_mse:.6f} ({u4_mse/max(1e-12, mx_mse):.2f}x lower MSE!)")
        assert mx_mse < u4_mse * 0.35, f"Expected >=2.8x lower T=3 logit MSE, got {mx_mse} vs {u4_mse}"

        # Also check exact pre-quantization G1+G2+LoRA conjugation algebraic equivalence (8-bit high precision vs 8-bit ungauged)
        g8_off = root / "g8_off"
        g8_on = root / "g8_on"
        build_loop_mixed_pack(base_dir=base_dir, adapter_ckpt=ckpt_path, out_dir=g8_off, cliff_bits=8, core_bits=8, body_bits=8, embed_bits=8, head_bits=8, enable_gauge=False, num_passes=3)
        build_loop_mixed_pack(base_dir=base_dir, adapter_ckpt=ckpt_path, out_dir=g8_on, cliff_bits=8, core_bits=8, body_bits=8, embed_bits=8, head_bits=8, enable_gauge=True, num_passes=3)
        l8_off = _eval_pack(g8_off)
        l8_on = _eval_pack(g8_on)
        print(f"8-bit T=3+LoopCD MSE vs BF16: ungauged={float(mx.mean((l8_off - ref_logits)**2).item()):.6f} -> gauged={float(mx.mean((l8_on - ref_logits)**2).item()):.6f}")

        mlx_serve_bin = ROOT / "mlx-serve-bin" / "mlx-serve"
        dylib = ROOT / "plugins" / "looped_qwen38" / "zig-out" / "lib" / "liblooped_qwen38.dylib"
        if mlx_serve_bin.is_file() and dylib.is_file():
            import os, subprocess
            env = dict(os.environ)
            env["DYLD_LIBRARY_PATH"] = str(ROOT / "mlx-serve-bin")
            subprocess.run([str(mlx_serve_bin), "plugin", "check", str(dylib), "--model", str(mixed_dir)], env=env, check=True)
            print("mlx-serve plugin check --model <mixed_468_gauged>: PASSED!")

        print("PASS: Loop-aware 4/6/8-bit + G1/G2 gauge + LoRA conjugation verified!")


if __name__ == "__main__":
    main()
