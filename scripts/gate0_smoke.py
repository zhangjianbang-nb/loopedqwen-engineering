"""Gate 0: baseline stock-model timing + wrapper identity smoke test."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx

MODEL = str(Path(__file__).resolve().parents[1] / "models/Qwen3.8-27B-8bit")

mx.random.seed(0)

from mlx_lm import load
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler

t0 = time.time()
model, tokenizer = load(MODEL)
print(f"load_seconds={time.time()-t0:.1f}")
model.eval()
print(f"resident_weights_gb={mx.get_active_memory()/1e9:.2f}")

messages = [{"role": "user", "content": "Write a detailed Python implementation of a binary search tree with insert, delete, search, and all three traversal methods. Include docstrings."}]
prompt = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, enable_thinking=False, tokenize=False
)
print("prompt_tokens=", len(tokenizer.encode(prompt)))

mx.reset_peak_memory()
gen = stream_generate(
    model,
    tokenizer,
    prompt,
    max_tokens=128,
    sampler=make_sampler(temp=0.0),
)
last = None
for r in gen:
    last = r
print(json.dumps({
    "prompt_tokens": last.prompt_tokens,
    "generation_tokens": last.generation_tokens,
    "prompt_tps": round(last.prompt_tps, 2),
    "generation_tps": round(last.generation_tps, 2),
    "peak_memory_gb": round(last.peak_memory, 3),
}, indent=2))

# ---- wrapper identity parity (short, no cache) ----
from looped_qwen38 import LoopedQwen38, LoopConfig

ids = mx.array(tokenizer.encode(prompt))[None]
mx.reset_peak_memory()
t0 = time.time()
base_logits = model(ids)
mx.eval(base_logits)
print(f"stock_forward_s={time.time()-t0:.2f} peak_gb={mx.get_peak_memory()/1e9:.2f}")

for T in (1, 2, 3):
    cfg = LoopConfig(num_passes=T)
    t0 = time.time()
    looped = LoopedQwen38(model, cfg)
    looped.eval()
    mx.eval(looped.trainable_parameters())
    build_s = time.time() - t0
    mx.reset_peak_memory()
    t0 = time.time()
    out = looped(ids, deep_supervision=False)
    mx.eval(out)
    fwd_s = time.time() - t0
    diff = (out - base_logits).abs().max().item()
    print(json.dumps({
        "T": T,
        "build_s": round(build_s, 1),
        "forward_s": round(fwd_s, 2),
        "max_abs_logit_diff": diff,
        "trainable_params": looped.num_trainable_parameters(),
        "cache_slots": looped.cache_slots(),
        "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
    }))
    looped.unwrap_lora()
    del looped
    import gc; gc.collect(); mx.clear_cache()
