"""Verify LoopedQwen38(T=1) is bit-identical to the frozen base after adapters load."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from mlx_lm import load
from looped_qwen38 import LoopedQwen38, LoopConfig

base, tok = load("models/Qwen3.8-27B-8bit")
ids = tok.apply_chat_template(
    [{"role": "user", "content": "What does print(2**10) output? Answer with the number."}],
    add_generation_prompt=True, enable_thinking=False,
)
x = mx.array([ids])
ref = base(x)
w = LoopedQwen38(base, LoopConfig(num_passes=4))
w.load_adapters("runs/gate3/ckpt_300.safetensors")
w.eval()
got = w.forward(x, num_passes=1)
mx.eval(ref, got)
print("max|T1 - base| =", float(mx.abs(ref - got).max()))
print("base argmax:", tok.decode([int(mx.argmax(ref[0, -1]))]))
