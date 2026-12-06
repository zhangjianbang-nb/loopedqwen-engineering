import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from mlx_lm import load
from looped_qwen38 import LoopedQwen38, LoopConfig

mx.random.seed(7)
base, _ = load("models/Qwen3.8-27B-8bit")
base.eval()
prompt = mx.random.randint(1000, 20000, (1, 24))

m3 = LoopedQwen38(base, LoopConfig(num_passes=3)); m3.eval()
c1 = m3.make_loop_cache(1)
c3 = m3.make_loop_cache(3)
l1 = m3(prompt, cache=c1, num_passes=1, deep_supervision=False)
l3 = m3(prompt, cache=c3, num_passes=3, deep_supervision=False)
mx.eval(l1, l3)
print("prefill T1 vs T3 cached:", (l1 - l3).abs().max().item())
toks=[prompt]; cur=l1[:, -1:]
for i in range(3):
    nxt = mx.argmax(cur, axis=-1); toks.append(nxt)
    a = m3(nxt, cache=c1, num_passes=1, deep_supervision=False)
    b = m3(nxt, cache=c3, num_passes=3, deep_supervision=False)
    mx.eval(a,b)
    print(f"step {i}: T1 vs T3 cached {(a-b).abs().max().item():.3e}")
    cur = b[:, -1:]
