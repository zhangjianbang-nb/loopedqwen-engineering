import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from mlx_lm import load
from looped_qwen38 import LoopedQwen38, LoopConfig
sys.path.insert(0, "tests")
from test_loop_invariants import perturb

mx.random.seed(7)
base, _ = load("models/Qwen3.8-27B-8bit"); base.eval()
m = LoopedQwen38(base, LoopConfig(num_passes=3)); m.eval()
perturb(m, 1e-3)

prompt = mx.random.randint(1000, 20000, (1, 24))
cache = m.make_loop_cache(3)
logits, cores = m(prompt, cache=cache, deep_supervision=False, return_core=True)
mx.eval(logits, *cores)
toks = [prompt]; cur = logits[:, -1:]
for i in range(8):
    nxt = mx.argmax(cur, axis=-1); toks.append(nxt)
    logits, cores = m(nxt, cache=cache, deep_supervision=False, return_core=True)
    mx.eval(logits, *cores)
    cur = logits[:, -1:]

prefix = mx.concatenate(toks, axis=1)
refl, refc = m(prefix, cache=None, deep_supervision=False, return_core=True)
mx.eval(refl, *refc)
print("prefix", prefix.shape)
for p in range(3):
    a, b = cores[p][:, -1:], refc[p][:, -1:]
    rel = (a - b).abs().max().item() / (b.abs().max().item() + 1e-9)
    print(f"core[{p}] absmax={b.abs().max().item():.3f} maxdiff={(a-b).abs().max().item():.3e} rel={rel:.3e}")
print("logits diff", (logits[:, -1] - refl[:, -1]).abs().max().item(), "logit absmax", refl[:, -1].abs().max().item())
print("argmax cached", mx.argmax(logits[:, -1], -1).item(), "ref", mx.argmax(refl[:, -1], -1).item())
