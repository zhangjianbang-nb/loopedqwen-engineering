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

# stock cache parity
scache = base.make_cache()
slog = base(prompt, cache=scache)
sref = base(prompt)
mx.eval(slog, sref)
print("stock prefill diff", (slog[:, -1] - sref[:, -1]).abs().max().item())
stoks = [prompt]; scur = slog[:, -1:]
for i in range(4):
    nxt = mx.argmax(scur, axis=-1); stoks.append(nxt)
    prefix = mx.concatenate(stoks, axis=1)
    slog = base(nxt, cache=scache); sref = base(prefix)
    mx.eval(slog, sref)
    print(f"stock step {i} len {prefix.shape[1]} diff", (slog[:, -1] - sref[:, -1]).abs().max().item())
    scur = slog[:, -1:]
del scache

for T in (1, 3):
    model = LoopedQwen38(base, LoopConfig(num_passes=T))
    model.eval()
    from looped_qwen38 import perturb  # noqa
    if T > 1:
        pass
    cache = model.make_loop_cache(T)
    logits = model(prompt, cache=cache, deep_supervision=False)
    ref = model(prompt, cache=None, deep_supervision=False)
    mx.eval(logits, ref)
    print(f"T={T} prefill diff {(logits[:, -1] - ref[:, -1]).abs().max().item():.3e}")
    toks = [prompt]
    cur = logits[:, -1:]
    for i in range(4):
        nxt = mx.argmax(cur, axis=-1)
        toks.append(nxt)
        prefix = mx.concatenate(toks, axis=1)
        logits = model(nxt, cache=cache, deep_supervision=False)
        ref = model(prefix, cache=None, deep_supervision=False)
        mx.eval(logits, ref)
        print(
            f"T={T} step {i} len {prefix.shape[1]} diff "
            f"{(logits[:, -1] - ref[:, -1]).abs().max().item():.3e}"
        )
        cur = logits[:, -1:]
    model.unwrap_lora()
    del model, cache
