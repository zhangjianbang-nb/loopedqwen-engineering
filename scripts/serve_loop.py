"""Serve stock or fixed-depth Looped Qwen3.8 via the local OpenAI-compatible API.

v2 upgrades for coding & fast speculative inference:
  * Advertises full native thinking tiers for BOTH stock and looped arms:
    ``qwen38-t2-xhigh``, ``qwen38-t2-medium``, ``qwen38-t2-low``, ``qwen38-t2-off``
    (and matching IDs for ``base`` or any ``--depth N``).
  * Optional ``--enable-mtp`` lossless self-speculative decoding via ``speculative.py``
    (with ``--num-draft-tokens`` and ``--think-cap`` graceful ``</think>`` closure
    so long coding reasoning chains never exhaust ``max_tokens`` before emitting code).
  * Multi-turn prefix caching (``--prompt-cache-size``, snapshotting prefill state
    before ``<think>`` tokens so subsequent coding-agent tool turns reuse KV/DeltaNet
    caches cleanly).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import LRUPromptCache
from mlx_lm.server import APIHandler, ResponseGenerator, _run_http_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from looped_qwen38 import LoopConfig, LoopedQwen38
from speculative import (
    SpecDecodeStats,
    attach_mtp,
    clone_cache,
    mtp_speculative_stream,
    resolve_mtp_file,
)


class ServedLoop(LoopedQwen38):
    def make_cache(self):
        return self.make_loop_cache()


def _build_modes(prefix: str) -> dict[str, tuple[bool, str]]:
    return {
        f"{prefix}-off": (False, "low"),
        f"{prefix}-low": (True, "low"),
        f"{prefix}-medium": (True, "medium"),
        f"{prefix}-xhigh": (True, "xhigh"),
    }


class FixedModel:
    is_batchable = False
    draft_model = None

    def __init__(self, args):
        self.cli_args = args
        self.model_key = (
            str(args.model),
            str(args.checkpoint) if args.depth else None,
            args.depth,
        )
        prefix = f"qwen38-t{args.depth}" if args.depth else "qwen38-base"
        self.modes = _build_modes(prefix)
        self.default_id = f"{prefix}-xhigh" if args.depth else "qwen38-base-off"

        config = json.loads((args.model / "config.json").read_text())
        text_cfg = config.get("text_config", config)
        self.context = min(args.context, text_cfg["max_position_embeddings"])

        model, self.tokenizer = load(str(args.model))
        if args.depth:
            metadata = json.loads(args.checkpoint.with_suffix(".json").read_text())
            if metadata.get("version", 1) < 2:
                self.default_id = f"{prefix}-off"
            t_max = metadata.get("T_max", metadata["loop_config"].get("max_passes", 8))
            if args.depth > t_max:
                raise ValueError(f"checkpoint trained only through T={t_max}")
            cfg = LoopConfig.from_metadata(metadata, num_passes=args.depth)
            model = ServedLoop(model, cfg)
            model.load_adapters(str(args.checkpoint), strict=False)
            logging.info(
                "Loaded loop adapter %s (schema v%d, mode=%s, default=%s)",
                args.checkpoint,
                metadata.get("version", 1),
                cfg.mode,
                self.default_id,
            )
        elif args.enable_mtp:
            # Wrap stock T=1 in ServedLoop(num_passes=1) so stock also gets
            # lossless hybrid-cache MTP speculative decoding if requested!
            cfg = LoopConfig(num_passes=1)
            model = ServedLoop(model, cfg)

        self.mtp_active = False
        if args.enable_mtp and isinstance(model, LoopedQwen38):
            mtp_file = resolve_mtp_file(args.model, args.mtp_weights)
            if mtp_file is None:
                raise FileNotFoundError(
                    f"--enable-mtp requested, but no model-mtp.safetensors found in {args.model}"
                )
            attach_mtp(model, mtp_weights_path=mtp_file, freeze_pretrained=True)
            self.mtp_active = True
            logging.info("Loaded BF16 MTP head from %s", mtp_file)

        model.eval()
        self.model = model

    def load_default(self):
        self.load(self.default_id)

    def load(self, model_path, adapter_path=None, draft_model_path=None):
        if model_path not in self.modes:
            raise ValueError(
                f"unknown model {model_path!r}; available: {', '.join(self.modes)}"
            )
        if adapter_path is not None or draft_model_path not in (None, "default_model"):
            raise ValueError("the model's checkpoint and decoding configuration are fixed")
        return self.model, self.tokenizer


class FixedResponseGenerator(ResponseGenerator):
    def _tokenize(self, tokenizer, request, args):
        on, effort = self.model_provider.modes[args.model.model]
        caller_kw = dict(getattr(args, "chat_template_kwargs", None) or {})
        args.chat_template_kwargs = {
            "enable_thinking": caller_kw.get("enable_thinking", on),
            "reasoning_effort": caller_kw.get("reasoning_effort", effort),
        }
        result = super()._tokenize(tokenizer, request, args)
        remaining = self.model_provider.context - len(result[0])
        if remaining <= 0:
            raise ValueError(
                f"prompt exceeds the served context ({self.model_provider.context} tokens)"
            )
        args.max_tokens = min(args.max_tokens, remaining)
        return result


class BenchmarkAPI(APIHandler):
    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self._set_completion_headers(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_models_request(self):
        provider = self.response_generator.model_provider
        self.send_json(
            {
                "object": "list",
                "data": [
                    {
                        "id": name,
                        "object": "model",
                        "owned_by": "local",
                        "max_model_len": provider.context,
                        "mtp_enabled": provider.mtp_active,
                    }
                    for name in provider.modes
                ],
            }
        )

    def do_POST(self):
        if self.path not in {"/detokenize", "/v1/detokenize"}:
            return super().do_POST()
        provider = self.response_generator.model_provider
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 4_000_000:
                raise ValueError("invalid request size")
            body = json.loads(self.rfile.read(size))
            provider.load(body.get("model", provider.default_id))
            tokens = body["tokens"]
            if not isinstance(tokens, list) or any(
                type(token) is not int for token in tokens
            ):
                raise ValueError("tokens must be an array of integers")
            text = provider.tokenizer.decode(tokens, skip_special_tokens=False)
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
            self.send_json({"error": str(exc)}, 400)
            return
        self.send_json({"prompt": text})

    def handle_completion(self, request, stop_words):
        provider = self.response_generator.model_provider
        if self.requested_model not in provider.modes:
            self.send_json({"error": f"unknown model {self.requested_model!r}"}, 404)
            return
        if self.max_tokens <= 0:
            self.send_json({"error": "max_tokens must be positive"}, 400)
            return
        choice = self.body.get("tool_choice", "auto")
        if choice == "none":
            request.tools = None
        elif choice not in (None, "auto"):
            self.send_json({"error": "only auto and none tool choice are supported"}, 400)
            return

        # Non-streaming MTP speculative fast path when --enable-mtp is active
        if provider.mtp_active and not self.stream and request.tools is None:
            return self._handle_mtp_nonstream(provider, request)

        return super().handle_completion(request, stop_words)

    def _handle_mtp_nonstream(self, provider: FixedModel, request):
        tok = provider.tokenizer
        on, effort = provider.modes[self.requested_model]
        prompt_ids = tok.apply_chat_template(
            self.body.get("messages", []),
            add_generation_prompt=True,
            enable_thinking=on,
            reasoning_effort=effort,
        )
        remaining = provider.context - len(prompt_ids)
        if remaining <= 0:
            self.send_json({"error": "prompt exceeds served context"}, 400)
            return
        cap = min(self.max_tokens, remaining)
        eos_ids = list(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
        think_end = (
            tok.encode("</think>\n\n", add_special_tokens=False)
            if on and provider.cli_args.think_cap
            else None
        )
        t0 = time.perf_counter()
        stats = SpecDecodeStats()
        out_ids = [
            s.token
            for s in mtp_speculative_stream(
                provider.model,
                prompt_ids,
                max_tokens=cap,
                num_draft=provider.cli_args.num_draft_tokens,
                eos_token_ids=eos_ids,
                think_end_tokens=think_end,
                think_cap=provider.cli_args.think_cap if on else None,
                prefill_step_size=provider.cli_args.prefill_step_size,
                stats_out=stats,
            )
        ]
        elapsed = time.perf_counter() - t0
        raw_text = tok.decode(out_ids)
        reasoning_content = None
        content = raw_text
        if on and "</think>" in raw_text:
            rc, _, rest = raw_text.rpartition("</think>")
            reasoning_content = rc.replace("<think>", "").strip()
            content = rest.lstrip("\n")
        elif on and "<think>" in raw_text:
            reasoning_content = raw_text.replace("<think>", "").strip()
            content = ""

        msg = {"role": "assistant", "content": content}
        if reasoning_content is not None:
            msg["reasoning_content"] = reasoning_content
        payload = {
            "id": f"chatcmpl-mtp-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.requested_model,
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": stats.finish_reason,
                    **(
                        {"token_ids": out_ids}
                        if self.body.get("return_token_ids")
                        else {}
                    ),
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(out_ids),
                "total_tokens": len(prompt_ids) + len(out_ids),
            },
            "speculative": {
                "method": "mtp",
                "acceptance_rate": round(stats.acceptance_rate, 4),
                "tokens_per_forward": round(stats.tokens_per_target_forward, 3),
                "tok_per_s": round(len(out_ids) / max(1e-6, elapsed), 2),
                "think_capped": stats.think_capped,
            },
        }
        self.send_json(payload)

    def generate_response(self, *args, **kwargs):
        response = super().generate_response(*args, **kwargs)
        choice = response["choices"][0]
        message = choice.get("message", choice.get("delta"))
        if message is not None:
            if "reasoning" in message:
                message["reasoning_content"] = message.pop("reasoning")
            if not self.stream:
                message.setdefault("content", None)
                if choice["finish_reason"] == "tool_calls" and not message.get(
                    "tool_calls"
                ):
                    choice["finish_reason"] = "stop"
        if self.body.get("return_token_ids") and kwargs.get("tokens") is not None:
            choice["token_ids"] = kwargs["tokens"]
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen3.8-27B-8bit")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Adapter .safetensors path (defaults to v2_coder/ckpt_2000 if present, else gate4_cotret/ckpt_300)",
    )
    parser.add_argument(
        "--depth", type=int, choices=range(9), default=0, help="0 serves stock Qwen"
    )
    parser.add_argument("--port", type=int, default=9128)
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--enable-mtp", action="store_true", help="Enable native BF16 MTP speculative decoding")
    parser.add_argument("--mtp-weights", type=Path, default=None)
    parser.add_argument("--num-draft-tokens", type=int, default=1)
    parser.add_argument("--think-cap", type=int, default=12000, help="Gracefully close </think> before hitting max_tokens")
    parser.add_argument("--prompt-cache-size", type=int, default=8)
    args = parser.parse_args()
    if args.checkpoint is None:
        v2_dir = ROOT / "runs/v2_coder"
        v2_ckpts = sorted(
            v2_dir.glob("ckpt_*.safetensors"),
            key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else 0,
        ) if v2_dir.is_dir() else []
        v1_archive = ROOT / "runs/gate4_cotret/ckpt_300.safetensors"
        if v2_ckpts:
            args.checkpoint = v2_ckpts[-1]
        elif v1_archive.exists():
            args.checkpoint = v1_archive
        else:
            args.checkpoint = v2_dir / "ckpt_600.safetensors"
    if args.context < 2 or args.max_tokens <= 0:
        parser.error("--context must exceed 1 and --max-tokens must be positive")
    args.chat_template_args = {}
    args.allowed_origins = ()
    args.temp = 0.0
    args.top_p = 1.0
    args.top_k = 0
    args.min_p = 0.0
    args.prefill_step_size = 512
    args.prompt_cache_bytes = 8_000_000_000
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        mx.set_memory_limit(85_000_000_000)
    except Exception:
        pass
    mx.set_cache_limit(2_000_000_000)
    provider = FixedModel(args)
    generator = FixedResponseGenerator(
        provider,
        LRUPromptCache(max_size=args.prompt_cache_size, max_bytes=args.prompt_cache_bytes),
    )
    _run_http_server("127.0.0.1", args.port, generator, handler_class=BenchmarkAPI)


if __name__ == "__main__":
    main()
