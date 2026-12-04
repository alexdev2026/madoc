"""Serve one MLX model with LM Studio's own MLX engine (``mlx_engine``) behind an
OpenAI-style ``/v1/chat/completions``, so the teammates' agents get the replies
LM Studio would give, on a Linux GPU (mlx's CUDA backend). Put
``madoc_agents.lmstudio_gateway`` in front of it, as for vLLM.

    python -m madoc_agents.mlx_server --model DIR --served-model-name gemma-4-e2b \\
        --port 8002 --context-length 131072 --parallel 4 --seed 0

Why not the engine's own ``mlx_engine.server``: for a vision model (Gemma 4) it
renders the prompt through the processor, which writes the system message as a
Python list (``[{'type': 'text', ...}]``), 278 tokens more than LM Studio sends.
LM Studio renders the chat template from the tokenizer and hands the engine
tokens, so this server does the same and then calls the engine's
``load_model``, ``tokenize`` and ``create_generator``: the same batched
generation path, the same Gemma 4 handling and (for ``response_format``) the
same JSON-schema logits processor as LM Studio.

Reply behaviour, as LM Studio's:
* ``reasoning_effort: "none"`` (or ``chat_template_kwargs``) sets the template's
  ``enable_thinking``;
* a prompt that does not fit the context is refused with "... greater than the
  context length"; otherwise ``max_tokens`` is lowered to what fits;
* ``finish_reason`` is ``stop`` or ``length``; ``usage`` counts tokens.

Only addresses on this computer are served.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
CONTEXT_MESSAGE = "The number of tokens to keep from the initial prompt is greater than the context length"
# Request fields passed to the engine, by their engine name.
_SAMPLING = {"top_k": "top_k", "top_p": "top_p", "min_p": "min_p", "repeat_penalty": "repetition_penalty"}


@dataclass
class Engine:
    """What the server needs from mlx_engine (a fake one in tests)."""

    render: Callable[[list[dict[str, Any]], dict[str, Any]], str]  # messages, template kwargs -> prompt text
    tokenize: Callable[[str], list[int]]
    generate: Callable[..., Iterable[Any]]  # (tokens, **kwargs) -> GenerationResult-like items
    context_length: int
    defaults: dict[str, Any] = field(default_factory=dict)  # sampling settings sent when a request has none


def load_engine(model: str, *, context_length: int, parallel: int, seed: int | None,
                defaults: dict[str, Any] | None = None) -> Engine:
    import mlx.core as mx
    import mlx_engine  # LM Studio's engine; only in the MLX environment

    # LM Studio fits the context to the Mac's memory; that reads a Metal-only device value
    # (a KeyError on CUDA), so it is used only where the device reports it. For prompts
    # under 64k tokens the fitted plan uses the default prefill step anyway.
    auto_fit = "max_recommended_working_set_size" in mx.device_info()
    kit = mlx_engine.load_model(model, max_kv_size=context_length, max_seq_nums=parallel, seed=seed,
                                trust_remote_code=False, auto_fit_context=auto_fit)
    hf_tokenizer = getattr(kit.tokenizer, "_tokenizer", kit.tokenizer)
    fitted = mlx_engine.get_runtime_load_info(kit).get("context_length") or context_length

    def render(messages: list[dict[str, Any]], kwargs: dict[str, Any]) -> str:
        return hf_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)

    return Engine(render=render, tokenize=lambda text: list(mlx_engine.tokenize(kit, text)),
                  generate=lambda tokens, **kw: mlx_engine.create_generator(kit, tokens, **kw),
                  context_length=min(int(fitted), context_length), defaults=dict(defaults or {}))


class MlxServer:
    def __init__(self, engine: Engine, name: str, *, host: str = "127.0.0.1", port: int = 0) -> None:
        if host not in LOCAL_HOSTS:
            raise ValueError("the server serves this computer only")
        self.engine, self.name = engine, name
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _send(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.rstrip("/")
                if path.endswith("/v1/models"):
                    self._send(200, {"object": "list", "data": [
                        {"id": server.name, "object": "model", "max_model_len": server.engine.context_length}]})
                elif path == "/health":
                    self._send(200, {"status": "ok"})
                else:
                    self._send(404, {"error": f"unknown path {self.path}"})

            def do_POST(self) -> None:  # noqa: N802
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                except ValueError:
                    self._send(400, {"error": "the request is not valid JSON"})
                    return
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    self._send(404, {"error": f"unknown path {self.path}"})
                    return
                self._send(*server.chat(body))

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> MlxServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def chat(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if body.get("model") not in (None, self.name):
            return 404, {"error": f"model {body.get('model')!r} not found; loaded: {self.name}"}
        if body.get("stream"):
            return 400, {"error": "streaming is not supported"}
        kwargs = dict(body.get("chat_template_kwargs") or {})
        if body.get("reasoning_effort") == "none":
            kwargs.setdefault("enable_thinking", False)
        try:
            tokens = self.engine.tokenize(self.engine.render(body["messages"], kwargs))
        except (KeyError, TypeError, ValueError) as e:
            return 400, {"error": f"cannot render the messages: {e}"}
        room = self.engine.context_length - len(tokens)
        if room <= 0:
            return 400, {"error": f"{CONTEXT_MESSAGE} ({len(tokens)} prompt tokens, "
                                  f"context {self.engine.context_length})"}
        max_tokens = body.get("max_tokens")
        max_tokens = room if not isinstance(max_tokens, int) or max_tokens <= 0 else min(max_tokens, room)
        gen: dict[str, Any] = {"temp": float(body.get("temperature", 0.0)), "max_tokens": max_tokens,
                               "request_id": str(uuid.uuid4())}
        for key, engine_key in _SAMPLING.items():
            value = body.get(key, self.engine.defaults.get(key))
            if value is not None:
                gen[engine_key] = value
        if body.get("seed") is not None:
            gen["seed"] = body["seed"]  # ignored by the batched path, as in LM Studio
        rf = body.get("response_format") or {}
        if rf.get("type") == "json_schema":
            gen["json_schema"] = json.dumps((rf.get("json_schema") or {}).get("schema", {}))
        text, completion, finish = [], 0, None
        try:
            for result in self.engine.generate(tokens, **gen):
                text.append(result.text)
                completion += len(result.tokens)
                if result.stop_condition is not None:
                    finish = "length" if result.stop_condition.stop_reason == "token_limit" else "stop"
                    break
        except Exception as e:  # noqa: BLE001 - reported to the client, like LM Studio does
            return 500, {"error": f"generation failed: {type(e).__name__}: {e}"}
        return 200, {
            "id": f"chatcmpl-{gen['request_id']}", "object": "chat.completion", "created": int(time.time()),
            "model": self.name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text)},
                         "finish_reason": finish or "stop"}],
            "usage": {"prompt_tokens": len(tokens), "completion_tokens": completion,
                      "total_tokens": len(tokens) + completion},
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="the MLX model folder")
    ap.add_argument("--served-model-name", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--context-length", type=int, required=True)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat-penalty", type=float, default=None,
                    help="used when a request sends none (LM Studio applies its own default)")
    args = ap.parse_args(argv)
    defaults = {} if args.repeat_penalty is None else {"repeat_penalty": args.repeat_penalty}
    engine = load_engine(args.model, context_length=args.context_length, parallel=args.parallel, seed=args.seed,
                         defaults=defaults)
    srv = MlxServer(engine, args.served_model_name, host=args.host, port=args.port)
    print(f"{args.served_model_name} ({args.model}) on {srv.base_url}, context {engine.context_length}, "
          f"{args.parallel} at once", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
