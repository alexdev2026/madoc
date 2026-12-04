"""An LM Studio-compatible front for vLLM servers, so the teammates' agents run
unchanged on a Linux GPU (Great Lakes). Standard library only.

    python -m madoc_agents.lmstudio_gateway --port 1234 \\
        --model gemma-4-e4b=http://127.0.0.1:8001/v1@131072 \\
        --model gemma-4-e2b=http://127.0.0.1:8002/v1@131072 \\
        --model qwen3.5-4b=http://127.0.0.1:8003/v1@262144

Each vLLM server serves one model under the identifier their code uses
(``vllm serve ... --served-model-name gemma-4-e2b --max-model-len 131072``).
Their client (llm/client.py) relies on four LM Studio behaviours, emulated here:

1. ``GET /api/v0/models`` lists each model with ``state`` and
   ``loaded_context_length`` (their ``check_models`` refuses a model that is
   not loaded at its full context). The length reported is vLLM's own
   ``max_model_len`` when it says so, else the configured one.
2. ``reasoning_effort: "none"`` turns thinking off. vLLM takes it as a chat
   template argument instead: ``chat_template_kwargs.enable_thinking = false``.
3. A prompt that does not fit is rejected with a message their client
   recognises ("greater than the context length" -> ContextLimitError).
4. LM Studio lets a reply run until the context is full (then
   ``finish_reason: "length"``); vLLM refuses a request whose prompt plus
   ``max_tokens`` exceeds the context. The gateway then lowers ``max_tokens`` to
   what fits and sends it again, which gives LM Studio's result.

Only addresses on this computer are served and forwarded to.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
# The wording their client looks for (llm/client.py CONTEXT_LIMIT_MESSAGES).
LMSTUDIO_CONTEXT_MESSAGE = "The number of tokens to keep from the initial prompt is greater than the context length"
# vLLM's ways of saying that a request does not fit (several versions).
VLLM_CONTEXT = re.compile(r"maximum context length|max_model_len|is too long|exceeds? (the )?(context|limit|maximum)",
                          re.IGNORECASE)
# "... maximum context length is 131072 tokens. However, you requested 131876 tokens
#  (130852 in the messages, 1024 in the completion)"
VLLM_REQUESTED = re.compile(r"maximum context length is (\d+) tokens.*?\((\d+) in the messages, (\d+) in the completion\)",
                            re.IGNORECASE | re.DOTALL)
# Newer vLLM: "... (parameter=max_tokens, value=1024) ... prompt contains at least 130852 input tokens"
VLLM_PROMPT_TOKENS = re.compile(r"(?:prompt contains|input tokens?:?)\D{0,20}(\d+)", re.IGNORECASE)
VLLM_MAX_LEN = re.compile(r"(?:maximum context length is|max_model_len[ =:]+|context length of)\D{0,5}(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class Backend:
    identifier: str
    url: str  # the vLLM server's OpenAI base URL, ending in /v1
    context_length: int
    arch: str = ""
    quantization: str = "bf16"
    engine: str = "vllm"  # reported as publisher and compatibility_type


def parse_model(spec: str) -> Backend:
    """``ID=URL@CONTEXT[,arch=...,quant=...,engine=...]``"""
    head, *extras = spec.split(",")
    identifier, _, rest = head.partition("=")
    url, _, ctx = rest.rpartition("@")
    if not (identifier and url and ctx.isdigit()):
        raise ValueError(f"--model must be ID=URL@CONTEXT, not {spec!r}")
    opts = dict(e.split("=", 1) for e in extras)
    if urlsplit(url).hostname not in LOCAL_HOSTS:
        raise ValueError(f"{url} is not on this computer")
    return Backend(identifier, url.rstrip("/"), int(ctx), opts.get("arch", ""), opts.get("quant", "bf16"),
                   opts.get("engine", "vllm"))


class Gateway:
    def __init__(self, backends: list[Backend], *, host: str = "127.0.0.1", port: int = 1234,
                 timeout: float = 3600.0) -> None:
        if host not in LOCAL_HOSTS:
            raise ValueError("the gateway serves this computer only")
        self.backends = {b.identifier: b for b in backends}
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._lock = threading.Lock()
        self._status: dict[str, tuple[float, bool, int | None]] = {}
        gateway = self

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
                if path.endswith("/api/v0/models"):
                    self._send(200, gateway.lmstudio_models())
                elif path.endswith("/v1/models"):
                    self._send(200, {"object": "list", "data": [
                        {"id": m["id"], "object": "model"} for m in gateway.lmstudio_models()["data"]
                        if m["state"] == "loaded"]})
                else:
                    self._send(404, {"error": f"unknown path {self.path}"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    self._send(400, {"error": "the request is not valid JSON"})
                    return
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    self._send(404, {"error": f"unknown path {self.path}"})
                    return
                self._send(*gateway.chat(body))

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> Gateway:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> Gateway:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    # -- LM Studio's model list -------------------------------------------------

    def _probe(self, b: Backend) -> tuple[bool, int | None]:
        """Is the backend up, and its max_model_len if it reports one (cached 5 s)."""
        with self._lock:
            hit = self._status.get(b.identifier)
        if hit and time.monotonic() - hit[0] < 5.0:
            return hit[1], hit[2]
        try:
            with self._opener.open(b.url + "/models", timeout=10) as r:
                data = json.load(r)
            card = next((m for m in data.get("data", []) if m.get("id") == b.identifier), None)
            up, max_len = card is not None, (card or {}).get("max_model_len")
        except (OSError, ValueError):
            up, max_len = False, None
        with self._lock:
            self._status[b.identifier] = (time.monotonic(), up, max_len)
        return up, max_len

    def lmstudio_models(self) -> dict[str, Any]:
        items = []
        for b in self.backends.values():
            up, max_len = self._probe(b)
            items.append({
                "id": b.identifier, "object": "model", "type": "llm", "publisher": b.engine,
                "arch": b.arch, "compatibility_type": b.engine, "quantization": b.quantization,
                "state": "loaded" if up else "not-loaded",
                "max_context_length": b.context_length,
                "loaded_context_length": (max_len or b.context_length) if up else None,
            })
        return {"object": "list", "data": items}

    # -- chat ---------------------------------------------------------------------

    def chat(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        b = self.backends.get(body.get("model", ""))
        if b is None:
            return 404, {"error": f"model {body.get('model')!r} not found; loaded: {', '.join(self.backends)}"}
        body = dict(body)
        if body.pop("reasoning_effort", None) == "none":
            kwargs = dict(body.get("chat_template_kwargs") or {})
            kwargs.setdefault("enable_thinking", False)
            body["chat_template_kwargs"] = kwargs
        status, payload = self._forward(b, body)
        if status == 400 and _is_context_error(payload):
            fitted = _fit_max_tokens(payload, body.get("max_tokens"))
            if fitted is not None:
                status, payload = self._forward(b, {**body, "max_tokens": fitted})
            if status == 400 and _is_context_error(payload):
                return 400, {"error": f"{LMSTUDIO_CONTEXT_MESSAGE} ({_message(payload)[:300]})"}
        return status, payload

    def _forward(self, b: Backend, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(b.url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=self.timeout) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            raw = e.read().decode(errors="replace")
            try:
                return e.code, json.loads(raw)
            except ValueError:
                return e.code, {"error": raw[:1000]}
        except (OSError, ValueError) as e:
            # LM Studio answers a request it cannot serve with an error, not a dropped connection.
            return 503, {"error": f"{b.identifier} is not available (vLLM at {b.url}): {e}"}


def _message(payload: dict[str, Any]) -> str:
    err = payload.get("error", payload.get("message", payload))
    if isinstance(err, dict):
        err = err.get("message", err)
    return str(err)


def _is_context_error(payload: dict[str, Any]) -> bool:
    return bool(VLLM_CONTEXT.search(_message(payload)))


def _fit_max_tokens(payload: dict[str, Any], max_tokens: Any) -> int | None:
    """The largest max_tokens that fits, if the prompt alone fits; else None."""
    msg = _message(payload)
    m = VLLM_REQUESTED.search(msg)
    if m:
        limit, prompt = int(m.group(1)), int(m.group(2))
    else:
        p, lim = VLLM_PROMPT_TOKENS.search(msg), VLLM_MAX_LEN.search(msg)
        if not (p and lim):
            return None
        limit, prompt = int(lim.group(1)), int(p.group(1))
    room = limit - prompt
    if room <= 0 or (isinstance(max_tokens, int) and room >= max_tokens):
        return None
    return room


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=1234)
    ap.add_argument("--model", action="append", required=True, help="ID=URL@CONTEXT[,arch=...,quant=...,engine=...]")
    args = ap.parse_args(argv)
    gw = Gateway([parse_model(m) for m in args.model], port=args.port)
    print(f"LM Studio-compatible gateway on {gw.base_url} for: "
          + ", ".join(f"{b.identifier} -> {b.url}" for b in gw.backends.values()), flush=True)
    try:
        gw.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
