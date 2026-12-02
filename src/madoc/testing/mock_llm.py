"""A mock OpenAI-compatible server for testing LLM-backed components without a
GPU or LM Studio (standard library only).

    with MockLLMServer() as llm:                 # random free port on 127.0.0.1
        client = ChatClient(base_url=llm.base_url)
        ...
    llm.requests                                 # every request body received

Or from a shell, to point a whole run at it: ``madoc mock-llm --port 1234``.

Replies:
  * ``response_format`` json_schema -> a minimal instance of that schema
    (objects get every property; strings are "mock <property>"; arrays get
    ``minItems`` elements, enums their first values).
  * plain chat -> ``reply_text`` (default: a one-line docstring).
  * ``usage`` is reported as characters / 4.
Fault injection:
  * ``faults``: list consumed one per request; each is a dict with any of
    ``status`` (HTTP error code), ``error`` (error message), ``content`` (raw
    reply content), ``delay_s``, ``finish_reason``.
  * ``delay_s``: added to every chat request (emulates generation time).
  * ``context_chars``: reject prompts longer than this many characters with an
    LM Studio-style "context length" error (emulates the loaded context window).
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def instance_of(schema: dict[str, Any], name: str = "value") -> Any:
    """Deterministic minimal instance of a (simple) JSON schema."""
    if "enum" in schema:
        return schema["enum"][0]
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "null")
    if t == "object":
        return {k: instance_of(v, k) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        items = schema.get("items", {})
        n = schema.get("minItems", 0)
        if "enum" in items:  # e.g. "choose task ids": the first n allowed values
            return list(items["enum"][:n])
        return [instance_of(items, name) for _ in range(n)]
    if t == "string":
        return f"mock {name}"
    if t in ("integer", "number"):
        return 0
    if t == "boolean":
        return False
    return None


class MockLLMServer:
    def __init__(self, *, host: str = "127.0.0.1", port: int = 0, model: str = "mock-model",
                 reply_text: str = "Mock docstring describing the target.", faults: list[dict] | None = None,
                 context_chars: int | None = None, delay_s: float = 0.0) -> None:
        self.model, self.reply_text, self.context_chars = model, reply_text, context_chars
        self.delay_s = delay_s  # added to every chat request (emulates generation time)
        self.faults = list(faults or [])
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # quiet
                pass

            def _send(self, status: int, payload: dict[str, Any]) -> None:
                blob = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/").endswith("/models"):
                    self._send(200, {"object": "list", "data": [{"id": server.model, "object": "model"}]})
                else:
                    self._send(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                status, payload = server._reply(self.path, body)
                self._send(status, payload)

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02},
                                        daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> MockLLMServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> MockLLMServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def _reply(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not path.rstrip("/").endswith("/chat/completions"):
            return 404, {"error": {"message": f"unknown path {path}"}}
        with self._lock:
            self.requests.append(body)
            fault = self.faults.pop(0) if self.faults else {}
        if fault.get("delay_s") or self.delay_s:
            time.sleep(fault.get("delay_s", 0.0) + self.delay_s)
        if "status" in fault:
            return fault["status"], {"error": {"message": fault.get("error", "injected failure")}}
        prompt = "".join(str(m.get("content", "")) for m in body.get("messages", []))
        if self.context_chars is not None and len(prompt) > self.context_chars:
            return 400, {"error": {"message": f"The number of tokens to keep from the initial prompt is greater "
                                              f"than the context length ({len(prompt)} chars > {self.context_chars})"}}
        if "content" in fault:
            content = fault["content"]
        else:
            rf = body.get("response_format") or {}
            schema = (rf.get("json_schema") or {}).get("schema") if rf.get("type") == "json_schema" else None
            content = json.dumps(instance_of(schema)) if schema is not None else self.reply_text
        return 200, {
            "id": "mock", "object": "chat.completion", "model": body.get("model", self.model),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": fault.get("finish_reason", "stop")}],
            "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(content) // 4,
                      "total_tokens": (len(prompt) + len(content)) // 4},
        }
