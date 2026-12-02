"""Minimal OpenAI-compatible chat client (standard library only).

Works against LM Studio's local server (``lms server start``, default
http://localhost:1234/v1), LM Studio headless (``llmster``) and vLLM. It does
ONE request per call and maps every failure onto the orchestrator's error
classes; retries and backoff are the executor's job.

    | situation                                      | raises                |
    |------------------------------------------------|-----------------------|
    | timeout, connection refused/reset, HTTP 5xx/429 | TransientAgentError   |
    | "context length"-style rejection of the prompt | ContextOverflowError  |
    | reply is not the expected shape / not JSON     | InvalidOutputError    |
    | other HTTP 4xx (bad model name, bad request)   | FatalAgentError       |

Thread-safe: no shared mutable state except the usage totals (locked).
"""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from madoc.contracts.agents import (
    ContextOverflowError,
    FatalAgentError,
    InvalidOutputError,
    TransientAgentError,
    Usage,
)

_OVERFLOW = re.compile(
    r"context (length|window|size)|maximum context|too many tokens|n_ctx|prompt is too long|"
    r"tokens to keep .* greater than", re.IGNORECASE)


@dataclass(frozen=True)
class ChatResult:
    text: str
    usage: Usage
    finish_reason: str | None


@dataclass
class ChatClient:
    base_url: str = "http://localhost:1234/v1"
    model: str = "local-model"
    api_key: str | None = None  # default: $MADOC_LLM_API_KEY (LM Studio ignores it)
    timeout_s: float = 300.0
    temperature: float = 0.0
    seed: int | None = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _total: Usage = field(default_factory=Usage, repr=False)

    def describe(self) -> dict[str, Any]:
        return {"base_url": self.base_url, "model": self.model, "temperature": self.temperature,
                "seed": self.seed, "timeout_s": self.timeout_s}

    @property
    def total_usage(self) -> Usage:
        with self._lock:
            return self._total

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int,
             json_schema: dict[str, Any] | None = None, schema_name: str = "output") -> ChatResult:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                                "temperature": self.temperature, "stream": False}
        if self.seed is not None:
            body["seed"] = self.seed
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": schema_name, "strict": True, "schema": json_schema}}
        key = self.api_key or os.environ.get("MADOC_LLM_API_KEY")
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        req = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers, method="POST")
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            if _OVERFLOW.search(detail):
                raise ContextOverflowError(f"HTTP {e.code}: {detail}") from e
            if e.code >= 500 or e.code in (408, 429):
                raise TransientAgentError(f"HTTP {e.code}: {detail}") from e
            raise FatalAgentError(f"HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
            raise TransientAgentError(f"{type(e).__name__}: {e}") from e
        latency = time.monotonic() - started
        try:
            data = json.loads(raw)
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise TypeError("content is not a string")
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise InvalidOutputError(f"unexpected response shape: {raw[:300]!r}") from e
        u = data.get("usage") or {}
        usage = Usage(int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)), 1, latency)
        with self._lock:
            self._total = self._total + usage
        return ChatResult(text, usage, choice.get("finish_reason"))

    def chat_json(self, messages: list[dict[str, str]], *, max_tokens: int, json_schema: dict[str, Any],
                  schema_name: str = "output") -> tuple[Any, ChatResult]:
        """Structured output: returns (parsed JSON, raw result). Unparsable -> InvalidOutputError."""
        res = self.chat(messages, max_tokens=max_tokens, json_schema=json_schema, schema_name=schema_name)
        if res.finish_reason == "length":
            raise InvalidOutputError(f"output hit max_tokens={max_tokens} before the JSON was complete")
        try:
            return json.loads(_strip_fences(res.text)), res
        except ValueError as e:
            raise InvalidOutputError(f"model did not return JSON: {res.text[:200]!r}") from e


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()
