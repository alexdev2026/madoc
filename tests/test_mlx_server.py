"""The MLX server (LM Studio's engine behind an OpenAI-style API) with a fake
engine, driven through the gateway by the teammates' own client and
check_models. The real engine is exercised on Great Lakes (STAGE=gate).
Skipped unless their repository is available."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEAM_REPO = Path(os.environ.get("MADOC_TEAM_REPO", ROOT / "work" / "team"))
if sys.version_info < (3, 12) or not (TEAM_REPO / "llm" / "client.py").is_file():
    pytest.skip("teammates' repository or Python >= 3.12 not available", allow_module_level=True)
if str(TEAM_REPO) not in sys.path:
    sys.path.insert(0, str(TEAM_REPO))

from llm.client import ContextLimitError, ModelClient, ModelSettings  # noqa: E402
from llm.models import ModelProfile, check_models  # noqa: E402

from madoc_agents.lmstudio_gateway import Gateway, parse_model  # noqa: E402
from madoc_agents.mlx_server import Engine, MlxServer  # noqa: E402


@dataclass
class Stop:
    stop_reason: str


@dataclass
class Result:  # as mlx_engine's GenerationResult
    text: str
    tokens: list[int]
    stop_condition: Stop | None = None


class FakeEngine:
    """Renders 'role: content' lines (with the template kwargs); one token per word.
    Replies with `reply`, one word per result, stopping at max_tokens like the engine."""

    def __init__(self, context: int, reply: str = "Does the thing.") -> None:
        self.calls: list[dict[str, Any]] = []
        self.rendered: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        self.reply = reply
        self.engine = Engine(render=self.render, tokenize=lambda text: list(range(len(text.split()))),
                             generate=self.generate, context_length=context, defaults={"repeat_penalty": 1.1})

    def render(self, messages: list[dict[str, Any]], kwargs: dict[str, Any]) -> str:
        self.rendered.append((messages, kwargs))
        return " ".join(f"{m['role']}: {m['content']}" for m in messages)

    def generate(self, tokens: list[int], **kw: Any):
        self.calls.append(kw)
        words = self.reply.split(" ")
        for i, w in enumerate(words[: kw["max_tokens"]]):
            last = i == len(words) - 1
            done = last or i + 1 == kw["max_tokens"]
            stop = Stop("eos_token" if last else "token_limit") if done else None
            yield Result(w + ("" if last else " "), [i], stop)


@pytest.fixture
def stack():
    fake = FakeEngine(context=50)
    with MlxServer(fake.engine, "gemma-4-e2b", port=0) as srv:
        gw = Gateway([parse_model(f"gemma-4-e2b={srv.base_url}@50,arch=gemma4,quant=mlx-4bit,engine=mlx")], port=0)
        with gw:
            yield ModelClient(gw.base_url), fake


def _profile(identifier: str, ctx: int) -> ModelProfile:
    return ModelProfile(identifier=identifier, model_key=identifier, folder=Path("."), context_length=ctx,
                        parallel=1, peak_gib_per_1k_tokens=0.1, weights_gib=1.0)


def test_their_check_passes_thinking_is_off_and_lm_studio_defaults_apply(stack):
    client, fake = stack
    assert check_models(client, [_profile("gemma-4-e2b", 50)], probe=True) == []
    assert fake.rendered[-1][1] == {"enable_thinking": False}
    call = fake.calls[-1]
    assert call["temp"] == 0.0 and call["repetition_penalty"] == 1.1 and call["max_tokens"] == 16
    details = client.get_model_details("gemma-4-e2b")
    assert (details["compatibility_type"], details["quantization"], details["loaded_context_length"]) == \
        ("mlx", "mlx-4bit", 50)


def test_reply_finish_reason_and_usage(stack):
    client, _ = stack
    r = client.generate([{"role": "user", "content": "doc this"}], ModelSettings(model="gemma-4-e2b"))
    assert (r.text, r.finish_reason, r.input_tokens, r.output_tokens) == ("Does the thing.", "stop", 3, 3)
    r = client.generate([{"role": "user", "content": "doc this"}], ModelSettings(model="gemma-4-e2b", max_tokens=2))
    assert (r.text, r.finish_reason, r.output_tokens) == ("Does the ", "length", 2)


def test_prompt_that_does_not_fit_is_their_context_limit_and_room_is_capped(stack):
    client, fake = stack
    with pytest.raises(ContextLimitError):
        client.generate([{"role": "user", "content": "x " * 60}], ModelSettings(model="gemma-4-e2b"))
    assert fake.calls == []
    client.generate([{"role": "user", "content": "x " * 40}], ModelSettings(model="gemma-4-e2b", max_tokens=1024))
    assert fake.calls[-1]["max_tokens"] == 50 - 41  # LM Studio lets a reply run to the end of the context


def test_json_schema_reaches_the_engine(stack):
    client, fake = stack
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    client.generate([{"role": "user", "content": "hi"}], ModelSettings(
        model="gemma-4-e2b", response_format={"type": "json_schema", "json_schema": {"name": "t", "schema": schema}}))
    assert fake.calls[-1]["json_schema"] == '{"type": "object", "properties": {"a": {"type": "string"}}}'


def test_request_settings_override_defaults_and_errors_are_reported():
    fake = FakeEngine(context=50)

    def broken(tokens, **kw):
        raise RuntimeError("kernel failed")
        yield  # pragma: no cover

    with MlxServer(fake.engine, "w", port=0) as srv:
        status, _ = srv.chat({"model": "w", "messages": [{"role": "user", "content": "a"}], "repeat_penalty": 1.0,
                              "top_k": 64})
        assert status == 200 and fake.calls[-1]["repetition_penalty"] == 1.0 and fake.calls[-1]["top_k"] == 64
        assert srv.chat({"model": "other", "messages": []})[0] == 404
        assert srv.chat({"model": "w", "messages": [], "stream": True})[0] == 400
        fake.engine.generate = broken
        status, payload = srv.chat({"model": "w", "messages": [{"role": "user", "content": "a"}]})
        assert status == 500 and "kernel failed" in payload["error"]
    with pytest.raises(ValueError):
        MlxServer(fake.engine, "w", host="0.0.0.0", port=0)
