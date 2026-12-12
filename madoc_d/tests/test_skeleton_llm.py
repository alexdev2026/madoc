"""The skeleton OpenAI-compatible client against the mock server."""

from __future__ import annotations

import pytest

from madoc.contracts.agents import ContextOverflowError, FatalAgentError, InvalidOutputError, TransientAgentError
from madoc.skeletons.llm import ChatClient
from madoc.testing.mock_llm import MockLLMServer, instance_of

MSG = [{"role": "user", "content": "hello"}]


def test_plain_and_structured_chat():
    with MockLLMServer(reply_text="Hi.") as llm:
        c = ChatClient(base_url=llm.base_url, model="m", seed=7)
        r = c.chat(MSG, max_tokens=10)
        assert r.text == "Hi." and r.usage.llm_calls == 1 and r.usage.input_tokens == 1
        schema = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "array",
                  "items": {"enum": ["x", "y"]}, "minItems": 1}}, "required": ["a", "b"]}
        value, _ = c.chat_json(MSG, max_tokens=50, json_schema=schema)
        assert value == {"a": "mock a", "b": ["x"]}
        sent = llm.requests[-1]
        assert sent["response_format"]["json_schema"]["schema"] == schema and sent["seed"] == 7
        assert c.total_usage.llm_calls == 2


@pytest.mark.parametrize("fault,error", [
    ({"status": 500}, TransientAgentError),
    ({"status": 429}, TransientAgentError),
    ({"status": 400, "error": "This model's maximum context length is 4096 tokens"}, ContextOverflowError),
    ({"status": 404, "error": "model not found"}, FatalAgentError),
    ({"content": "not json"}, InvalidOutputError),
    ({"content": '{"a": ', "finish_reason": "length"}, InvalidOutputError),
])
def test_errors_are_typed(fault, error):
    with MockLLMServer(faults=[fault]) as llm:
        with pytest.raises(error):
            ChatClient(base_url=llm.base_url).chat_json(MSG, max_tokens=5, json_schema={"type": "object"})


def test_timeout_and_refused_connection_are_transient():
    with MockLLMServer(faults=[{"delay_s": 1.0}]) as llm:
        with pytest.raises(TransientAgentError):
            ChatClient(base_url=llm.base_url, timeout_s=0.2).chat(MSG, max_tokens=5)
        url = llm.base_url
    with pytest.raises(TransientAgentError):
        ChatClient(base_url=url, timeout_s=1).chat(MSG, max_tokens=5)  # server stopped


def test_context_window_emulation():
    with MockLLMServer(context_chars=10) as llm:
        with pytest.raises(ContextOverflowError):
            ChatClient(base_url=llm.base_url).chat([{"role": "user", "content": "x" * 11}], max_tokens=5)


def test_fenced_json_is_accepted():
    with MockLLMServer(faults=[{"content": '```json\n{"a": 1}\n```'}]) as llm:
        assert ChatClient(base_url=llm.base_url).chat_json(MSG, max_tokens=5, json_schema={})[0] == {"a": 1}


def test_instance_of():
    assert instance_of({"type": ["string", "null"]}, "x") == "mock x"
    assert instance_of({"type": "array", "items": {"type": "integer"}, "minItems": 2}) == [0, 0]
