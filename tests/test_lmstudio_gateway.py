"""The LM Studio-compatible gateway in front of vLLM, driven by the teammates'
own client (llm/client.py) and check_models, against a fake vLLM server that
answers as vLLM does. Skipped unless their repository is available."""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEAM_REPO = Path(os.environ.get("MADOC_TEAM_REPO", ROOT / "work" / "team"))
if sys.version_info < (3, 12) or not (TEAM_REPO / "llm" / "client.py").is_file():
    pytest.skip("teammates' repository or Python >= 3.12 not available", allow_module_level=True)
if str(TEAM_REPO) not in sys.path:
    sys.path.insert(0, str(TEAM_REPO))

from llm.client import ContextLimitError, ModelClient, ModelError, ModelSettings  # noqa: E402
from llm.models import ModelProfile, check_models  # noqa: E402

from madoc_agents.lmstudio_gateway import Backend, Gateway, parse_model  # noqa: E402


class FakeVLLM:
    """One model, as `vllm serve --served-model-name NAME --max-model-len N` answers.
    Prompt tokens are characters / 4."""

    def __init__(self, name: str, max_len: int, *, report_len: bool = True) -> None:
        self.name, self.max_len, self.requests = name, max_len, []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _send(self, status: int, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                card = {"id": fake.name, "object": "model"}
                if report_len:
                    card["max_model_len"] = fake.max_len
                self._send(200, {"object": "list", "data": [card]})

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                prompt = sum(len(m["content"]) for m in body["messages"]) // 4
                completion = body.get("max_tokens", 16)
                if prompt + completion > fake.max_len:
                    self._send(400, {"object": "error", "type": "BadRequestError", "code": 400, "message": (
                        f"This model's maximum context length is {fake.max_len} tokens. However, you requested "
                        f"{prompt + completion} tokens ({prompt} in the messages, {completion} in the completion). "
                        "Please reduce the length of the messages or completion.")})
                    return
                text = "OK" if prompt < 20 else "Does the thing."
                self._send(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": prompt, "completion_tokens": 3}})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def stack():
    worker, writer = FakeVLLM("gemma-4-e4b", 131072), FakeVLLM("gemma-4-e2b", 2000)
    gw = Gateway([Backend("gemma-4-e4b", worker.url, 131072), Backend("gemma-4-e2b", writer.url, 2000)], port=0)
    with gw:
        yield gw, worker, writer
    worker.stop()
    writer.stop()


def _profile(identifier: str, ctx: int) -> ModelProfile:
    return ModelProfile(identifier=identifier, model_key=identifier, folder=Path("."), context_length=ctx,
                        parallel=1, peak_gib_per_1k_tokens=0.1, weights_gib=1.0)


def test_their_check_models_passes_and_thinking_is_turned_off(stack):
    gw, worker, writer = stack
    client = ModelClient(gw.base_url)
    assert check_models(client, [_profile("gemma-4-e4b", 131072), _profile("gemma-4-e2b", 2000)], probe=True) == []
    sent = worker.requests[-1]
    assert "reasoning_effort" not in sent and sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert client.get_model_details("gemma-4-e2b")["compatibility_type"] == "vllm"


def test_check_models_reports_wrong_context_and_missing_model(stack):
    gw, worker, writer = stack
    problems = check_models(ModelClient(gw.base_url), [_profile("gemma-4-e2b", 131072), _profile("qwen3.5-4b", 9)])
    assert any("2000 tokens" in p and "131072" in p for p in problems)
    assert any("qwen3.5-4b is not loaded" in p for p in problems)


def test_prompt_that_does_not_fit_is_their_context_limit(stack):
    gw, _, writer = stack
    with pytest.raises(ContextLimitError):
        ModelClient(gw.base_url).generate([{"role": "user", "content": "x" * 4 * 2500}],
                                          ModelSettings(model="gemma-4-e2b", max_tokens=100))


def test_reply_that_would_overflow_gets_the_room_left_as_in_lm_studio(stack):
    gw, _, writer = stack
    r = ModelClient(gw.base_url).generate([{"role": "user", "content": "x" * 4 * 1500}],
                                          ModelSettings(model="gemma-4-e2b", max_tokens=1024))
    assert r.text == "Does the thing." and [q["max_tokens"] for q in writer.requests] == [1024, 500]


def test_backend_down_is_not_loaded_and_a_model_error(stack):
    gw, worker, _ = stack
    worker.stop()
    gw._status.clear()
    client = ModelClient(gw.base_url)
    assert check_models(client, [_profile("gemma-4-e4b", 131072)])
    with pytest.raises(ModelError):
        client.generate([{"role": "user", "content": "hi"}], ModelSettings(model="gemma-4-e4b"))


def test_model_specs_and_local_only():
    b = parse_model("gemma-4-e2b=http://127.0.0.1:8002/v1@131072,arch=gemma4")
    assert (b.identifier, b.url, b.context_length, b.arch) == ("gemma-4-e2b", "http://127.0.0.1:8002/v1", 131072, "gemma4")
    with pytest.raises(ValueError):
        parse_model("x=http://example.com/v1@10")
    with pytest.raises(ValueError):
        Gateway([], host="0.0.0.0", port=0)
