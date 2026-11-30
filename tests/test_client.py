import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm.client import ModelClient, ModelError, ModelSettings, ModelUnavailableError

SETTINGS = ModelSettings(model="test-model")
MESSAGES = [{"role": "user", "content": "Hello é"}]
REPLY = {
    "choices": [{"message": {"content": "Hi."}, "finish_reason": "stop"}],
    "usage": {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "completion_tokens_details": {"reasoning_tokens": 1},
    },
}


@pytest.fixture
def server():
    """A local server that replies with `server.reply`, like LM Studio would."""

    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            length = int(self.headers.get("Content-Length") or 0)
            self.server.requests.append((self.path, self.rfile.read(length)))
            status, body = self.server.reply
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = respond

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    server.url = f"http://127.0.0.1:{server.server_port}/v1"
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield server
    server.shutdown()
    thread.join()
    server.server_close()


def test_generate(server, monkeypatch):
    # Proxy settings must be ignored.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    server.reply = (200, json.dumps(REPLY).encode())

    response = ModelClient(server.url).generate(MESSAGES, SETTINGS)
    [(path, body)] = server.requests

    assert path == "/v1/chat/completions"
    assert json.loads(body) == {
        "model": "test-model",
        "temperature": 0,
        "seed": 0,
        "max_tokens": 1024,
        "reasoning_effort": "none",
        "messages": MESSAGES,
    }
    assert (response.text, response.finish_reason) == ("Hi.", "stop")
    assert (response.input_tokens, response.output_tokens) == (5, 2)
    assert response.reasoning_tokens == 1
    assert response.seconds > 0


def test_empty_content_and_missing_details_are_allowed(server):
    reply = {
        "choices": [{"message": {"content": None}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 0},
    }
    server.reply = (200, json.dumps(reply).encode())

    response = ModelClient(server.url).generate(MESSAGES, SETTINGS)

    assert (response.text, response.reasoning_tokens) == ("", 0)


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (500, b"model crashed", "error 500: model crashed"),
        (200, b'{"error": "too long"}', "too long"),
        (200, b"not JSON", "not valid JSON"),
        (200, b'{"choices": []}', "unexpected response"),
        (200, b"[]", "LM Studio error"),
    ],
)
def test_bad_responses_are_errors(server, status, body, message):
    server.reply = (status, body)

    with pytest.raises(ModelError, match=message):
        ModelClient(server.url).generate(MESSAGES, SETTINGS)


def test_model_must_already_be_loaded(server):
    models = [
        {"id": "test-model", "state": "loaded", "quantization": "4bit", "other": 1},
        {"id": "downloaded", "state": "not-loaded"},
    ]
    server.reply = (200, json.dumps({"data": models}).encode())
    client = ModelClient(server.url)

    details = client.get_model_details("test-model")
    assert (details["id"], details["quantization"]) == ("test-model", "4bit")
    assert "other" not in details
    assert server.requests[0][0] == "/api/v0/models"
    for model in ("downloaded", "missing"):
        with pytest.raises(ModelUnavailableError, match="has loaded: test-model"):
            client.get_model_details(model)


def test_server_that_is_not_running_is_an_error():
    with pytest.raises(ModelUnavailableError, match="cannot reach"):
        ModelClient("http://127.0.0.1:1/v1").generate(MESSAGES, SETTINGS)


@pytest.mark.parametrize(
    "url",
    ["https://api.example.com/v1", "http://127.0.0.1.example.com", "127.0.0.1:1234"],
)
def test_only_this_computer_can_be_used(url):
    with pytest.raises(ValueError, match="not on this computer"):
        ModelClient(url)
