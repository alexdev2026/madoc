"""Send requests to a model that runs locally in LM Studio.

Nothing is sent to another computer. Only addresses on this one are accepted.
"""

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

DEFAULT_URL = "http://127.0.0.1:1234/v1"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
MODEL_DETAILS = (
    "id",
    "publisher",
    "arch",
    "compatibility_type",
    "quantization",
    "loaded_context_length",
)


class ModelError(Exception):
    """The model did not return a response."""


class ModelUnavailableError(ModelError):
    """LM Studio is not running, or the model is not loaded."""


@dataclass(frozen=True)
class ModelSettings:
    """Everything that is sent with a request, apart from the messages."""

    model: str  # The identifier that the model was loaded with.
    temperature: float = 0.0
    # This makes results more alike, but they can still differ between runs.
    seed: int = 0
    max_tokens: int = 1024
    # Without this, some models think first. That is much slower, and uses up
    # the context.
    reasoning_effort: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelResponse:
    text: str
    # "stop" if the model finished, or "length" if it reached max_tokens.
    finish_reason: str
    input_tokens: int
    output_tokens: int  # Includes reasoning tokens.
    reasoning_tokens: int
    seconds: float


class ModelClient:
    """A client that can be shared between threads."""

    def __init__(self, url: str = DEFAULT_URL, timeout: float = 600) -> None:
        if urlsplit(url).hostname not in LOCAL_HOSTS:
            raise ValueError(f"{url} is not on this computer")
        self._url = url.rstrip("/")
        self._timeout = timeout
        # Ignore proxy settings, which could send requests to another computer.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get_model_details(self, model: str) -> dict[str, Any]:
        """Return the details of a loaded model that can affect its results.

        A model that is not loaded is an error. Otherwise, LM Studio could load
        it by itself with different settings.
        """
        # Only LM Studio's own API shows which models are loaded.
        data = self._request("/models", base=self._url.removesuffix("/v1") + "/api/v0")
        models = {item["id"]: item for item in data.get("data", [])}
        loaded = [name for name, item in models.items() if item["state"] == "loaded"]
        if model not in loaded:
            raise ModelUnavailableError(
                f"{model} is not loaded in LM Studio, which has loaded: "
                f"{', '.join(loaded) or 'no models'}"
            )
        return {key: models[model].get(key) for key in MODEL_DETAILS}

    def generate(
        self, messages: list[dict[str, str]], settings: ModelSettings
    ) -> ModelResponse:
        start = time.monotonic()
        data = self._request(
            "/chat/completions", {**settings.to_dict(), "messages": messages}
        )
        seconds = time.monotonic() - start
        try:
            choice = data["choices"][0]
            usage = data["usage"]
            details = usage.get("completion_tokens_details") or {}
            return ModelResponse(
                text=choice["message"]["content"] or "",
                finish_reason=choice["finish_reason"],
                input_tokens=usage["prompt_tokens"],
                output_tokens=usage["completion_tokens"],
                reasoning_tokens=details.get("reasoning_tokens") or 0,
                seconds=seconds,
            )
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise ModelError(f"unexpected response: {str(data)[:500]}") from error

    def _request(
        self,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        base: str | None = None,
    ) -> dict[str, Any]:
        request = urllib.request.Request(
            (base or self._url) + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            message = error.read().decode(errors="replace")[:500]
            raise ModelError(f"LM Studio error {error.code}: {message}") from error
        except TimeoutError as error:
            raise ModelError(f"no response after {self._timeout} seconds") from error
        except (OSError, http.client.HTTPException) as error:
            raise ModelUnavailableError(f"cannot reach LM Studio: {error}") from error
        except ValueError as error:
            raise ModelError(f"the response is not valid JSON: {error}") from error
        # LM Studio can report an error without an HTTP error code.
        if not isinstance(data, dict) or "error" in data:
            raise ModelError(f"LM Studio error: {str(data)[:500]}")
        return data
