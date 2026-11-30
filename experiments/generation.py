"""Generate docstrings with a local model and save every result."""

import hashlib
import json
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from llm.client import (
    ModelClient,
    ModelError,
    ModelSettings,
    ModelUnavailableError,
)
from storage.database import Database, GeneratedDocstring
from writer.response import ResponseError, extract_docstring

# LM Studio must be set to run at least this many requests at once.
PARALLEL_REQUESTS = 4


@dataclass(frozen=True)
class Request:
    component_id: str
    messages: list[dict[str, str]]

    @property
    def input_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.messages).encode()).hexdigest()


def generate_docstrings(
    database: Database,
    run_id: str,
    requests: Iterable[Request],
    client: ModelClient,
    settings: ModelSettings,
    on_progress: Callable[[int, int], None] = lambda done, total: None,
) -> None:
    """Generate and save the docstrings that a run does not have yet.

    This can be stopped and started again at any time. If the model replied, its
    result is final, even if it is not a usable docstring. Trying again until
    one is usable would make the model look better than it is.
    """
    saved = database.get_docstrings(run_id)
    remaining = [
        request
        for request in requests
        if not _is_finished(saved.get(request.component_id), request)
    ]
    if remaining:
        client.get_model_details(settings.model)

    executor = ThreadPoolExecutor(PARALLEL_REQUESTS)
    try:
        futures = [
            executor.submit(_generate, request, client, settings)
            for request in remaining
        ]
        for done, future in enumerate(as_completed(futures), start=1):
            # This raises an error if LM Studio has stopped. The other results
            # would all be errors, so do not continue.
            database.save_docstring(run_id, future.result())
            on_progress(done, len(remaining))
    finally:
        executor.shutdown(cancel_futures=True)


def _is_finished(saved: GeneratedDocstring | None, request: Request) -> bool:
    return (
        saved is not None
        and saved.response is not None
        and saved.input_hash == request.input_hash
    )


def _generate(
    request: Request, client: ModelClient, settings: ModelSettings
) -> GeneratedDocstring:
    try:
        response = client.generate(request.messages, settings)
    except ModelUnavailableError:
        raise
    except ModelError as error:
        return GeneratedDocstring(
            request.component_id, request.input_hash, None, error=str(error)
        )

    docstring = error_message = None
    if response.finish_reason != "stop":
        # It may have been cut off in the middle, so it is not used.
        error_message = f"the response did not finish: {response.finish_reason}"
    else:
        try:
            docstring = extract_docstring(response.text)
        except ResponseError as error:
            error_message = str(error)
    return GeneratedDocstring(
        component_id=request.component_id,
        input_hash=request.input_hash,
        docstring=docstring,
        error=error_message,
        response=response.text,
        finish_reason=response.finish_reason,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        reasoning_tokens=response.reasoning_tokens,
        seconds=response.seconds,
    )
