"""Send one agent's request, within the memory budget, and record it.

Every request is recorded as an AgentCall, whether it worked or not. Records
are added to a list that belongs to one task. The thread that schedules tasks
saves them, because a database connection cannot be shared between threads.
"""

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from llm.client import (
    ContextLimitError,
    ModelClient,
    ModelError,
    ModelResponse,
    ModelSettings,
    ModelUnavailableError,
)
from llm.models import PROFILES, ModelProfile, Role, count_message_tokens
from orchestrator.budget import MemoryBudget, request_cost_gib
from storage.database import AgentCall


def hash_messages(messages: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(messages).encode()).hexdigest()


class AgentCaller:
    """Shared by all of a run's threads."""

    def __init__(
        self,
        client: ModelClient,
        budget: MemoryBudget,
        profiles: dict[Role, ModelProfile] = PROFILES,
    ) -> None:
        self.client = client
        self.budget = budget
        self.profiles = profiles

    def call(
        self,
        log: list[AgentCall],
        role: Role,
        task_id: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        """Send the request and add a record of it to `log`.

        Raises ContextLimitError, without sending anything, if the input cannot
        fit in the model's context. Shortens `max_tokens` if the input fits but
        the full output would not. Other model errors are raised after they are
        recorded, except ModelUnavailableError, which stops the whole run.
        """
        profile = self.profiles[role]
        input_tokens = count_message_tokens(profile, messages)
        attempt = 1 + sum(1 for item in log if item.task_id == task_id and item.role == role)
        started_at = datetime.now(UTC).isoformat(timespec="seconds")
        record = dict(
            task_id=task_id,
            role=str(role),
            model=profile.identifier,
            attempt=attempt,
            input_hash=hash_messages(messages),
            started_at=started_at,
        )
        room = profile.context_length - input_tokens
        if room <= 0:
            error = ContextLimitError(
                f"about {input_tokens} input tokens do not fit in the "
                f"{profile.context_length}-token context of {profile.identifier}"
            )
            log.append(AgentCall(**record, waited_seconds=0.0, error=str(error)))
            raise error

        settings = ModelSettings(
            model=profile.identifier,
            max_tokens=min(max_tokens, room),
            response_format=response_format,
            tools=tools,
        )
        cost = request_cost_gib(profile, input_tokens, settings.max_tokens)
        with self.budget.reserve(cost) as waited:
            try:
                response = self.client.generate(messages, settings)
            except ModelUnavailableError:
                raise
            except ModelError as error:
                log.append(AgentCall(**record, waited_seconds=waited, error=str(error)))
                raise
        log.append(
            AgentCall(
                **record,
                waited_seconds=waited,
                response=_recorded(response),
                finish_reason=response.finish_reason,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                reasoning_tokens=response.reasoning_tokens,
                seconds=response.seconds,
            )
        )
        return response


def _recorded(response: ModelResponse) -> str:
    """The reply's text, with any tool calls it made."""
    if not response.tool_calls:
        return response.text
    return json.dumps(
        {
            "content": response.text,
            "tool_calls": [
                {"name": item.name, "arguments": item.arguments}
                for item in response.tool_calls
            ],
        }
    )
