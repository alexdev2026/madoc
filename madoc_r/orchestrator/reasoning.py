"""MADoc-R: the orchestrator's choices are made by an LLM (Qwen3.5-4B).

Qwen sees a compact view of the run: the worker tasks that are ready, how many
other tasks wait for each, how long the chain behind each is, and the options
it has. It replies in JSON that follows a schema built for that one choice, so
it can only name tasks and part sizes that were offered. A validator checks
the rest. An invalid reply is sent back once with the problems; if the second
reply is also invalid, the fixed rule (orchestrator/policy.py) decides.

Every choice is saved as a Decision, with what was offered, what was chosen,
and whether the model or the fallback chose it.
"""

import json
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import Any

from agents.calls import AgentCaller
from llm.client import ModelError
from llm.models import Role
from orchestrator.policy import (
    DEFAULT_PART_SIZE,
    FailureChoice,
    FailureView,
    RETRY_PART_SIZE,
    ScheduleChoice,
    ScheduleView,
    fixed_failure,
    fixed_schedule,
)
from storage.database import AgentCall, Decision

# Ready tasks shown at once. If more are ready, those that the most other tasks
# wait for are shown.
MAX_OPTIONS = 30
OUTPUT_TOKENS = 600
TASK_ID = "orchestrator"

SYSTEM_PROMPT = """\
You are the orchestrator of MADoc, a system that writes docstrings for a Python \
repository with small local models.

Worker tasks explain source files. A worker task can only start after the \
tasks for the files it depends on are finished, so finishing a task can let \
other tasks start. Writer tasks write one docstring each, as soon as the files \
they use are explained. Workers share one GPU, and only a few run at once.

Your goal is to finish the whole run as early as possible, while keeping the \
explanations complete.

Choosing worker tasks:
- A task with a long chain after it is on the critical path: every task in the \
chain must run one after another once it is done. Start these early.
- Prefer tasks that many worker and writer tasks are waiting for.
- A large task (many tokens) takes long. Starting it late can leave it running \
alone at the end.
- A task that nothing waits for can wait.

Choosing a part size for a large file: the worker explains a file in parts. \
12 components per part needs fewer requests. 8 per part gives each reply less \
to write, so fewer components are left out, but takes more requests. Use 8 \
when the file's components are long (many tokens per component), and 12 \
otherwise.

Components left out by a worker: they were already asked about twice. You can \
ask once more, a few at a time, which delays the tasks that wait for the file, \
or accept the explanation without them. Retry when writers use the missing \
components, or when many tasks will read the file's explanation. Accept when \
nothing uses them.

Reply only with JSON that follows the given schema. Write "reason" first, in \
one short sentence."""


class ReasoningPolicy:
    name = "reasoning"

    def __init__(self, caller: AgentCaller) -> None:
        self.caller = caller
        self.calls = 0

    # Choosing worker tasks

    def schedule(
        self, view: ScheduleView, log: list[AgentCall]
    ) -> tuple[ScheduleChoice, Decision]:
        options = _shown(view)
        message = describe_schedule(view, options)
        schema = schedule_schema(view, options)
        offered = {
            "free_slots": view.free_slots,
            "to_start": view.to_start,
            "options": [asdict(item) for item in view.options],
            "shown": [item.task_id for item in options],
        }

        def parse(reply: dict[str, Any]) -> ScheduleChoice:
            return parse_schedule(view, options, reply)

        return self._decide(
            "schedule", message, schema, parse, lambda: fixed_schedule(view), offered, log
        )

    # Components left out

    def failure(
        self, view: FailureView, log: list[AgentCall]
    ) -> tuple[FailureChoice, Decision]:
        message = describe_failure(view)
        schema = _schema(
            "failure_choice",
            {"reason": {"type": "string"}, "action": {"type": "string", "enum": ["retry", "accept"]}},
        )

        def parse(reply: dict[str, Any]) -> FailureChoice:
            if reply.get("action") not in ("retry", "accept"):
                raise ValueError('"action" must be "retry" or "accept"')
            return FailureChoice(retry=reply["action"] == "retry")

        return self._decide(
            "failure", message, schema, parse, lambda: fixed_failure(view), asdict(view), log
        )

    def _decide[T](
        self,
        kind: str,
        message: str,
        schema: dict[str, Any],
        parse: Callable[[dict[str, Any]], T],
        fallback: Callable[[], T],
        offered: dict[str, Any],
        log: list[AgentCall],
    ) -> tuple[T, Decision]:
        started_at = datetime.now(UTC).isoformat(timespec="seconds")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ]
        rejected: list[str] = []
        for attempt in range(2):
            self.calls += 1
            try:
                response = self.caller.call(
                    log,
                    Role.ORCHESTRATOR,
                    f"{TASK_ID}:{kind}",
                    messages,
                    max_tokens=OUTPUT_TOKENS,
                    response_format=schema,
                )
            except ModelError as error:
                rejected.append(f"model error: {error}")
                break
            try:
                if response.finish_reason == "length":
                    raise ValueError("the reply was cut off")
                reply = json.loads(response.text)
                if not isinstance(reply, dict):
                    raise ValueError("the reply is not a JSON object")
                choice = parse(reply)
            except (ValueError, TypeError, KeyError) as error:
                rejected.append(str(error))
                messages = [
                    *messages,
                    {"role": "assistant", "content": response.text},
                    {
                        "role": "user",
                        "content": f"That reply cannot be used: {error}. Reply again "
                        "with a valid choice.",
                    },
                ]
                continue
            source = "model" if attempt == 0 else "model_retry"
            return choice, Decision(
                kind=kind,
                offered=offered,
                chosen={**_chosen(choice), "reason": str(reply.get("reason", ""))},
                source=source,
                started_at=started_at,
                rejected=rejected or None,
            )
        choice = fallback()
        return choice, Decision(
            kind=kind,
            offered=offered,
            chosen=_chosen(choice),
            source="fallback",
            started_at=started_at,
            rejected=rejected,
        )


def _shown(view: ScheduleView) -> list:
    """The options to show, in graph order."""
    options = list(view.options)
    if len(options) > MAX_OPTIONS:
        options = sorted(
            options,
            key=lambda item: (-item.chain, -(item.waiting_workers + item.waiting_writers)),
        )[:MAX_OPTIONS]
    return sorted(options, key=lambda item: int(item.task_id[1:]))


def describe_schedule(view: ScheduleView, options: list) -> str:
    lines = [
        f"Progress: {view.finished_workers} of {view.total_workers} worker tasks "
        f"finished, {len(view.running_workers)} running. {view.finished_writers} of "
        f"{view.total_writers} writer tasks finished, {view.running_writers} "
        f"running, {view.ready_writers} ready.",
    ]
    if view.running_workers:
        lines.append("")
        lines.append("Running worker tasks:")
        lines.extend(_option_line(item, with_sizes=False) for item in view.running_workers)
    lines.append("")
    lines.append(f"Ready worker tasks ({len(view.options)}):")
    lines.extend(_option_line(item, with_sizes=True) for item in options)
    hidden = len(view.options) - len(options)
    if hidden:
        lines.append(f"({hidden} more ready tasks with shorter chains are not shown.)")
    lines.append("")
    lines.append(
        f"{view.free_slots} worker slot{'s are' if view.free_slots != 1 else ' is'} "
        f"free. Choose exactly {view.to_start} of the ready tasks to start now, most "
        "important first, with a part size for each. Tasks without a part-size "
        f"choice use {DEFAULT_PART_SIZE}."
    )
    return "\n".join(lines)


def _option_line(item, *, with_sizes: bool) -> str:
    files = ", ".join(item.paths)
    tokens_each = item.tokens // max(item.components, 1)
    line = (
        f"- {item.task_id}: {files} | {item.components} components, "
        f"{item.tokens:,} tokens ({tokens_each} per component) | waiting for it: "
        f"{item.waiting_workers} worker tasks, {item.waiting_writers} writer tasks | "
        f"chain after it: {item.chain}"
    )
    if with_sizes:
        sizes = " or ".join(str(size) for size in item.part_sizes)
        line += f" | part size: {sizes}" if sizes else " | no part-size choice"
    return line


def describe_failure(view: FailureView) -> str:
    names = ", ".join(f"`{name}`" for name in view.missing)
    errors = "; ".join(view.errors) or "none"
    return (
        f"The worker for {view.path} explained {view.components - len(view.missing)} "
        f"of its {view.components} components. Still missing after two tries: {names}.\n"
        f"Errors: {errors}\n"
        f"Writer tasks that use a missing component: {view.writers_using_missing}.\n"
        f"Tasks waiting for this file: {view.waiting_workers} worker tasks and "
        f"{view.waiting_writers} writer tasks.\n\n"
        f'Choose "retry" to ask once more for the missing components, '
        f'{RETRY_PART_SIZE} at a time, or "accept" to keep the explanation without them.'
    )


def schedule_schema(view: ScheduleView, options: list) -> dict[str, Any]:
    sizes = sorted({size for item in options for size in item.part_sizes} | {DEFAULT_PART_SIZE})
    start = {
        "type": "object",
        "properties": {
            "task": {"type": "string", "enum": [item.task_id for item in options]},
            "part_size": {"type": "integer", "enum": sizes},
        },
        "required": ["task", "part_size"],
        "additionalProperties": False,
    }
    count = min(view.to_start, len(options))
    return _schema(
        "schedule_choice",
        {
            "reason": {"type": "string"},
            "start": {"type": "array", "items": start, "minItems": count, "maxItems": count},
        },
    )


def parse_schedule(view: ScheduleView, options: list, reply: dict[str, Any]) -> ScheduleChoice:
    """Check a reply against every rule, and turn it into a choice."""
    shown = {item.task_id: item for item in options}
    starts = reply.get("start")
    if not isinstance(starts, list):
        raise ValueError('"start" must be a list')
    count = min(view.to_start, len(options))
    if len(starts) != count:
        raise ValueError(f"choose exactly {count} tasks, not {len(starts)}")
    chosen: list[tuple[str, int]] = []
    for item in starts:
        if not isinstance(item, dict):
            raise ValueError('each item of "start" must be an object')
        task_id, size = item.get("task"), item.get("part_size")
        if task_id not in shown:
            raise ValueError(f"{task_id} is not one of the ready tasks")
        if task_id in (other for other, _ in chosen):
            raise ValueError(f"{task_id} was chosen twice")
        allowed = shown[task_id].part_sizes or (DEFAULT_PART_SIZE,)
        if size not in allowed:
            if not shown[task_id].part_sizes:
                size = DEFAULT_PART_SIZE  # No choice for this task, so no harm.
            else:
                raise ValueError(f"part size {size} is not allowed for {task_id}")
        chosen.append((task_id, size))
    # If more slots are free than tasks are shown, fill the rest by the rule.
    if len(chosen) < view.to_start:
        taken = {task_id for task_id, _ in chosen}
        rest = [item for item in view.options if item.task_id not in taken]
        filler = fixed_schedule(
            replace(view, options=tuple(rest), free_slots=view.to_start - len(chosen))
        )
        chosen.extend(filler.starts)
    return ScheduleChoice(tuple(chosen))


def _chosen(choice) -> dict[str, Any]:
    if isinstance(choice, ScheduleChoice):
        return {"start": [list(item) for item in choice.starts]}
    return {"action": "retry" if choice.retry else "accept"}


def _schema(name: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }
