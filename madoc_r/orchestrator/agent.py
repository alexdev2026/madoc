"""MADoc-R as an agent: Qwen runs the whole job through tools, woken up by events.

There are four parts:

- RunState (code) knows what is finished, running, ready and failed, and keeps
  every hard rule. It decides nothing.
- An Executor runs worker and writer tasks and reports events when they finish
  (real models, or orchestrator/simulation.py for checks and tests).
- The agent (Qwen) is woken up when something happens that it can act on. Each
  wake-up is a fresh, short conversation: it looks at the state with tools,
  starts tasks and decides problems with tools, then calls `wait`.
- The guardian (code) checks every wake-up after the agent is done. If the
  agent left something undone that would slow down or stall the run, it is
  reminded once, and then the guardian does it by the fixed rule. Every
  correction is recorded.

What holds whatever the model does:

1. No rule can be broken. Every tool checks its arguments. A call that is
   wrong changes nothing and returns the reason.
2. The run always moves on. After each wake-up, every free slot that has a
   ready task is filled, and every problem is decided.
3. The run ends only when every worker and writer task is finished. A worker
   that fails is run again, and a writer without a usable docstring is written
   again, up to a limit.
4. A model error, a timeout or an unusable reply only costs time: the guardian
   handles that wake-up.
"""

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from agents.calls import AgentCaller
from agents.context import file_path
from llm.client import ModelError, ModelUnavailableError
from llm.models import Role
from orchestrator.policy import DEFAULT_PART_SIZE, PART_SIZES
from orchestrator.tasks import Plan
from storage.database import AgentCall

MAX_TURNS = 8  # Model replies in one wake-up before the guardian reminds it.
MAX_TURNS_AFTER_REMINDER = 3
MAX_WORKER_ATTEMPTS = 3  # Then the file is finished without a record.
MAX_WRITER_ATTEMPTS = 3  # Then the component is left without a docstring.
OUTPUT_TOKENS = 400
LIST_LIMIT = 10
TASK_ID = "orchestrator:wake"


class OrchestratorError(Exception):
    """The run cannot go on. This means a bug, not a model mistake."""


# Events, reported by the executor


@dataclass(frozen=True)
class WorkerDone:
    task_id: str
    # Component names still without a record, by file. Empty if all are explained.
    missing: dict[str, tuple[str, ...]] = field(default_factory=dict)
    error: str | None = None  # The task failed and produced no records.


@dataclass(frozen=True)
class RetryDone:
    file_id: str
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class WriterDone:
    task_id: str
    usable: bool
    error: str | None = None


type Event = WorkerDone | RetryDone | WriterDone


class Executor(Protocol):
    def start_worker(self, task_id: str, part_size: int) -> None: ...
    def start_retry(self, file_id: str) -> None: ...
    def start_writer(self, task_id: str) -> None: ...

    def next_events(self) -> list[Event]:
        """Wait until at least one task finishes, and return every finished one."""
        ...

    def elapsed(self, seconds: float) -> None:
        """The orchestrator spent this long deciding. Only a simulation needs it."""
        ...

    def file_final(self, file_id: str) -> None:
        """A file's records will not change any more, so they can be saved and
        given to the tasks that use them."""
        ...


# The state of the run


@dataclass
class Problem:
    """A file whose worker left components without a record, after two tries."""

    problem_id: str
    file_id: str
    task_id: str
    missing: tuple[str, ...]


class RunState:
    def __init__(
        self,
        plan: Plan,
        worker_slots: int,
        writer_slots: int,
        on_final: Callable[[str], None] = lambda file_id: None,
    ) -> None:
        self.plan = plan
        self.on_final = on_final
        self.worker_slots = worker_slots
        self.writer_slots = writer_slots
        self.final_files: set[str] = set()
        self.finished_workers: set[str] = set()
        self.running_workers: dict[str, int] = {}  # Task ID: part size.
        self.worker_attempts: Counter[str] = Counter()
        self.problems: dict[str, Problem] = {}
        self.problem_count = 0
        self.retry_queue: list[str] = []  # Files to ask again, decided already.
        self.retrying: set[str] = set()
        self.retried: set[str] = set()
        self.finished_writers: set[str] = set()
        self.running_writers: set[str] = set()
        self.writer_attempts: Counter[str] = Counter()
        self.writer_errors: dict[str, str] = {}
        # Outcomes that leave something out, for the report.
        self.files_without_record: set[str] = set()
        self.files_with_missing: dict[str, int] = {}
        self.writers_without_docstring: set[str] = set()

    def restore(self, final_files: set[str], finished_writers: set[str]) -> None:
        """Continue a run from what was saved."""
        self.final_files |= final_files & set(self.plan.task_of_file)
        for task_id, task in self.plan.workers.items():
            if all(file_id in self.final_files for file_id in task.group.file_ids):
                self.finished_workers.add(task_id)
        self.finished_writers |= finished_writers & set(self.plan.writers)

    # What can happen next

    def free_worker_slots(self) -> int:
        return self.worker_slots - len(self.running_workers) - len(self.retrying)

    def free_writer_slots(self) -> int:
        return self.writer_slots - len(self.running_writers)

    def ready_workers(self) -> list[str]:
        waiting_files = {item.file_id for item in self.problems.values()}
        waiting_files |= self.retrying | set(self.retry_queue)
        return [
            task_id
            for task_id, task in self.plan.workers.items()
            if task_id not in self.finished_workers
            and task_id not in self.running_workers
            and not any(file_id in waiting_files for file_id in task.group.file_ids)
            and not any(file_id in self.final_files for file_id in task.group.file_ids)
            and self.plan.prerequisites[task_id] <= self.finished_workers
        ]

    def ready_writers(self) -> list[str]:
        return [
            task_id
            for task_id, task in self.plan.writers.items()
            if task_id not in self.finished_writers
            and task_id not in self.running_writers
            and task.needs <= self.final_files
        ]

    def all_done(self) -> bool:
        return len(self.finished_workers) == len(self.plan.workers) and len(
            self.finished_writers
        ) == len(self.plan.writers)

    def anything_running(self) -> bool:
        return bool(self.running_workers or self.retrying or self.running_writers)

    def has_work_to_assign(self) -> bool:
        """Whether a wake-up could do anything."""
        return bool(
            self.problems
            or (self.free_worker_slots() > 0 and self.ready_workers())
            or (self.free_writer_slots() > 0 and self.ready_writers())
        )

    def part_sizes(self, task_id: str) -> tuple[int, ...]:
        """Empty if the part size makes no difference to this task."""
        task = self.plan.workers[task_id]
        return PART_SIZES if task.largest_file > min(PART_SIZES) else ()

    def waiting(self, task_id: str) -> tuple[int, int]:
        """Unfinished worker and writer tasks that wait for this worker task."""
        return (
            len(self.plan.waiting_workers[task_id] - self.finished_workers),
            len(self.plan.waiting_writers[task_id] - self.finished_writers),
        )

    def writers_using(self, file_id: str, missing: tuple[str, ...]) -> int:
        return sum(
            1
            for writer_id, writer in self.plan.writers.items()
            if writer_id not in self.finished_writers
            and any(
                item == used or item.startswith(used + ".")
                for used in writer.uses.get(file_id, ())
                for item in missing
            )
        )

    # Changes. Only the tools and the guardian call these, after checking.

    def start_worker(self, task_id: str, part_size: int) -> None:
        self.running_workers[task_id] = part_size
        self.worker_attempts[task_id] += 1

    def start_writer(self, task_id: str) -> None:
        self.running_writers.add(task_id)
        self.writer_attempts[task_id] += 1

    def start_retry(self, file_id: str) -> None:
        self.retry_queue.remove(file_id)
        self.retrying.add(file_id)
        self.retried.add(file_id)

    def decide(self, problem_id: str, retry: bool) -> None:
        problem = self.problems.pop(problem_id)
        if retry:
            self.retry_queue.append(problem.file_id)
        else:
            self._finish_file(problem.file_id, len(problem.missing))

    def apply(self, event: Event) -> str:
        """Record a finished task. Return a line that describes it."""
        if isinstance(event, WorkerDone):
            del self.running_workers[event.task_id]
            files = self.plan.workers[event.task_id].group.file_ids
            names = ", ".join(file_path(item) for item in files)
            if event.error is not None:
                attempts = self.worker_attempts[event.task_id]
                if attempts < MAX_WORKER_ATTEMPTS:
                    return (
                        f"Worker {event.task_id} ({names}) failed: {event.error}. "
                        f"It is ready again (attempt {attempts} of {MAX_WORKER_ATTEMPTS} "
                        "used)."
                    )
                for file_id in files:
                    self.files_without_record.add(file_id)
                    self._finish_file(file_id, 0)
                return (
                    f"Worker {event.task_id} ({names}) failed {attempts} times: "
                    f"{event.error}. Its files are finished without records."
                )
            lines = []
            for file_id in files:
                missing = event.missing.get(file_id, ())
                if missing and file_id not in self.retried:
                    self.problem_count += 1
                    problem_id = f"M{self.problem_count}"
                    self.problems[problem_id] = Problem(
                        problem_id, file_id, event.task_id, tuple(missing)
                    )
                    lines.append(
                        f"{file_path(file_id)} has {len(missing)} components without a "
                        f"record (problem {problem_id})"
                    )
                else:
                    self._finish_file(file_id, len(missing))
            return f"Worker {event.task_id} ({names}) finished" + (
                f"; {'; '.join(lines)}." if lines else "."
            )
        if isinstance(event, RetryDone):
            self.retrying.discard(event.file_id)
            self._finish_file(event.file_id, len(event.missing))
            left = f", {len(event.missing)} still missing" if event.missing else ""
            return f"The retry for {file_path(event.file_id)} finished{left}."
        self.running_writers.discard(event.task_id)
        if event.usable:
            self.finished_writers.add(event.task_id)
            self.writer_errors.pop(event.task_id, None)
            return f"Writer {event.task_id} finished."
        attempts = self.writer_attempts[event.task_id]
        self.writer_errors[event.task_id] = event.error or "no usable docstring"
        if attempts >= MAX_WRITER_ATTEMPTS:
            self.finished_writers.add(event.task_id)
            self.writers_without_docstring.add(event.task_id)
            return (
                f"Writer {event.task_id} failed {attempts} times ({event.error}). "
                "It is left without a docstring."
            )
        return (
            f"Writer {event.task_id} failed ({event.error}). It is ready again "
            f"(attempt {attempts} of {MAX_WRITER_ATTEMPTS} used)."
        )

    def _finish_file(self, file_id: str, missing: int) -> None:
        self.final_files.add(file_id)
        self.on_final(file_id)
        if missing:
            self.files_with_missing[file_id] = missing
        task_id = self.plan.task_of_file[file_id]
        files = self.plan.workers[task_id].group.file_ids
        if task_id not in self.running_workers and all(f in self.final_files for f in files):
            self.finished_workers.add(task_id)

    # Descriptions

    def status(self) -> str:
        lines = [
            f"Workers: {len(self.finished_workers)} of {len(self.plan.workers)} "
            f"finished, {len(self.running_workers) + len(self.retrying)} running, "
            f"{len(self.ready_workers())} ready. {self.free_worker_slots()} of "
            f"{self.worker_slots} worker slots free.",
            f"Writers: {len(self.finished_writers)} of {len(self.plan.writers)} "
            f"finished, {len(self.running_writers)} running, "
            f"{len(self.ready_writers())} ready. {self.free_writer_slots()} of "
            f"{self.writer_slots} writer slots free.",
        ]
        if self.problems:
            lines.append("Problems to decide with decide_missing:")
            lines.extend(self.describe_problem(item) for item in self.problems.values())
        if self.retry_queue:
            queued = ", ".join(file_path(item) for item in self.retry_queue)
            lines.append(f"Retries waiting for a worker slot: {queued}.")
        return "\n".join(lines)

    def describe_problem(self, problem: Problem) -> str:
        waiting_workers, waiting_writers = self.waiting(problem.task_id)
        names = ", ".join(f"`{item.rpartition('::')[2]}`" for item in problem.missing[:8])
        more = f" and {len(problem.missing) - 8} more" if len(problem.missing) > 8 else ""
        return (
            f"- {problem.problem_id}: {file_path(problem.file_id)} has "
            f"{len(problem.missing)} components without a record after two tries: "
            f"{names}{more}. Writers that use them: "
            f"{self.writers_using(problem.file_id, problem.missing)}. Waiting for the "
            f"file: {waiting_workers} worker and {waiting_writers} writer tasks."
        )

    def describe_worker(self, task_id: str) -> str:
        task = self.plan.workers[task_id]
        waiting_workers, waiting_writers = self.waiting(task_id)
        sizes = self.part_sizes(task_id)
        size_text = f"part size 12 or 8" if sizes else "no part-size choice"
        return (
            f"{task_id}: {', '.join(file_path(f) for f in task.group.file_ids)} | "
            f"{task.components} components, {task.tokens:,} tokens | waiting for it: "
            f"{waiting_workers} workers, {waiting_writers} writers | chain after it: "
            f"{self.plan.chain[task_id]} | {size_text}"
        )

    def describe_writer(self, task_id: str) -> str:
        task = self.plan.writers[task_id]
        name = task.component.component_id.rpartition("::")[2]
        line = f"{task_id}: `{name}` in {file_path(task.component.component_id.rpartition('::')[0])}"
        if task_id in self.writer_errors:
            line += (
                f" | retry: last attempt failed ({self.writer_errors[task_id]}), "
                f"{self.writer_attempts[task_id]} of {MAX_WRITER_ATTEMPTS} used"
            )
        return line


# The fixed rule, which the guardian uses


def fixed_worker_order(state: RunState, ready: list[str]) -> list[str]:
    """Graph order, then the tasks that the most others wait for."""
    return sorted(
        ready,
        key=lambda task_id: (
            state.plan.workers[task_id].group.level,
            -sum(state.waiting(task_id)),
            int(task_id[1:]),
        ),
    )


def fixed_writer_order(state: RunState, ready: list[str]) -> list[str]:
    """Writers that failed first, so that their retries are not left to the end."""
    return sorted(ready, key=lambda task_id: (task_id not in state.writer_errors, int(task_id[1:])))


# Tools

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_status",
            "description": "Progress, free slots, and problems that need a decision.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_ready",
            "description": "List the ready tasks of one kind, with what you need to choose.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["worker", "writer"]},
                    "sort_by": {
                        "type": "string",
                        "enum": ["chain", "waiting", "size", "order"],
                        "description": "For workers: longest chain after the task, "
                        "most tasks waiting for it, most tokens, or graph order.",
                    },
                    "limit": {"type": "integer", "description": f"At most this many. Default {LIST_LIMIT}."},
                },
                "required": ["kind"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_workers",
            "description": "Start ready worker tasks, most important first, one per free worker slot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "starts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "task": {"type": "string", "description": "A task ID, such as W3."},
                                "part_size": {"type": "integer", "enum": list(PART_SIZES)},
                            },
                            "required": ["task", "part_size"],
                        },
                    }
                },
                "required": ["starts"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_writers",
            "description": "Start ready writer tasks, one per free writer slot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {"type": "string", "description": "A task ID, such as D12."},
                    }
                },
                "required": ["tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "decide_missing",
            "description": "Decide a problem: ask the worker once more for the missing "
            "components, a few at a time, or accept the file's records without them.",
            "parameters": {
                "type": "object",
                "properties": {
                    "problem": {"type": "string", "description": "A problem ID, such as M2."},
                    "action": {"type": "string", "enum": ["retry", "accept"]},
                },
                "required": ["problem", "action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait",
            "description": "Sleep until the next event. Call it when nothing more should be done now.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

SYSTEM_PROMPT = """\
You are the orchestrator of MADoc, which writes a docstring for every component \
of a Python repository with small local models. You run the whole job with tools.

How the job works:
- Worker tasks (W1, W2, ...) explain source files. A worker task can only start \
when the tasks for the files it depends on are finished, so finishing one can let \
other worker and writer tasks start.
- Writer tasks (D1, D2, ...) write one docstring each. A writer can start once \
the files it uses are explained.
- There are a few worker slots and a few writer slots. Each running task uses one.

You are woken up when something happens. Each time:
1. Look: use list_ready for each kind of task that has free slots. You can \
only start tasks that list_ready showed you in this wake-up.
2. Act: fill the free slots with start_workers and start_writers, and decide \
every problem with decide_missing.
3. Call wait when nothing more should be done now.

Choosing worker tasks: prefer tasks with a long chain after them (every task in \
the chain must then run one after another), and tasks that many others wait for. \
A large task takes long, so start it early. Part size, for large files: 12 needs \
fewer requests; 8 leaves out fewer components, so use 8 when components are long.

Problems (components a worker left out after two tries): retry when writers use \
them or many tasks wait for the file; accept when nothing uses them.

Writers: any order works. A writer that failed comes back as ready; start it again.

Use task and problem IDs exactly as listed, such as W3, D12 or M1. If a tool \
returns an error, correct the call."""


class ToolError(Exception):
    pass


@dataclass
class WakeRecord:
    """What happened in one wake-up, for the decisions table."""

    number: int
    events: list[str]
    turns: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    invalid_calls: list[str] = field(default_factory=list)
    replies_without_tools: int = 0
    model_error: str | None = None
    reminded: bool = False
    corrections: list[str] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def source(self) -> str:
        if self.model_error is not None or not self.turns:
            return "guardian"
        return "model+guardian" if self.corrections else "model"


class Orchestrator:
    """Runs a plan until every task is finished.

    With `caller=None` there is no agent, and the guardian does everything by
    the fixed rule. That is the deterministic comparison.
    """

    def __init__(
        self,
        plan: Plan,
        executor: Executor,
        caller: AgentCaller | None,
        *,
        worker_slots: int,
        writer_slots: int,
        on_calls: Callable[[list[AgentCall]], None] = lambda calls: None,
        on_wake: Callable[[WakeRecord], None] = lambda record: None,
        report: Callable[[str], None] = lambda line: None,
        restore: tuple[set[str], set[str]] | None = None,
    ) -> None:
        self.state = RunState(plan, worker_slots, writer_slots, executor.file_final)
        if restore is not None:
            self.state.restore(*restore)
        self.executor = executor
        self.caller = caller
        self.on_calls = on_calls
        self.on_wake = on_wake
        self.report = report
        self.wakes = 0
        # Tasks that list_ready showed in this wake-up. The model can only start
        # those, so it must look before it acts, and cannot start a task from
        # a guess or from an earlier wake-up that it does not remember.
        self.shown: set[str] = set()

    def run(self) -> RunState:
        state = self.state
        events = ["The run has started. Nothing is finished yet."]
        while not state.all_done():
            self._start_retries()
            if state.has_work_to_assign():
                self._wake(events)
                events = []
            if state.all_done():
                break
            if not state.anything_running():
                # The guardian fills every free slot that has a ready task, so
                # this can only happen if the plan has a task that can never be
                # ready.
                raise OrchestratorError(
                    f"nothing is running or ready, with {self._left()} left"
                )
            for event in self.executor.next_events():
                events.append(state.apply(event))
        return state

    def _left(self) -> str:
        state = self.state
        return (
            f"{len(state.plan.workers) - len(state.finished_workers)} worker and "
            f"{len(state.plan.writers) - len(state.finished_writers)} writer tasks"
        )

    def _start_retries(self) -> None:
        """Retries that were decided on start first, as slots free up."""
        state = self.state
        while state.retry_queue and state.free_worker_slots() > 0:
            file_id = state.retry_queue[0]
            state.start_retry(file_id)
            self.executor.start_retry(file_id)

    # One wake-up

    def _wake(self, events: list[str]) -> None:
        self.wakes += 1
        record = WakeRecord(number=self.wakes, events=list(events))
        self.shown = set()
        started = time.monotonic()
        if self.caller is not None:
            self._agent(record)
        self._guard(record)
        record.seconds = time.monotonic() - started
        self.executor.elapsed(record.seconds)
        self.on_wake(record)
        self.report(
            f"wake {record.number}: {record.turns} turns, {len(record.tool_calls)} tool "
            f"calls, {len(record.invalid_calls)} invalid, corrections: "
            f"{record.corrections or 'none'}"
        )

    def _agent(self, record: WakeRecord) -> None:
        event_text = "\n".join(f"- {line}" for line in record.events) or "- (none)"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Wake-up {record.number}. Events since you last acted:\n"
                f"{event_text}\n\n{self.state.status()}",
            },
        ]
        self._turns(messages, record, MAX_TURNS)
        if record.model_error is not None:
            return
        reminder = self._unfinished()
        if not reminder:
            return
        # One reminder, in the same conversation. Then the guardian acts.
        record.reminded = True
        messages.append(
            {
                "role": "user",
                "content": "Before you wait, this is still undone:\n"
                + "\n".join(f"- {line}" for line in reminder)
                + "\nAct on it now, then call wait.",
            }
        )
        self._turns(messages, record, MAX_TURNS_AFTER_REMINDER)

    def _turns(self, messages: list[dict[str, Any]], record: WakeRecord, limit: int) -> bool:
        """Let the model act until it calls wait. Return whether it did."""
        assert self.caller is not None
        for _ in range(limit):
            log: list[AgentCall] = []
            try:
                response = self.caller.call(
                    log,
                    Role.ORCHESTRATOR,
                    TASK_ID,
                    messages,
                    max_tokens=OUTPUT_TOKENS,
                    tools=TOOLS,
                )
            except ModelUnavailableError:
                self.on_calls(log)
                raise
            except ModelError as error:
                self.on_calls(log)
                record.model_error = str(error)
                return False
            self.on_calls(log)
            record.turns += 1
            if not response.tool_calls:
                record.replies_without_tools += 1
                messages.append({"role": "assistant", "content": response.text})
                messages.append(
                    {
                        "role": "user",
                        "content": "Reply only with tool calls. Call wait when "
                        "nothing more should be done now.",
                    }
                )
                continue
            messages.append(
                {
                    "role": "assistant",
                    "content": response.text,
                    "tool_calls": [
                        {
                            "id": call.call_id or f"call{index}",
                            "type": "function",
                            "function": {"name": call.name, "arguments": _safe(call.arguments)},
                        }
                        for index, call in enumerate(response.tool_calls)
                    ],
                }
            )
            waited = False
            for index, call in enumerate(response.tool_calls):
                result = self._run_tool(call.name, call.arguments, record)
                waited |= call.name == "wait"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.call_id or f"call{index}",
                        "content": result,
                    }
                )
            if waited:
                return True
        return False

    def _run_tool(self, name: str, arguments: str, record: WakeRecord) -> str:
        entry: dict[str, Any] = {"name": name, "arguments": arguments}
        record.tool_calls.append(entry)
        try:
            try:
                values = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as error:
                raise ToolError(f"the arguments are not valid JSON: {error}") from error
            if not isinstance(values, dict):
                raise ToolError("the arguments must be a JSON object")
            handler = {
                "get_status": self._tool_status,
                "list_ready": self._tool_list,
                "start_workers": self._tool_start_workers,
                "start_writers": self._tool_start_writers,
                "decide_missing": self._tool_decide,
                "wait": self._tool_wait,
            }.get(name)
            if handler is None:
                raise ToolError(f"there is no tool called {name!r}")
            result = handler(values, record)
        except ToolError as error:
            record.invalid_calls.append(f"{name}: {error}")
            entry["error"] = str(error)
            return f"Error: {error}"
        return result

    # The tools. Each one checks everything, and changes nothing if it fails.

    def _tool_status(self, values: dict[str, Any], record: WakeRecord) -> str:
        return self.state.status()

    def _tool_list(self, values: dict[str, Any], record: WakeRecord) -> str:
        state = self.state
        kind = values.get("kind")
        limit = values.get("limit", LIST_LIMIT)
        if not isinstance(limit, int) or limit < 1:
            limit = LIST_LIMIT
        if kind == "worker":
            ready = state.ready_workers()
            sort_by = values.get("sort_by", "order")
            keys: dict[str, Callable[[str], Any]] = {
                "chain": lambda t: (-state.plan.chain[t], int(t[1:])),
                "waiting": lambda t: (-sum(state.waiting(t)), int(t[1:])),
                "size": lambda t: (-state.plan.workers[t].tokens, int(t[1:])),
                "order": lambda t: int(t[1:]),
            }
            if sort_by not in keys:
                raise ToolError(f"sort_by must be one of {', '.join(keys)}")
            ready = sorted(ready, key=keys[sort_by])
            lines = [state.describe_worker(item) for item in ready[:limit]]
            self.shown.update(ready[:limit])
            free = state.free_worker_slots()
        elif kind == "writer":
            ready = fixed_writer_order(state, state.ready_writers())
            lines = [state.describe_writer(item) for item in ready[:limit]]
            self.shown.update(ready[:limit])
            free = state.free_writer_slots()
        else:
            raise ToolError('kind must be "worker" or "writer"')
        if not ready:
            return f"No {kind} tasks are ready. {free} {kind} slots are free."
        more = f"\n({len(ready) - limit} more not shown.)" if len(ready) > limit else ""
        return (
            f"{len(ready)} {kind} tasks are ready; {free} {kind} slots are free.\n"
            + "\n".join(lines)
            + more
        )

    def _tool_start_workers(self, values: dict[str, Any], record: WakeRecord) -> str:
        state = self.state
        starts = values.get("starts")
        if not isinstance(starts, list) or not starts:
            raise ToolError('"starts" must be a list of {"task", "part_size"} objects')
        ready = set(state.ready_workers())
        lines = []
        for item in starts:
            if not isinstance(item, dict):
                lines.append(f"Error: {item!r} is not an object; nothing started for it.")
                record.invalid_calls.append(f"start_workers: {item!r} is not an object")
                continue
            task_id, size = item.get("task"), item.get("part_size", DEFAULT_PART_SIZE)
            problem = self._worker_problem(task_id, size, ready)
            if problem:
                lines.append(f"Error: {problem}")
                record.invalid_calls.append(f"start_workers: {problem}")
                continue
            sizes = state.part_sizes(task_id)
            note = ""
            if not sizes:
                size, note = DEFAULT_PART_SIZE, " (it has no part-size choice)"
            state.start_worker(task_id, size)
            self.executor.start_worker(task_id, size)
            ready.discard(task_id)
            lines.append(f"Started {task_id} with part size {size}{note}.")
        lines.append(f"{state.free_worker_slots()} worker slots are free.")
        return "\n".join(lines)

    def _worker_problem(self, task_id: Any, size: Any, ready: set[str]) -> str | None:
        state = self.state
        if not isinstance(task_id, str) or task_id not in state.plan.workers:
            return f"{task_id!r} is not a worker task ID. Use an ID such as W3."
        if task_id in state.finished_workers:
            return f"{task_id} is already finished."
        if task_id in state.running_workers:
            return f"{task_id} is already running."
        if task_id not in ready:
            needed = sorted(
                state.plan.prerequisites[task_id] - state.finished_workers,
                key=lambda item: int(item[1:]),
            )
            if needed:
                return f"{task_id} is not ready: it waits for {', '.join(needed)}."
            return f"{task_id} is not ready: one of its files has an open problem."
        if task_id not in self.shown:
            return (
                f"{task_id} has not been listed in this wake-up. Call list_ready "
                "first and choose from what it shows."
            )
        if state.free_worker_slots() <= 0:
            return f"no worker slot is free for {task_id}."
        if state.part_sizes(task_id) and size not in state.part_sizes(task_id):
            return f"part size {size!r} is not allowed for {task_id}; use 12 or 8."
        return None

    def _tool_start_writers(self, values: dict[str, Any], record: WakeRecord) -> str:
        state = self.state
        tasks = values.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ToolError('"tasks" must be a list of writer task IDs')
        ready = set(state.ready_writers())
        started, lines = [], []
        for task_id in tasks:
            problem = None
            if not isinstance(task_id, str) or task_id not in state.plan.writers:
                problem = f"{task_id!r} is not a writer task ID. Use an ID such as D12."
            elif task_id in state.finished_writers:
                problem = f"{task_id} is already finished."
            elif task_id in state.running_writers:
                problem = f"{task_id} is already running."
            elif task_id not in ready:
                problem = f"{task_id} is not ready: the files it uses are not explained yet."
            elif task_id not in self.shown:
                problem = (
                    f"{task_id} has not been listed in this wake-up. Call list_ready "
                    "first and choose from what it shows."
                )
            elif state.free_writer_slots() <= 0:
                problem = f"no writer slot is free for {task_id}."
            if problem:
                lines.append(f"Error: {problem}")
                record.invalid_calls.append(f"start_writers: {problem}")
                continue
            state.start_writer(task_id)
            self.executor.start_writer(task_id)
            started.append(task_id)
        if started:
            lines.insert(0, f"Started {', '.join(started)}.")
        lines.append(f"{state.free_writer_slots()} writer slots are free.")
        return "\n".join(lines)

    def _tool_decide(self, values: dict[str, Any], record: WakeRecord) -> str:
        problem_id, action = values.get("problem"), values.get("action")
        if problem_id not in self.state.problems:
            open_ids = ", ".join(self.state.problems) or "none"
            raise ToolError(f"{problem_id!r} is not an open problem. Open problems: {open_ids}.")
        if action not in ("retry", "accept"):
            raise ToolError('action must be "retry" or "accept"')
        file_id = self.state.problems[problem_id].file_id
        self.state.decide(problem_id, action == "retry")
        self._start_retries()
        if action == "retry":
            return f"{file_path(file_id)} will be asked again."
        return f"{file_path(file_id)} is accepted without those components."

    def _tool_wait(self, values: dict[str, Any], record: WakeRecord) -> str:
        return "Sleeping until the next event."

    # The guardian

    def _unfinished(self) -> list[str]:
        """What a wake-up must not leave undone."""
        state = self.state
        lines = [f"decide {problem_id}" for problem_id in state.problems]
        free, ready = state.free_worker_slots(), state.ready_workers()
        if free > 0 and ready:
            lines.append(
                f"{free} worker slots are free and {len(ready)} worker tasks are ready"
            )
        free, ready = state.free_writer_slots(), state.ready_writers()
        if free > 0 and ready:
            lines.append(
                f"{free} writer slots are free and {len(ready)} writer tasks are ready"
            )
        return lines

    def _guard(self, record: WakeRecord) -> None:
        state = self.state
        for problem_id in list(state.problems):
            state.decide(problem_id, retry=True)
            record.corrections.append(f"decided {problem_id}: retry")
        self._start_retries()
        free, ready = state.free_worker_slots(), state.ready_workers()
        for task_id in fixed_worker_order(state, ready)[: max(free, 0)]:
            state.start_worker(task_id, DEFAULT_PART_SIZE)
            self.executor.start_worker(task_id, DEFAULT_PART_SIZE)
            record.corrections.append(f"started {task_id}")
        free, ready = state.free_writer_slots(), state.ready_writers()
        for task_id in fixed_writer_order(state, ready)[: max(free, 0)]:
            state.start_writer(task_id)
            self.executor.start_writer(task_id)
            record.corrections.append(f"started {task_id}")


def _safe(arguments: str) -> str:
    """Arguments to put back in the conversation. LM Studio fails with an
    error 500 if earlier arguments are not a JSON object, so those are replaced
    by an empty one. The tool's reply still says what was wrong."""
    try:
        if isinstance(json.loads(arguments), dict):
            return arguments
    except json.JSONDecodeError:
        pass
    return "{}"
