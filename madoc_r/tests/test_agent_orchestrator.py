"""The agent orchestrator must finish every run, whatever the model does."""

import json
import random
import re
from textwrap import dedent

import pytest

from agents.calls import AgentCaller
from experiments.targets import find_documented
from llm.client import ModelError, ModelResponse, ToolCall
from llm.models import Role
from orchestrator.agent import (
    MAX_WRITER_ATTEMPTS,
    TOOLS,
    Orchestrator,
    RunState,
    WorkerDone,
)
from orchestrator.budget import MemoryBudget
from orchestrator.simulation import Faults, SimulatedExecutor
from orchestrator.tasks import build_plan
from preprocessing.discovery import discover_repository
from preprocessing.pipeline import process_repository
from storage.database import Database


def _functions(prefix, count):
    return "\n".join(f'def {prefix}{n}():\n    """{prefix} {n}."""\n    return {n}\n\n' for n in range(count))


# Two chains (c -> b, e -> d), a file that nothing needs, and a large file, so
# that there are real choices and part sizes.
FILES = {
    "pkg/c.py": "class C:\n    def go(self):\n        return 1\n",
    "pkg/b.py": "from pkg.c import C\n\n\ndef make():\n    return C()\n",
    "pkg/e.py": "def e1():\n    return 1\n",
    "pkg/d.py": "from pkg.e import e1\n\n\ndef g1():\n    return e1()\n",
    "pkg/big.py": _functions("f", 10),
    "pkg/a.py": '''\
        from pkg.b import make
        from pkg.d import g1
        from pkg.big import f1


        def both():
            """Use make and g1."""
            return make() + g1()


        def use():
            """Use make."""
            return make() + f1()


        def alone():
            """Needs nothing."""
            return 2
        ''',
}
ID = re.compile(r"^(W\d+|D\d+):", re.M)


@pytest.fixture
def plan(tmp_path, profiles):
    root = tmp_path / "demo"
    for path, text in FILES.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(dedent(text))
    with Database(tmp_path / "madoc.db") as database:
        database.save(process_repository(discover_repository(root)))
        return build_plan(database, find_documented(database, "demo"), profiles[Role.WORKER])


class CheckingExecutor(SimulatedExecutor):
    """Fails the test if a task starts before what it needs, or twice at once."""

    state: RunState | None = None

    def start_worker(self, task_id, part_size):
        assert self.state is not None
        assert self.plan.prerequisites[task_id] <= self.state.finished_workers
        super().start_worker(task_id, part_size)

    def start_writer(self, task_id):
        assert self.state is not None
        assert self.plan.writers[task_id].needs <= self.state.final_files
        super().start_writer(task_id)


class ScriptedModel:
    """Stands in for Qwen. `behave` gets the messages and returns tool calls,
    text, or raises."""

    def __init__(self, behave):
        self.behave = behave
        self.calls = 0

    def generate(self, messages, settings):
        assert settings.tools == TOOLS
        self.calls += 1
        reply = self.behave(messages, self.calls)
        if isinstance(reply, str):
            return ModelResponse(reply, "stop", 50, 10, 0, 0.01)
        calls = tuple(
            ToolCall(f"c{self.calls}_{n}", name, args if isinstance(args, str) else json.dumps(args))
            for n, (name, args) in enumerate(reply)
        )
        return ModelResponse("", "tool_calls", 50, 10, 0, 0.01, calls)


def run(plan, profiles, behave=None, faults=Faults(), seed=0, worker_slots=2, writer_slots=2):
    executor = CheckingExecutor(plan, faults, seed=seed)
    model = ScriptedModel(behave) if behave else None
    caller = AgentCaller(model, MemoryBudget(), profiles) if model else None
    wakes = []
    orchestrator = Orchestrator(
        plan, executor, caller, worker_slots=worker_slots, writer_slots=writer_slots,
        on_wake=wakes.append,
    )
    executor.state = orchestrator.state
    state = orchestrator.run()
    assert state.all_done()
    return state, wakes, executor


FREE = re.compile(r"(\d+) (worker|writer) slots are free")


def good(messages, number):
    """Looks, fills the free slots with what it was shown, decides problems, waits."""
    if messages[-1]["role"] == "user":
        return [
            ("list_ready", {"kind": "worker", "sort_by": "chain"}),
            ("list_ready", {"kind": "writer"}),
        ]
    results = [m["content"] for m in messages[-2:] if m["role"] == "tool"]
    if len(results) == 2 and all("are ready" in text or "No " in text for text in results):
        calls = []
        for text in results:
            free = int(FREE.search(text).group(1))
            ids = ID.findall(text)[:free]
            if ids and ids[0].startswith("W"):
                calls.append(("start_workers", {"starts": [{"task": t, "part_size": 8} for t in ids]}))
            elif ids:
                calls.append(("start_writers", {"tasks": ids}))
        problems = re.findall(r"- (M\d+):", messages[1]["content"])
        calls += [("decide_missing", {"problem": p, "action": "accept"}) for p in problems]
        return calls + [("wait", {})]
    return [("wait", {})]


# Without a model, the guardian alone finishes the run in a valid order.


def test_guardian_alone_finishes(plan, profiles):
    state, wakes, executor = run(plan, profiles)
    assert all(w.source == "guardian" for w in wakes)
    assert not state.writers_without_docstring


# A model that behaves


def test_a_model_that_behaves_needs_no_corrections(plan, profiles):
    state, wakes, executor = run(plan, profiles, good)
    assert wakes and all(not w.invalid_calls for w in wakes)
    # It filled every slot itself, so the guardian had nothing to do.
    assert all(not w.corrections and not w.reminded for w in wakes)


def test_the_model_chooses_the_part_size(plan, profiles):
    _, _, executor = run(plan, profiles, good)
    big = next(t for t, task in plan.workers.items() if task.components == 10)
    assert executor.started[big] == 1  # Started once, by the model.


# Models that misbehave in every way still lead to a finished run.


def test_a_model_that_always_waits_is_reminded_then_corrected(plan, profiles):
    state, wakes, _ = run(plan, profiles, lambda m, n: [("wait", {})])
    assert all(w.reminded for w in wakes)
    assert all(w.corrections for w in wakes)
    assert all(w.source == "model+guardian" for w in wakes)


def test_a_model_that_never_waits_is_stopped_by_the_turn_limit(plan, profiles):
    state, wakes, _ = run(plan, profiles, lambda m, n: [("get_status", {})])
    assert all(w.turns == 8 + 3 for w in wakes)


def test_garbage_tool_calls_change_nothing_and_are_recorded(plan, profiles):
    garbage = [
        [("start_workers", "{not json")],
        [("start_task", {"task": "W1"})],
        [("start_workers", {"starts": [{"task": "W99", "part_size": 12}]})],
        [("start_workers", {"starts": [{"task": "W1 (3 components)", "part_size": 5}]})],
        [("start_writers", {"tasks": ["D999", 7]})],
        [("decide_missing", {"problem": "M42", "action": "maybe"})],
        [("list_ready", {"kind": "everything"})],
        [("start_workers", [1, 2])],
        "I think W2 should go first.",
    ]

    def behave(messages, number):
        reply = garbage[number % len(garbage)]
        if isinstance(reply, str):
            return reply
        return reply + ([("wait", {})] if number % 3 == 0 else [])

    state, wakes, _ = run(plan, profiles, behave)
    reasons = " ".join(r for w in wakes for r in w.invalid_calls)
    for text in ("not valid JSON", "no tool called", "not a worker task ID", "not a writer task ID"):
        assert text in reasons
    assert sum(w.replies_without_tools for w in wakes) > 0


def test_starting_a_task_too_early_is_refused_with_the_reason(plan, profiles):
    waiting = next(t for t, needed in plan.prerequisites.items() if needed)

    def behave(messages, number):
        if messages[-1]["role"] == "user" and number == 1:
            return [("start_workers", {"starts": [{"task": waiting, "part_size": 12}]})]
        return [("wait", {})]

    _, wakes, _ = run(plan, profiles, behave)
    assert any("is not ready: it waits for" in r for r in wakes[0].invalid_calls)


def test_model_errors_are_handled_by_the_guardian(plan, profiles):
    def behave(messages, number):
        raise ModelError("no response after 3600 seconds")

    state, wakes, _ = run(plan, profiles, behave)
    assert all(w.model_error and w.source == "guardian" for w in wakes)


def test_tasks_must_be_listed_before_they_are_started(plan, profiles):
    ready = next(t for t, needed in plan.prerequisites.items() if not needed)

    def behave(messages, number):
        if number == 1:
            return [("start_workers", {"starts": [{"task": ready, "part_size": 12}]})]
        return [("wait", {})]

    _, wakes, _ = run(plan, profiles, behave)
    assert any("has not been listed" in r for r in wakes[0].invalid_calls)


def test_broken_arguments_are_not_sent_back_to_the_model(plan, profiles):
    seen = []

    def behave(messages, number):
        seen.extend(
            call["function"]["arguments"]
            for m in messages if m["role"] == "assistant" for call in m.get("tool_calls", [])
        )
        return [("start_workers", '{"starts": [{"task": "W')] if number == 1 else [("wait", {})]

    _, wakes, _ = run(plan, profiles, behave)
    assert "not valid JSON" in wakes[0].invalid_calls[0]
    assert '{"starts": [{"task": "W' not in seen and "{}" in seen


# Failures of the workers and writers


def test_problems_are_decided_and_failed_tasks_are_run_again(plan, profiles):
    faults = Faults(worker_missing=1.0, retry_missing=0.5, worker_error=0.4, writer_error=0.5)
    for behave in (None, good, lambda m, n: [("wait", {})]):
        state, wakes, executor = run(plan, profiles, behave, faults, seed=3)
        assert not state.problems
        for task_id in state.writers_without_docstring:
            assert executor.started[task_id] == MAX_WRITER_ATTEMPTS
        # Every writer with a docstring got it within the limit.
        assert all(executor.started[t] <= MAX_WRITER_ATTEMPTS for t in plan.writers)


def test_a_worker_that_keeps_failing_ends_without_records(plan, profiles):
    faults = Faults(worker_error=1.0)
    state, _, executor = run(plan, profiles, None, faults)
    assert state.files_without_record == set(plan.task_of_file)
    assert all(count == 3 for task, count in executor.started.items() if task.startswith("W"))


def test_a_random_model_with_random_failures_always_finishes(plan, profiles):
    """Fuzzing: random tool calls, with valid and invalid arguments."""
    ids = list(plan.workers) + list(plan.writers) + ["W0", "D0", "M1", "M2", "x"]
    for seed in range(25):
        rng = random.Random(seed)

        def behave(messages, number):
            if rng.random() < 0.1:
                raise ModelError("timeout")
            if rng.random() < 0.1:
                return "Let me think."
            calls = []
            for _ in range(rng.randint(1, 3)):
                name = rng.choice([t["function"]["name"] for t in TOOLS] + ["oops"])
                args = {
                    "kind": rng.choice(["worker", "writer", "x"]),
                    "sort_by": rng.choice(["chain", "size", "nope"]),
                    "starts": [{"task": rng.choice(ids), "part_size": rng.choice([4, 8, 12])}],
                    "tasks": [rng.choice(ids)],
                    "problem": rng.choice(ids),
                    "action": rng.choice(["retry", "accept", "skip"]),
                }
                calls.append((name, args if rng.random() < 0.9 else "{bad"))
            return calls

        faults = Faults(worker_missing=0.5, retry_missing=0.3, worker_error=0.2, writer_error=0.3)
        run(plan, profiles, behave, faults, seed=seed, worker_slots=rng.randint(1, 3))


# The state


def test_a_file_with_missing_components_waits_for_a_decision(plan):
    state = RunState(plan, 2, 2)
    first = next(t for t, needed in plan.prerequisites.items() if not needed and plan.waiting_workers[t])
    file_id = plan.workers[first].group.file_ids[0]
    state.start_worker(first, 12)
    state.apply(WorkerDone(first, {file_id: (file_id + "::C",)}))
    assert list(state.problems) == ["M1"]
    assert first not in state.finished_workers
    # Tasks that need it are not ready yet.
    assert not any(first in plan.prerequisites[t] for t in state.ready_workers())
    state.decide("M1", retry=False)
    assert first in state.finished_workers
    assert state.files_with_missing == {file_id: 1}
