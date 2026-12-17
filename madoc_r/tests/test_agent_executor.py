"""The agent orchestrator with the real worker and writer code, and fake models."""

import pytest
from test_orchestrator import FILES, FakeModels  # noqa: F401 - FILES is used by the fixture.
from test_orchestrator import database  # noqa: F401 - a fixture.

from agents.calls import AgentCaller
from experiments.targets import find_documented
from llm.client import ModelResponse
from llm.models import Role
from orchestrator.agent import Orchestrator
from orchestrator.budget import MemoryBudget
from orchestrator.executor import ModelExecutor
from orchestrator.tasks import build_plan

CODE = "```python\ndef use():\n    return make()\n```"


class CopyingWriter(FakeModels):
    """A writer that copies code from the file whenever it is given the file."""

    def __init__(self, copy_without_file=False, **kwargs):
        super().__init__(**kwargs)
        self.copy_without_file = copy_without_file
        self.writer_inputs: list[str] = []

    def generate(self, messages, settings):
        # A retry ends with feedback, so read every user message.
        text = "\n".join(m["content"] for m in messages if m["role"] == "user")
        if settings.response_format is None and "in <target>" in text:
            with self.lock:
                self.writer_inputs.append(text)
            request = messages[1]["content"]
            has_file = "<file path=" in request
            if has_file or (self.copy_without_file and "<dependencies>" in request):
                return ModelResponse(CODE, "stop", 100, 20, 0, 0.1)
            return ModelResponse("Does a thing.", "stop", 100, 20, 0, 0.1)
        return super().generate(messages, settings)


@pytest.fixture
def make(database, profiles):  # noqa: F811
    def run(models, slots=2):
        plan = build_plan(database, find_documented(database, "demo"), profiles[Role.WORKER])
        caller = AgentCaller(models, MemoryBudget(), profiles)
        executor = ModelExecutor(
            plan, caller, database, "run", "Explain.", worker_slots=slots, writer_slots=slots
        )
        orchestrator = Orchestrator(
            plan, executor, None, worker_slots=slots, writer_slots=slots,
            restore=executor.restored(),
        )
        try:
            state = orchestrator.run()
        finally:
            executor.close()
        return plan, state, executor

    return run


def test_everything_is_saved(database, make):  # noqa: F811
    plan, state, _ = make(FakeModels())
    assert state.all_done()
    assert set(database.get_artifacts("run")) == set(plan.task_of_file)
    docstrings = database.get_docstrings("run")
    assert len(docstrings) == len(plan.writers)
    assert all(item.docstring == "Does a thing." for item in docstrings.values())


def test_a_finished_run_continues_without_new_requests(database, make):  # noqa: F811
    make(FakeModels())
    models = FakeModels()
    _, state, _ = make(models)
    assert state.all_done()
    assert models.worker_files == [] and models.writer_targets == []


def test_missing_components_are_asked_again(database, make):  # noqa: F811
    models = FakeModels(leave_out={"C.go"})
    make(models)
    artifact = database.get_artifacts("run")["demo::pkg/c.py"].artifact
    assert artifact["missing"] == []
    assert models.asked["C.go"] == 3  # Twice by the worker, once by the retry.


def test_a_writer_that_copies_code_is_run_again_with_less_context(database, make):  # noqa: F811
    models = CopyingWriter()
    plan, state, executor = make(models)
    docstrings = database.get_docstrings("run")
    assert all(item.docstring == "Does a thing." for item in docstrings.values())
    assert all(items == ["full", "records"] for items in executor.writer_contexts.values())
    assert not state.writers_without_docstring


def test_the_last_attempt_has_only_the_target(database, make):  # noqa: F811
    models = CopyingWriter(copy_without_file=True)
    _, state, executor = make(models)
    assert not state.writers_without_docstring
    used = {tuple(items) for items in executor.writer_contexts.values()}
    # Writers with records need all three; the others stop at the second.
    assert ("full", "records", "target") in used
    last = [text for text in models.writer_inputs if "<context>" not in text.split("That reply")[0]]
    assert last  # Some requests had no context at all, as in Baseline 1.


def test_a_retry_shows_the_writer_its_earlier_reply_and_the_problem(database, make):  # noqa: F811
    models = CopyingWriter()
    make(models)
    retries = [text for text in models.writer_inputs if "<file path=" not in text]
    assert retries
    assert all("That reply cannot be used: the response contains code" in text for text in retries)
