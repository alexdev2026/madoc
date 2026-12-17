import json
import re
import threading
from textwrap import dedent

import pytest

from agents.calls import AgentCaller
from agents.schemas import (
    ComponentArtifact,
    FileArtifact,
    StoredComponent,
    StoredFileArtifact,
)
from agents.worker import explain_missing
from experiments.targets import find_documented
from llm.client import ModelResponse
from llm.models import Role
from orchestrator.budget import MemoryBudget
from orchestrator.policy import (
    DEFAULT_PART_SIZE,
    FailureView,
    FixedPolicy,
    ScheduleView,
    WorkerOption,
    fixed_schedule,
)
from orchestrator.reasoning import ReasoningPolicy, parse_schedule, schedule_schema
from orchestrator.scheduler import Scheduler
from orchestrator.tasks import build_plan, needed_files
from preprocessing.discovery import discover_repository
from preprocessing.pipeline import process_repository
from storage.database import Database, Decision, StoredArtifact

# a uses b (which needs c) and d. big.py needs nothing. Only a.py and big.py
# have docstrings.
FILES = {
    "pkg/c.py": "class C:\n    def go(self):\n        return 1\n",
    "pkg/d.py": "def g1():\n    return 1\n\n\ndef g2():\n    return 2\n",
    "pkg/b.py": "from pkg.c import C\n\n\ndef make():\n    return C()\n",
    "pkg/a.py": '''\
        from pkg.b import make
        from pkg.d import g1


        def both():
            """Use make and g1."""
            return make() + g1()


        def use():
            """Use make."""
            return make()


        def alone():
            """Needs nothing."""
            return 2
        ''',
    "pkg/big.py": "\n".join(
        [f'def f{n}():\n    """F {n}."""\n    return {n}\n\n' for n in range(10)]
    ),
}
EXPLAIN = re.compile(r"Explain these components of the file: (.*)\.$", re.M)
PATH = re.compile(r'<file path="([^"]+)"')


class FakeModels:
    """Answers like the three models would, and records what was asked."""

    def __init__(self, failure=(), schedule=(), leave_out=()):
        # Scripted replies for each kind of choice, then the first allowed one.
        self.scripts = {"failure_choice": list(failure), "schedule_choice": list(schedule)}
        self.leave_out = set(leave_out)  # Left out of every first reply.
        self.asked: dict[str, int] = {}
        self.worker_files: list[str] = []
        self.writer_targets: list[str] = []
        self.lock = threading.Lock()

    def generate(self, messages, settings):
        text = messages[-1]["content"]
        name = (settings.response_format or {}).get("json_schema", {}).get("name")
        with self.lock:
            if name == "file_artifact":
                self.worker_files.append(PATH.search(text).group(1))
                names = re.findall(r"`([^`]+)`", EXPLAIN.search(text).group(1))
                reply = []
                for item in names:
                    times = self.asked[item] = self.asked.get(item, 0) + 1
                    if item in self.leave_out and times <= 2:
                        continue
                    reply.append(_explain(item))
                answer = FileArtifact(purpose="A module.", components=reply).model_dump_json()
            elif name in ("schedule_choice", "failure_choice"):
                if self.scripts[name]:
                    answer = self.scripts[name].pop(0)
                else:
                    answer = json.dumps(_default(name, settings.response_format))
            else:
                self.writer_targets.append(re.search(r"`([^`]+)` in <target>", text).group(1))
                answer = "Does a thing."
        return ModelResponse(answer, "stop", 100, 20, 0, 0.1)


def _explain(name):
    return ComponentArtifact(
        name=name, behavior=f"Does {name}.", parameters=[], returns="", exceptions=[],
        side_effects=[], dependency_usage=[], edge_cases=[], evidence=[], uncertainties=[],
    )


def _default(name, response_format):
    """The first allowed answer: the tasks in the order offered."""
    schema = response_format["json_schema"]["schema"]["properties"]
    if name == "failure_choice":
        return {"reason": "Writers use it.", "action": "retry"}
    start = schema["start"]
    item = start["items"]["properties"]
    tasks = item["task"]["enum"][: start["minItems"]]
    return {"reason": "In order.", "start": [{"task": t, "part_size": 12} for t in tasks]}


@pytest.fixture
def database(tmp_path):
    root = tmp_path / "demo"
    for path, text in FILES.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(dedent(text))
    with Database(tmp_path / "madoc.db") as database:
        database.save(process_repository(discover_repository(root)))
        database.create_run("run", "madoc_test", {})
        yield database


@pytest.fixture
def setup(database, profiles):
    def make(models, policy=None, slots=1):
        components = find_documented(database, "demo")
        plan = build_plan(database, components, profiles[Role.WORKER])
        caller = AgentCaller(models, MemoryBudget(), profiles)
        # The reasoning policy needs the caller, so it is made here.
        policy = policy(caller) if policy else FixedPolicy()
        scheduler = Scheduler(
            plan, caller, policy, database, "run", "Explain.",
            worker_slots=slots, writer_slots=1, report=lambda line: None,
        )
        return plan, scheduler

    return make


# Planning


def test_needed_files_are_what_writers_use_and_their_dependencies(database):
    components = find_documented(database, "demo")
    assert needed_files(database, components) == [
        "demo::pkg/b.py",
        "demo::pkg/c.py",
        "demo::pkg/d.py",
    ]


def test_plan_counts_what_waits_for_each_task(database, profiles):
    plan = build_plan(database, find_documented(database, "demo"), profiles[Role.WORKER])
    by_file = {
        plan.workers[task].group.file_ids[0]: task for task in plan.workers
    }
    c, b = by_file["demo::pkg/c.py"], by_file["demo::pkg/b.py"]
    assert plan.prerequisites[b] == {c}
    assert plan.waiting_workers[c] == {b}
    assert plan.chain[c] == 1 and plan.chain[b] == 0
    use = next(w for w in plan.writers.values() if w.component.name == "use")
    assert use.needs == {"demo::pkg/b.py"}
    # The writer of `use` waits for b, and so for c too.
    assert use.task_id in plan.waiting_writers[c]
    alone = next(w for w in plan.writers.values() if w.component.name == "alone")
    assert alone.needs == frozenset()


# Running


def test_tasks_run_after_what_they_need_and_everything_is_saved(database, setup):
    models = FakeModels()
    plan, scheduler = setup(models)
    statistics = scheduler.run()
    # c is first: more tasks wait for it than for d. b needs c.
    assert models.worker_files == ["pkg/c.py", "pkg/d.py", "pkg/b.py"]
    assert set(database.get_artifacts("run")) == {
        "demo::pkg/b.py", "demo::pkg/c.py", "demo::pkg/d.py"
    }
    docstrings = database.get_docstrings("run")
    assert len(docstrings) == len(plan.writers) == 13
    assert all(item.docstring == "Does a thing." for item in docstrings.values())
    assert statistics.worker_tasks == 3 and statistics.writer_tasks == 13
    # Writers that need no records do not wait for the workers.
    assert models.writer_targets.index("alone") < models.writer_targets.index("use")


def test_a_run_continues_where_it_stopped(database, setup):
    first = FakeModels()
    setup(first)[1].run()
    second = FakeModels()
    plan, scheduler = setup(second)
    scheduler.run()
    assert second.worker_files == [] and second.writer_targets == []


def test_saved_files_are_not_explained_again(database, setup):
    database.save_artifact(
        "run",
        StoredArtifact(
            "demo::pkg/c.py",
            StoredFileArtifact(
                file_id="demo::pkg/c.py", purpose="C.", components=[], missing=[], conflicts=[]
            ).model_dump(),
        ),
    )
    models = FakeModels()
    setup(models)[1].run()
    assert sorted(models.worker_files) == ["pkg/b.py", "pkg/d.py"]


def test_missing_components_are_asked_again_in_small_parts(database, setup):
    models = FakeModels(leave_out={"make"})
    _, scheduler = setup(models)
    statistics = scheduler.run()
    artifact = database.get_artifacts("run")["demo::pkg/b.py"].artifact
    assert artifact["missing"] == []
    assert models.asked["make"] == 3
    assert statistics.files_retried == 1


def test_reasoning_policy_can_accept_missing_components(database, setup):
    models = FakeModels(
        failure=[json.dumps({"reason": "Unused.", "action": "accept"})],
        leave_out={"make"},
    )
    plan, scheduler = setup(models, ReasoningPolicy)
    scheduler.run()
    artifact = database.get_artifacts("run")["demo::pkg/b.py"].artifact
    assert artifact["missing"] == ["demo::pkg/b.py::make"]
    assert models.asked["make"] == 2
    [decision] = [d for d in database.get_decisions("run") if d.kind == "failure"]
    assert decision.source == "model" and decision.chosen["action"] == "accept"
    assert decision.offered["writers_using_missing"] == 2  # use and both


def test_reasoning_policy_chooses_order_and_decisions_are_saved(database, setup):
    models = FakeModels()
    _, scheduler = setup(models, ReasoningPolicy, slots=1)
    scheduler.run()
    decisions = database.get_decisions("run")
    assert decisions and all(d.source == "model" for d in decisions)
    assert all(d.chosen["reason"] for d in decisions)
    calls = database.get_agent_calls("run")
    assert sum(call.role == Role.ORCHESTRATOR for call in calls) == len(decisions)


def test_an_invalid_reply_is_sent_back_once_then_the_rule_decides(database, setup, profiles):
    bad = json.dumps({"reason": "x", "action": "maybe"})
    models = FakeModels(failure=[bad, bad], leave_out={"make"})
    _, scheduler = setup(models, ReasoningPolicy)
    scheduler.run()
    [decision] = [d for d in database.get_decisions("run") if d.kind == "failure"]
    assert decision.source == "fallback" and decision.chosen == {"action": "retry"}
    assert len(decision.rejected) == 2

    models = FakeModels(failure=["not json", json.dumps({"reason": "ok", "action": "accept"})])
    policy = ReasoningPolicy(AgentCaller(models, MemoryBudget(), profiles))
    choice, decision = policy.failure(_failure_view(), [])
    assert decision.source == "model_retry" and not choice.retry


def _failure_view():
    return FailureView("pkg/b.py", 3, ("make",), (), 1, 0, 1)


# Choosing


def _option(task_id, level=0, waiting=0, chain=0, sizes=()):
    return WorkerOption(task_id, (f"{task_id}.py",), 10, 1000, level, waiting, 0, chain, sizes)


def _view(options, free):
    return ScheduleView(free, tuple(options), (), 0, len(options), 0, 0, 0, 0)


def test_fixed_rule_takes_graph_level_then_most_waiting():
    view = _view([_option("W1", 1, 9), _option("W2", 0, 1), _option("W3", 0, 5)], 2)
    assert fixed_schedule(view).starts == (("W3", DEFAULT_PART_SIZE), ("W2", DEFAULT_PART_SIZE))


@pytest.mark.parametrize(
    ("start", "problem"),
    [
        ([{"task": "W1", "part_size": 12}], "exactly 2"),
        ([{"task": "W1", "part_size": 12}, {"task": "W9", "part_size": 12}], "not one of"),
        ([{"task": "W1", "part_size": 12}, {"task": "W1", "part_size": 12}], "twice"),
        ([{"task": "W1", "part_size": 5}, {"task": "W2", "part_size": 12}], "not allowed"),
    ],
)
def test_replies_that_break_a_rule_are_rejected(start, problem):
    options = [_option("W1", sizes=(12, 8)), _option("W2"), _option("W3")]
    view = _view(options, 2)
    with pytest.raises(ValueError, match=problem):
        parse_schedule(view, options, {"reason": "", "start": start})


def test_part_size_is_kept_when_there_is_a_choice():
    options = [_option("W1", sizes=(12, 8)), _option("W2")]
    view = _view(options, 2)
    choice = parse_schedule(
        view, options,
        {"start": [{"task": "W2", "part_size": 8}, {"task": "W1", "part_size": 8}]},
    )
    # W2 has no choice, so its size does not matter and the default is used.
    assert choice.starts == (("W2", DEFAULT_PART_SIZE), ("W1", 8))


def test_schema_only_allows_ready_tasks_and_the_right_count():
    options = [_option("W1"), _option("W4")]
    schema = schedule_schema(_view(options, 1), options)["json_schema"]["schema"]
    start = schema["properties"]["start"]
    assert start["minItems"] == start["maxItems"] == 1
    assert start["items"]["properties"]["task"]["enum"] == ["W1", "W4"]


def test_the_scheduler_only_asks_when_there_is_a_choice(database, setup):
    models = FakeModels()
    _, scheduler = setup(models, ReasoningPolicy, slots=4)
    statistics = scheduler.run()
    # Never more tasks ready than free slots, and no file is large.
    assert statistics.schedule_choices == 0
    assert database.get_decisions("run") == []


# Worker


def test_explain_missing_keeps_earlier_explanations(database, profiles):
    file_id = "demo::pkg/big.py"
    metadata = database.get_metadata(file_id)
    ids = [item.component_id for item in metadata.components]
    previous = StoredFileArtifact(
        file_id=file_id,
        purpose="Numbers.",
        components=[
            StoredComponent(component_id=i, **_explain(i.rsplit("::", 1)[1]).model_dump())
            for i in ids[:8]
        ],
        missing=ids[8:],
        conflicts=["old"],
    )
    models = FakeModels()
    caller = AgentCaller(models, MemoryBudget(), profiles)
    result = explain_missing(
        caller, "Explain.", database.get_cleaned_source(file_id), metadata, {}, previous, [],
        max_components=4,
    )
    assert [c.component_id for c in result.artifact.components] == ids
    assert result.artifact.missing == [] and result.artifact.conflicts == ["old"]
    assert models.asked == {"f8": 1, "f9": 1}


def test_decisions_are_stored_in_order(database):
    for kind in ("schedule", "failure"):
        database.save_decision(
            "run", Decision(kind, {"a": 1}, {"b": 2}, "model", "2026-12-03T00:00:00+00:00")
        )
    assert [d.kind for d in database.get_decisions("run")] == ["schedule", "failure"]
