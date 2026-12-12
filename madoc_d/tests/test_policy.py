"""Decision policies and the guard MADoc-R runs behind."""

from __future__ import annotations

from madoc.contracts.agents import ContextItem
from madoc.orchestration.core import OrchestratorCore
from madoc.orchestration.plan import Task, TaskKind, build_plan
from madoc.orchestration.policy import (
    DeterministicPolicy,
    GuardedContextPolicy,
    GuardedSchedulingPolicy,
    is_valid_context,
    is_valid_schedule,
)

READY = [Task(f"t{i}", TaskKind.WORKER, ()) for i in range(4)]


class Fixed:
    name = "fixed"

    def __init__(self, out):
        self.out = out

    def select(self, *args):
        if isinstance(self.out, BaseException):
            raise self.out
        return self.out


def _view(repo, cfg, counter):
    config = cfg()
    return OrchestratorCore(build_plan(repo("demo"), config, counter), config)


def test_deterministic_policy_takes_first_slots(repo, cfg, counter):
    assert list(DeterministicPolicy().select(READY, 2, _view(repo, cfg, counter))) == ["t0", "t1"]
    assert list(DeterministicPolicy().select(READY, 9, _view(repo, cfg, counter))) == ["t0", "t1", "t2", "t3"]


def test_is_valid_schedule():
    assert is_valid_schedule(["t2", "t0"], READY, 2)
    assert is_valid_schedule([], [], 2)
    assert is_valid_schedule([], READY, 0)
    assert not is_valid_schedule(["t9"], READY, 2)  # not ready
    assert not is_valid_schedule(["t1", "t1"], READY, 2)  # duplicate
    assert not is_valid_schedule(["t0", "t1", "t2"], READY, 2)  # too many
    assert not is_valid_schedule([], READY, 2)  # idling is not allowed


def test_guarded_scheduling_falls_back(repo, cfg, counter):
    view = _view(repo, cfg, counter)
    good = GuardedSchedulingPolicy(Fixed(["t3"]))
    assert good.select(READY, 2, view) == ["t3"] and good.fallbacks == 0
    bad = GuardedSchedulingPolicy(Fixed(["nope"]))
    assert bad.select(READY, 2, view) == ["t0", "t1"] and bad.fallbacks == 1
    boom = GuardedSchedulingPolicy(Fixed(RuntimeError("llm down")))
    assert boom.select(READY, 1, view) == ["t0"] and boom.fallbacks == 1


C = [ContextItem("target_source", "t", "x" * 30, 0), ContextItem("component_semantics", "a", "x" * 30, 1),
     ContextItem("file_purpose", "f", "x" * 30, 2)]


def test_is_valid_context(counter):
    assert is_valid_context([C[0], C[2]], C, 20, counter)
    assert not is_valid_context([C[1]], C, 100, counter)  # missing tier 0
    assert not is_valid_context([C[0], C[1], C[2]], C, 20, counter)  # over budget
    assert not is_valid_context([C[0], ContextItem("reduced", "z", "", 1)], C, 100, counter)  # invented item
    assert not is_valid_context([C[0], C[0]], C, 100, counter)  # duplicate


def test_guarded_context_policy(counter):
    task = Task("t", TaskKind.WRITER, ())
    ok = GuardedContextPolicy(Fixed([C[0]]), counter)
    assert ok.select(task, C, 100) == [C[0]] and ok.fallbacks == 0
    bad = GuardedContextPolicy(Fixed([C[1]]), counter)
    assert bad.select(task, C, 100) is None and bad.fallbacks == 1
    boom = GuardedContextPolicy(Fixed(ValueError("x")), counter)
    assert boom.select(task, C, 100) is None and boom.fallbacks == 1
