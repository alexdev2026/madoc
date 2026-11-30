"""OrchestratorCore state machine and failure policies."""

from __future__ import annotations

import random

import pytest

from helpers import cid, fid
from madoc.contracts.agents import (
    ContextOverflowError,
    FatalAgentError,
    InvalidOutputError,
    TransientAgentError,
)
from madoc.orchestration.core import FAILURE_TERMINAL, TERMINAL, OrchestratorCore, TaskState, TaskStatus
from madoc.orchestration.errors import ContextLimitReached, IllegalTransition
from madoc.orchestration.plan import build_plan
from madoc.testing.builders import make_index, random_dag

S = TaskStatus


def W(repo_id, path):
    return f"worker:{fid(repo_id, path)}"


def WR(repo_id, path, q):
    return f"writer:{cid(repo_id, path, q)}"


@pytest.fixture
def diamond(repo, cfg, counter):
    def make(**kw):
        config = cfg(**kw)
        return OrchestratorCore(build_plan(repo("diamond"), config, counter), config)
    return make


def run_ok(core, task_id):
    core.start(task_id)
    return core.succeed(task_id)


def test_fresh_core_only_roots_ready(diamond):
    core = diamond()
    assert [t.task_id for t in core.ready_tasks()] == [W("diamond", "base.py")]
    assert core.status(W("diamond", "top.py")) is S.PENDING
    assert core.counts()[S.PENDING] == 7 and set(core.counts()) == set(TaskStatus)


def test_succeed_returns_newly_ready_in_priority_order(diamond):
    core = diamond()
    newly = run_ok(core, W("diamond", "base.py"))
    assert newly == [W("diamond", "left.py"), W("diamond", "right.py"), WR("diamond", "base.py", "root")]
    assert core.state(W("diamond", "base.py")) == TaskState(S.SUCCEEDED, attempts=1)


def test_illegal_transitions(diamond):
    core = diamond()
    with pytest.raises(IllegalTransition):
        core.start(W("diamond", "top.py"))  # PENDING, deps not done
    with pytest.raises(IllegalTransition):
        core.succeed(W("diamond", "base.py"))  # READY, not RUNNING
    core.start(W("diamond", "base.py"))
    with pytest.raises(IllegalTransition):
        core.start(W("diamond", "base.py"))  # already RUNNING
    core.succeed(W("diamond", "base.py"))
    with pytest.raises(IllegalTransition):
        core.fail(W("diamond", "base.py"), TransientAgentError("x"))  # SUCCEEDED


def test_writer_waits_for_whole_cycle_group(repo, cfg, counter):
    config = cfg()
    core = OrchestratorCore(build_plan(repo("cycle"), config, counter), config)
    ping = WR("cycle", "a.py", "ping")
    run_ok(core, W("cycle", "a.py"))
    assert core.status(ping) is S.PENDING
    run_ok(core, W("cycle", "b.py"))
    assert core.status(ping) is S.READY


@pytest.mark.parametrize("err", [TransientAgentError("t"), InvalidOutputError("i")])
def test_retryable_errors_until_attempts_exhausted(diamond, err):
    core = diamond(max_attempts=3)
    t = W("diamond", "base.py")
    for attempt in (1, 2):
        core.start(t)
        assert core.fail(t, err) is S.READY
        assert core.state(t).attempts == attempt
    core.start(t)
    assert core.fail(t, err) is S.FAILED
    st = core.state(t)
    assert st.attempts == 3 and st.last_error.startswith(type(err).__name__)


@pytest.mark.parametrize("err,status", [
    (FatalAgentError("f"), S.FAILED),
    (RuntimeError("bug"), S.FAILED),
    (ContextLimitReached("c"), S.CONTEXT_LIMIT),
    (ContextOverflowError("o"), S.CONTEXT_LIMIT),
])
def test_non_retryable_errors(diamond, err, status):
    core = diamond()
    t = W("diamond", "base.py")
    core.start(t)
    assert core.fail(t, err) is status


def test_degrade_policy_releases_dependents(diamond):
    core = diamond(failure_policy="degrade")
    base = W("diamond", "base.py")
    core.start(base)
    core.fail(base, FatalAgentError("x"))
    ready = {t.task_id for t in core.ready_tasks()}
    assert ready == {W("diamond", "left.py"), W("diamond", "right.py"), WR("diamond", "base.py", "root")}


def test_block_policy_blocks_transitive_dependents(diamond):
    core = diamond(failure_policy="block")
    base = W("diamond", "base.py")
    core.start(base)
    core.fail(base, FatalAgentError("x"))
    assert core.is_finished()
    assert core.counts()[S.BLOCKED] == 8 - 1  # 4 workers + 4 writers, all but base
    assert core.ready_tasks() == []


def test_block_policy_only_blocks_the_failed_branch(diamond):
    core = diamond(failure_policy="block")
    run_ok(core, W("diamond", "base.py"))
    left = W("diamond", "left.py")
    core.start(left)
    core.fail(left, FatalAgentError("x"))
    assert core.status(W("diamond", "top.py")) is S.BLOCKED
    assert core.status(WR("diamond", "left.py", "left")) is S.BLOCKED
    assert core.status(W("diamond", "right.py")) is S.READY
    assert core.status(WR("diamond", "base.py", "root")) is S.READY


def test_stop_policy_skips_pending_but_lets_running_finish(diamond):
    core = diamond(failure_policy="stop")
    run_ok(core, W("diamond", "base.py"))
    left, right = W("diamond", "left.py"), W("diamond", "right.py")
    core.start(left)
    core.start(right)
    core.fail(left, FatalAgentError("x"))
    assert core.stopped
    assert core.status(right) is S.RUNNING
    assert core.status(WR("diamond", "base.py", "root")) is S.SKIPPED
    assert core.succeed(right) == []  # nothing new becomes ready
    assert core.is_finished()


def test_resume_from_snapshot(diamond, cfg):
    core = diamond()
    run_ok(core, W("diamond", "base.py"))
    core.start(W("diamond", "left.py"))  # interrupted mid-attempt
    snap = core.snapshot()
    assert snap[W("diamond", "left.py")] == TaskState(S.RUNNING, attempts=1)

    resumed = OrchestratorCore(core.plan, cfg(), snap)
    assert resumed.status(W("diamond", "base.py")) is S.SUCCEEDED
    assert resumed.state(W("diamond", "left.py")) == TaskState(S.READY, attempts=0)
    assert resumed.status(W("diamond", "top.py")) is S.PENDING


def test_resume_rejects_unknown_tasks(diamond, cfg):
    core = diamond()
    with pytest.raises(ValueError):
        OrchestratorCore(core.plan, cfg(), {"worker:nope": TaskState(S.SUCCEEDED, 1)})


def test_stop_policy_does_not_retry(diamond):
    core = diamond(failure_policy="stop", max_attempts=3)
    run_ok(core, W("diamond", "base.py"))
    left, right = W("diamond", "left.py"), W("diamond", "right.py")
    core.start(left)
    core.start(right)
    core.fail(left, FatalAgentError("x"))
    assert core.fail(right, TransientAgentError("t")) is S.FAILED
    assert core.is_finished()


def test_reset_failed(diamond):
    core = diamond(failure_policy="block")
    base = W("diamond", "base.py")
    core.start(base)
    core.fail(base, FatalAgentError("x"))
    reset = core.reset_failed()
    assert base in reset and len(reset) == 8
    assert core.state(base) == TaskState(S.READY, attempts=0, last_error=None)
    assert core.status(W("diamond", "top.py")) is S.PENDING


def test_reset_single_succeeded_task(diamond):
    core = diamond()
    base = W("diamond", "base.py")
    run_ok(core, base)
    run_ok(core, WR("diamond", "base.py", "root"))
    core.reset(base)
    assert core.status(base) is S.READY
    assert core.status(W("diamond", "left.py")) is S.PENDING  # was READY
    assert core.status(WR("diamond", "base.py", "root")) is S.SUCCEEDED  # terminal: untouched
    with pytest.raises(IllegalTransition):
        core.reset(W("diamond", "top.py"))


@pytest.mark.parametrize("policy", ["degrade", "block", "stop"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_walk_never_violates_dependencies(cfg, counter, policy, seed):
    """Property test: drive the core with random choices and random outcomes."""
    rng = random.Random(seed)
    idx = make_index(random_dag(60, seed=seed, cycle_pairs=3), functions_per_file=2)
    config = cfg(failure_policy=policy, max_attempts=2)
    core = OrchestratorCore(build_plan(idx, config, counter), config)
    plan = core.plan
    running: list[str] = []
    steps = 0
    while not core.is_finished():
        steps += 1
        assert steps < 10_000
        ready = core.ready_tasks()
        if ready and (not running or rng.random() < 0.6):
            t = rng.choice(ready).task_id
            for d in plan.tasks[t].depends_on:
                assert core.status(d) in TERMINAL
                if policy != "degrade":
                    assert core.status(d) is S.SUCCEEDED
            core.start(t)
            running.append(t)
            continue
        assert running, "core is not finished but nothing is ready or running"
        t = running.pop(rng.randrange(len(running)))
        r = rng.random()
        if r < 0.8:
            core.succeed(t)
        elif r < 0.9:
            core.fail(t, TransientAgentError("t"))
        else:
            core.fail(t, FatalAgentError("f"))
    assert not core.ready_tasks() and not core.running_tasks()
    counts = core.counts()
    assert sum(counts.values()) == len(plan.tasks)
    assert all(core.status(t) in TERMINAL for t in plan.tasks)
    if policy == "degrade":
        assert counts[S.BLOCKED] == counts[S.SKIPPED] == 0
    assert FAILURE_TERMINAL == TERMINAL - {S.SUCCEEDED}
