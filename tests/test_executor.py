"""End-to-end runs with fake agents: ordering, concurrency, retries, failure
policies, context limits, reduction, MADoc-R guard, determinism."""

from __future__ import annotations

import dataclasses

import pytest

from helpers import cid, fid
from madoc.contracts.agents import (
    AgentOutput,
    Agents,
    ContextOverflowError,
    DocstringResult,
    FatalAgentError,
    SemanticArtifact,
    TransientAgentError,
)
from madoc.contracts.agents import ComponentSemantics
from madoc.contracts.repo import RepoIndex
from madoc.orchestration import render
from madoc.orchestration.executor import run
from madoc.orchestration.journal import RunJournal
from madoc.orchestration.plan import TaskKind, build_plan
from madoc.testing.builders import make_index
from madoc.testing.fakes import CrashAfter, FakeAgentsBundle, SimulatedCrash

W = lambda r, p: f"worker:{fid(r, p)}"  # noqa: E731
WR = lambda r, p, q: f"writer:{cid(r, p, q)}"  # noqa: E731


def go(index, config, bundle, journal_path, **kw):
    kw.setdefault("run_id", "r")
    return run(index, config, bundle.agents(), bundle.store, journal_path, **kw)


def call_sequence(bundle):
    calls = bundle.worker.calls + bundle.writer.calls
    return [c.task_id for c in sorted(calls, key=lambda c: c.started)]


def states(journal_path, run_id="r"):
    j = RunJournal(journal_path)
    try:
        return j.load_task_states(run_id)
    finally:
        j.close()


def docstrings(journal_path, run_id="r"):
    j = RunJournal(journal_path)
    try:
        return j.docstrings(run_id)
    finally:
        j.close()


# ------------------------------------------------------------------ happy path


def test_demo_end_to_end(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    s = go(repo("demo"), cfg(), b, journal_path)
    assert s.finished and not s.stopped
    assert s.status_counts["succeeded"] == 6 and sum(s.status_counts.values()) == 6
    assert s.by_kind["worker"]["succeeded"] == 3 and s.by_kind["writer"]["succeeded"] == 3
    assert call_sequence(b) == [
        W("demo", "utils.py"), W("demo", "processor.py"), W("demo", "main.py"),
        WR("demo", "utils.py", "clean_data"), WR("demo", "processor.py", "process"), WR("demo", "main.py", "run")]
    assert docstrings(journal_path) == {
        cid("demo", "utils.py", "clean_data"): "Docstring for clean_data.",
        cid("demo", "processor.py", "process"): "Docstring for process.",
        cid("demo", "main.py", "run"): "Docstring for run.",
    }
    assert b.store.file_ids() == sorted(fid("demo", p) for p in ("main.py", "processor.py", "utils.py"))
    assert s.usage.llm_calls == 6
    assert (s.retries, s.reductions, s.context_limits, s.policy_fallbacks) == (0, 0, 0, 0)
    assert s.artifact_reuse == {fid("demo", "utils.py"): 3, fid("demo", "processor.py"): 2, fid("demo", "main.py"): 0}
    j = RunJournal(journal_path)
    assert j.get_run("r").status == "finished"
    assert len(j.attempts("r")) == 6
    assert all(a["manifest"] is not None for a in j.attempts("r"))


def test_dependencies_respected_under_concurrency(repo, cfg, counter, journal_path):
    idx = repo("itsdangerous")
    config = cfg(max_concurrency=4)
    plan = build_plan(idx, config, counter)
    b = FakeAgentsBundle(delay_s=0.005)
    s = go(idx, config, b, journal_path)
    assert s.finished and s.status_counts["succeeded"] == len(plan.tasks)
    for call in b.worker.calls:
        f = call.request.file_id
        needed = {d for d in plan.file_graph[f] if plan.group_of(d) != plan.group_of(f)}
        assert needed <= set(call.store_file_ids), call.task_id
    for call in b.writer.calls:
        assert call.request.component.file_id in call.store_file_ids
    assert b.tracker.max_seen <= 4
    assert set(docstrings(journal_path)) == {c.component_id for c in idx.eligible_components()}


def test_concurrency_is_used_and_capped(repo, cfg, journal_path):
    b = FakeAgentsBundle(delay_s=0.05)
    go(repo("diamond"), cfg(max_concurrency=2), b, journal_path)
    assert b.tracker.max_seen == 2


def test_writers_overlap_with_workers(repo, cfg, journal_path):
    b = FakeAgentsBundle(delay_s=0.03)
    go(repo("demo"), cfg(max_concurrency=2), b, journal_path)
    assert min(c.started for c in b.writer.calls) < max(c.finished for c in b.worker.calls)


def test_zero_target_worker_runs(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    s = go(repo("reexport"), cfg(), b, journal_path)
    [consts] = b.worker.calls_for(W("reexport", "pkg/consts.py"))
    assert consts.request.target_component_ids == ()
    assert s.finished and s.status_counts["failed"] == 0


# ------------------------------------------------------------------ retries


def test_transient_retry_with_backoff(repo, cfg, journal_path):
    t = W("demo", "utils.py")
    b = FakeAgentsBundle(worker_script={t: [TransientAgentError("a"), TransientAgentError("b")]})
    sleeps: list[float] = []
    s = go(repo("demo"), cfg(max_attempts=3, retry_backoff_s=1.0), b, journal_path, sleep=sleeps.append)
    assert s.finished and s.retries == 2
    assert states(journal_path)[t].attempts == 3
    assert sorted(sleeps) == [1.0, 2.0]
    j = RunJournal(journal_path)
    assert [a["outcome"] for a in j.attempts("r", t)] == ["retry", "retry", "succeeded"]


def _omit(req):
    return AgentOutput(SemanticArtifact(req.file_id, "purpose", ()))


def test_incomplete_artifact_retried(repo, cfg, journal_path):
    t = W("demo", "processor.py")
    b = FakeAgentsBundle(worker_script={t: [_omit, _omit]})
    go(repo("demo"), cfg(max_attempts=3), b, journal_path)
    assert states(journal_path)[t].attempts == 3
    assert b.store.get_artifact(fid("demo", "processor.py")).component(cid("demo", "processor.py", "process"))


def test_incomplete_artifact_accepted_on_final_attempt_and_flagged(repo, cfg, journal_path):
    t = W("demo", "processor.py")
    b = FakeAgentsBundle(worker_script={t: [_omit, _omit, _omit]})
    s = go(repo("demo"), cfg(max_attempts=3), b, journal_path)
    art = b.store.get_artifact(fid("demo", "processor.py"))
    assert art.metadata["missing_components"] == [cid("demo", "processor.py", "process")]
    assert s.status_counts["succeeded"] == 6
    [wcall] = b.writer.calls_for(WR("demo", "processor.py", "process"))
    assert ("component_semantics", cid("demo", "processor.py", "process")) not in {
        (i.kind, i.ref) for i in wcall.request.context}


def test_bad_docstring_retried(repo, cfg, journal_path):
    t = WR("demo", "processor.py", "process")
    bad = lambda r: AgentOutput(DocstringResult(r.component_id, 'bad """ text'))  # noqa: E731
    b = FakeAgentsBundle(writer_script={t: [bad]})
    go(repo("demo"), cfg(), b, journal_path)
    assert states(journal_path)[t].attempts == 2
    assert docstrings(journal_path)[cid("demo", "processor.py", "process")] == "Docstring for process."


def test_context_overflow_shrinks_once_without_consuming_an_attempt(repo, cfg, journal_path):
    t = WR("demo", "processor.py", "process")
    b = FakeAgentsBundle(writer_script={t: [ContextOverflowError("too long")]})
    s = go(repo("demo"), cfg(), b, journal_path)
    assert len(b.writer.calls_for(t)) == 2
    assert states(journal_path)[t].attempts == 1
    assert s.context_limits == 0


def test_second_context_overflow_is_context_limit(repo, cfg, journal_path):
    t = WR("demo", "processor.py", "process")
    b = FakeAgentsBundle(writer_script={t: [ContextOverflowError("a"), ContextOverflowError("b")]})
    s = go(repo("demo"), cfg(), b, journal_path)
    assert states(journal_path)[t].status.value == "context_limit"
    assert s.context_limits == 1 and s.finished
    assert cid("demo", "processor.py", "process") not in docstrings(journal_path)


def test_unexpected_agent_exception_fails_task_not_run(repo, cfg, journal_path):
    t = WR("demo", "processor.py", "process")
    b = FakeAgentsBundle(writer_script={t: [RuntimeError("bug in agent")]})
    s = go(repo("demo"), cfg(), b, journal_path)
    assert s.finished and s.status_counts["failed"] == 1 and s.status_counts["succeeded"] == 5


# ------------------------------------------------------------------ failure policies


def test_degrade_policy_end_to_end(repo, cfg, journal_path):
    b = FakeAgentsBundle(worker_script={W("demo", "utils.py"): [FatalAgentError("x")]})
    s = go(repo("demo"), cfg(failure_policy="degrade"), b, journal_path)
    assert s.finished and s.status_counts["failed"] == 1 and s.status_counts["succeeded"] == 5
    [proc] = b.worker.calls_for(W("demo", "processor.py"))
    assert proc.request.missing_dependencies == (fid("demo", "utils.py"),)
    [clean] = b.writer.calls_for(WR("demo", "utils.py", "clean_data"))
    assert clean.request.missing_dependencies == (fid("demo", "utils.py"),)
    assert len(docstrings(journal_path)) == 3


def test_block_policy_end_to_end(repo, cfg, journal_path):
    b = FakeAgentsBundle(worker_script={W("demo", "utils.py"): [FatalAgentError("x")]})
    s = go(repo("demo"), cfg(failure_policy="block"), b, journal_path)
    assert s.finished and not s.stopped
    assert (s.status_counts["failed"], s.status_counts["blocked"]) == (1, 5)
    assert b.writer.calls == [] and docstrings(journal_path) == {}


def test_stop_policy_end_to_end(repo, cfg, journal_path):
    b = FakeAgentsBundle(worker_script={W("demo", "utils.py"): [FatalAgentError("x")]})
    s = go(repo("demo"), cfg(failure_policy="stop"), b, journal_path)
    assert s.stopped and s.status_counts["skipped"] == 5
    assert RunJournal(journal_path).get_run("r").status == "stopped"


# ------------------------------------------------------------------ context limits / reduction


def test_oversized_chunk_is_context_limit_without_an_agent_call(repo, cfg, counter, journal_path):
    idx = repo("oversized")
    config = cfg(context_window=4096, prompt_overhead_tokens=48, worker_output_tokens=48, worker_source_fraction=0.25)
    plan = build_plan(idx, config, counter)
    [oversized] = [t for t in plan.tasks.values() if t.kind is TaskKind.WORKER and t.chunk.oversized]
    b = FakeAgentsBundle()
    s = go(idx, config, b, journal_path)
    assert oversized.task_id not in b.worker.task_ids()
    st = states(journal_path)
    assert st[oversized.task_id].status.value == "context_limit"
    assert st[f"combine:{fid('oversized', 'big.py')}"].status.value == "succeeded"
    art = b.store.get_artifact(fid("oversized", "big.py"))
    assert art.metadata["missing_components"] == [cid("oversized", "big.py", "huge_function")]
    assert s.context_limits == 1 and s.finished
    assert set(docstrings(journal_path)) == {c.component_id for c in idx.eligible_components()}


def _fan_in_index() -> RepoIndex:
    """b.py::f0 calls all 80 functions of a.py: its tier-1 context cannot fit."""
    idx = make_index({"a.py": [], "b.py": ["a.py"]}, functions_per_file={"a.py": 80, "b.py": 1})
    target = idx.components["syn::b.py::f0"]
    fan = dataclasses.replace(target, calls=tuple(sorted(f"syn::a.py::f{i}" for i in range(80))))
    return dataclasses.replace(idx, components={**idx.components, fan.component_id: fan})


def test_writer_context_reduced_when_tier1_does_not_fit(cfg, counter, journal_path):
    config = cfg(context_window=8192, prompt_overhead_tokens=256, worker_output_tokens=256, writer_output_tokens=6656)
    # preconditions with the pinned render formats: tier 0 fits, tier 1 cannot
    idx = _fan_in_index()
    t0 = counter.count(idx.component_source("syn::b.py::f0")) + counter.count(
        render.metadata_text([idx.components["syn::b.py::f0"]]))
    assert t0 + 100 < config.writer_input_budget == 1280
    t1 = sum(counter.count(render.semantics_text(ComponentSemantics(
        f"syn::a.py::f{i}", {"behavior": f"Behavior of syn::a.py::f{i}", "n_context_items": 3}))) for i in range(80))
    assert t1 > config.writer_input_budget
    b = FakeAgentsBundle()
    s = go(_fan_in_index(), config, b, journal_path)
    assert s.finished and s.reductions == 1 and len(b.reducer.calls) == 1
    j = RunJournal(journal_path)
    [att] = j.attempts("r", "writer:syn::b.py::f0")
    assert att["manifest"]["reduced"] is True
    [wcall] = b.writer.calls_for("writer:syn::b.py::f0")
    assert "reduced" in {i.kind for i in wcall.request.context}


def test_no_reducer_means_context_limit(cfg, journal_path):
    config = cfg(context_window=8192, prompt_overhead_tokens=256, worker_output_tokens=256, writer_output_tokens=6656)
    b = FakeAgentsBundle()
    s = run(_fan_in_index(), config, b.agents(with_reducer=False), b.store, journal_path, run_id="r")
    assert s.context_limits == 1 and s.finished
    assert "syn::b.py::f0" not in docstrings(journal_path)


# ------------------------------------------------------------------ MADoc-R guard


class BadScheduler:
    name = "bad"

    def select(self, ready, slots, view):
        return ["not-a-task"]


class ReverseScheduler:
    name = "reverse"

    def select(self, ready, slots, view):
        return [t.task_id for t in reversed(ready)][:slots]


class EmptyContext:
    name = "empty"

    def select(self, task, candidates, budget):
        return []


def test_guard_falls_back_and_run_still_completes(repo, cfg, journal_path, tmp_path):
    ref = FakeAgentsBundle()
    go(repo("demo"), cfg(), ref, tmp_path / "ref.sqlite")
    b = FakeAgentsBundle()
    s = go(repo("demo"), cfg(), b, journal_path, policy=BadScheduler(), context_policy=EmptyContext())
    assert s.finished and s.policy_fallbacks >= 6 + 6  # every scheduling step and every context choice
    assert docstrings(journal_path) == docstrings(tmp_path / "ref.sqlite")


def test_valid_alternative_policy_is_used(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    s = go(repo("diamond"), cfg(), b, journal_path, policy=ReverseScheduler())
    assert s.finished and s.policy_fallbacks == 0
    seq = call_sequence(b)
    # after base, ReverseScheduler picks the LOWEST-priority ready task: the writer for root
    assert seq[:2] == [W("diamond", "base.py"), WR("diamond", "base.py", "root")]


# ------------------------------------------------------------------ determinism / crashes


def test_repeat_runs_are_identical(repo, cfg, tmp_path):
    seqs, docs, manifests = [], [], []
    for i in range(2):
        b = FakeAgentsBundle()
        p = tmp_path / f"j{i}.sqlite"
        go(repo("itsdangerous"), cfg(), b, p)
        seqs.append(call_sequence(b))
        docs.append(docstrings(p))
        manifests.append([(a["task_id"], a["manifest"]) for a in RunJournal(p).attempts("r")])
    assert seqs[0] == seqs[1] and docs[0] == docs[1] and manifests[0] == manifests[1]


def test_simulated_crash_propagates_and_marks_run_interrupted(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    agents = Agents(worker=b.worker, writer=CrashAfter(b.writer, 1), reducer=b.reducer)
    with pytest.raises(SimulatedCrash):
        run(repo("demo"), cfg(), agents, b.store, journal_path, run_id="r")
    assert RunJournal(journal_path).get_run("r").status == "interrupted"
