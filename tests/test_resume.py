"""Stopping and continuing runs (class GPU sessions end; the run must not)."""

from __future__ import annotations

import pytest

from helpers import cid, fid
from madoc.contracts.agents import Agents, FatalAgentError
from madoc.contracts.store import InMemoryArtifactStore
from madoc.orchestration.errors import ResumeMismatch
from madoc.orchestration.executor import run
from madoc.orchestration.journal import RunJournal
from madoc.testing.fakes import CrashAfter, FakeAgentsBundle, SimulatedCrash

W = lambda p: f"worker:{fid('demo', p)}"  # noqa: E731
WR = lambda p, q: f"writer:{cid('demo', p, q)}"  # noqa: E731


def crash_during_writers(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    agents = Agents(worker=b.worker, writer=CrashAfter(b.writer, 1), reducer=b.reducer)
    with pytest.raises(SimulatedCrash):
        run(repo("demo"), cfg(), agents, b.store, journal_path, run_id="r")
    return b.store


def test_resume_after_crash_finishes_without_redoing_work(repo, cfg, journal_path):
    store = crash_during_writers(repo, cfg, journal_path)
    b2 = FakeAgentsBundle(store=store)
    s = run(repo("demo"), cfg(), b2.agents(), store, journal_path, run_id="r", resume=True)
    assert s.finished
    assert b2.worker.calls == []
    assert b2.writer.task_ids() == [WR("processor.py", "process"), WR("main.py", "run")]
    j = RunJournal(journal_path)
    assert len(j.docstrings("r")) == 3
    assert j.get_run("r").status == "finished"
    assert j.load_task_states("r")[WR("processor.py", "process")].attempts == 1  # interrupted attempt not counted


def test_resume_after_crash_during_workers(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    agents = Agents(worker=CrashAfter(b.worker, 1), writer=b.writer, reducer=b.reducer)
    with pytest.raises(SimulatedCrash):
        run(repo("demo"), cfg(), agents, b.store, journal_path, run_id="r")
    b2 = FakeAgentsBundle(store=b.store)
    run(repo("demo"), cfg(), b2.agents(), b.store, journal_path, run_id="r", resume=True)
    assert b2.worker.task_ids() == [W("processor.py"), W("main.py")]


def test_resume_requires_run_id(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    with pytest.raises(ValueError):
        run(repo("demo"), cfg(), b.agents(), b.store, journal_path, resume=True)


def test_resume_refuses_a_different_plan(repo, cfg, journal_path):
    crash_during_writers(repo, cfg, journal_path)
    b = FakeAgentsBundle()
    with pytest.raises(ResumeMismatch):
        run(repo("demo"), cfg(writer_call_depth=1), b.agents(), b.store, journal_path, run_id="r", resume=True)
    with pytest.raises(ResumeMismatch):
        run(repo("diamond"), cfg(), b.agents(), b.store, journal_path, run_id="r", resume=True)


def test_resume_may_change_timing_settings(repo, cfg, journal_path):
    store = crash_during_writers(repo, cfg, journal_path)
    b2 = FakeAgentsBundle(store=store)
    s = run(repo("demo"), cfg(max_concurrency=4, retry_backoff_s=0.5), b2.agents(), store, journal_path,
            run_id="r", resume=True)
    assert s.finished


def test_resume_repairs_missing_artifacts(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    run(repo("demo"), cfg(), b.agents(), b.store, journal_path, run_id="r")
    empty = InMemoryArtifactStore()  # e.g. the Qdrant volume was lost
    b2 = FakeAgentsBundle(store=empty)
    run(repo("demo"), cfg(), b2.agents(), empty, journal_path, run_id="r", resume=True)
    assert sorted(b2.worker.task_ids()) == sorted([W("utils.py"), W("processor.py"), W("main.py")])
    assert b2.writer.calls == []  # docstrings already in the journal
    assert len(empty.file_ids()) == 3


def test_resume_finished_run_is_a_no_op(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    run(repo("demo"), cfg(), b.agents(), b.store, journal_path, run_id="r")
    b2 = FakeAgentsBundle(store=b.store)
    s = run(repo("demo"), cfg(), b2.agents(), b.store, journal_path, run_id="r", resume=True)
    assert s.finished and b2.worker.calls == [] and b2.writer.calls == []


def test_retry_failed_on_resume(repo, cfg, journal_path):
    b = FakeAgentsBundle(worker_script={W("utils.py"): [FatalAgentError("x")]})
    s1 = run(repo("demo"), cfg(), b.agents(), b.store, journal_path, run_id="r")
    assert s1.status_counts["failed"] == 1
    b2 = FakeAgentsBundle(store=b.store)
    s2 = run(repo("demo"), cfg(), b2.agents(), b.store, journal_path, run_id="r", resume=True, retry_failed=True)
    assert b2.worker.task_ids() == [W("utils.py")]
    assert s2.status_counts["succeeded"] == 6


def test_new_run_with_existing_id_is_rejected(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    run(repo("demo"), cfg(), b.agents(), b.store, journal_path, run_id="r")
    with pytest.raises(ValueError):
        run(repo("demo"), cfg(), b.agents(), b.store, journal_path, run_id="r")
