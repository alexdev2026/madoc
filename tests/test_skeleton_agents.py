"""Skeleton agents pass their conformance kits and run end to end over HTTP."""

from __future__ import annotations

import pytest

from madoc.contracts.agents import Agents
from madoc.contracts.store import InMemoryArtifactStore
from madoc.orchestration.executor import run
from madoc.orchestration.journal import RunJournal
from madoc.skeletons.agents import SkeletonReducer, SkeletonWorker, SkeletonWriter
from madoc.testing.conformance import check_reducer, check_worker, check_writer
from madoc.testing.mock_llm import MockLLMServer


@pytest.fixture
def llm():
    with MockLLMServer() as server:
        yield server


def test_skeleton_agents_conform(llm):
    kw = dict(base_url=llm.base_url, model="mock-model")
    for report in (check_worker(SkeletonWorker(**kw)), check_writer(SkeletonWriter(**kw)),
                   check_reducer(SkeletonReducer(**kw))):
        report.assert_ok()
        assert not any("describe" in n for n in report.notes)


def test_worker_asks_for_every_target_in_the_schema(llm):
    w = SkeletonWorker(base_url=llm.base_url)
    check_worker(w)
    schemas = [r["response_format"]["json_schema"]["schema"] for r in llm.requests]
    assert all(s["properties"]["components"]["required"] for s in schemas[:1])
    assert any("part 1 of" in r["messages"][1]["content"] for r in llm.requests)  # chunk requests


def test_end_to_end_madoc_d_over_http(repo, cfg, journal_path, llm):
    kw = dict(base_url=llm.base_url, model="mock-model")
    agents = Agents(worker=SkeletonWorker(**kw), writer=SkeletonWriter(**kw), reducer=SkeletonReducer(**kw))
    s = run(repo("itsdangerous"), cfg(max_concurrency=4), agents, InMemoryArtifactStore(), journal_path,
            run_id="r")
    assert s.finished and s.status_counts["succeeded"] == 79 and s.usage.llm_calls == 79
    assert s.usage.input_tokens > 0
    meta = RunJournal(journal_path).meta("r")
    assert meta["agents"]["writer"]["details"]["model"] == "mock-model"


def test_transient_server_errors_are_retried(repo, cfg, journal_path):
    with MockLLMServer(faults=[{"status": 503}, {"status": 503}]) as llm:
        agents = Agents(worker=SkeletonWorker(base_url=llm.base_url), writer=SkeletonWriter(base_url=llm.base_url))
        s = run(repo("demo"), cfg(), agents, InMemoryArtifactStore(), journal_path, run_id="r")
    assert s.finished and s.retries == 2 and s.status_counts["succeeded"] == 6


def test_small_context_window_overflow_is_shrunk_then_limited(repo, cfg, journal_path):
    # the mock rejects prompts over 700 chars: big writer prompts overflow, get shrunk once, then hit the limit
    with MockLLMServer(context_chars=700) as llm:
        agents = Agents(worker=SkeletonWorker(base_url=llm.base_url), writer=SkeletonWriter(base_url=llm.base_url))
        s = run(repo("demo"), cfg(mode="baseline_2"), agents, InMemoryArtifactStore(), journal_path, run_id="r")
    attempts = RunJournal(journal_path).attempts("r")
    assert s.finished and s.context_limits >= 1
    assert any(a["outcome"] == "retry" and "ContextOverflowError" in (a["error"] or "") for a in attempts)
