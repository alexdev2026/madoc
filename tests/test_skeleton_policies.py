"""Skeleton MADoc-R policies: conformance, labelling, usage, fallbacks."""

from __future__ import annotations

from madoc.contracts.store import InMemoryArtifactStore
from madoc.orchestration.executor import run
from madoc.orchestration.journal import RunJournal
from madoc.skeletons.policies import LLMScheduler, TierCapContextPolicy, WritersFirstScheduler
from madoc.testing.conformance import check_context_policy, check_scheduling_policy
from madoc.testing.fakes import FakeAgentsBundle
from madoc.testing.mock_llm import MockLLMServer


def test_deterministic_skeleton_policies_conform():
    check_scheduling_policy(WritersFirstScheduler()).assert_ok()
    check_context_policy(TierCapContextPolicy()).assert_ok()


def test_llm_scheduler_conforms_and_reports_usage(repo, cfg, journal_path):
    with MockLLMServer() as llm:
        check_scheduling_policy(LLMScheduler(base_url=llm.base_url)).assert_ok()
        pol = LLMScheduler(base_url=llm.base_url)
        b = FakeAgentsBundle()
        s = run(repo("itsdangerous"), cfg(max_concurrency=2), b.agents(), b.store, journal_path, run_id="r",
                policy=pol)
    assert s.finished and s.system == "madoc_r" and s.policy_fallbacks == 0
    [session] = RunJournal(journal_path).sessions("r")
    assert session["scheduling_policy_usage"]["llm_calls"] == pol.usage.llm_calls > 0


def test_llm_scheduler_failures_fall_back_per_decision(repo, cfg, journal_path):
    with MockLLMServer(faults=[{"status": 500}] * 3 + [{"content": '{"task_ids": ["not-ready"]}'}]) as llm:
        b = FakeAgentsBundle()
        s = run(repo("itsdangerous"), cfg(max_concurrency=2), b.agents(), b.store, journal_path, run_id="r",
                policy=LLMScheduler(base_url=llm.base_url))
    assert s.finished and s.policy_fallbacks == 4 and s.status_counts["succeeded"] == 79


def test_tier_cap_drops_deep_context(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    run(repo("demo"), cfg(), b.agents(), InMemoryArtifactStore(), journal_path, run_id="r",
        context_policy=TierCapContextPolicy(max_tier=1))
    for a in RunJournal(journal_path).attempts("r"):
        assert all(tier <= 1 for _, _, tier, _ in a["manifest"]["included"])
