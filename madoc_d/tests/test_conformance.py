"""The conformance kits accept the reference fakes and catch broken implementations."""

from __future__ import annotations

import dataclasses

from madoc.contracts.agents import AgentOutput, ContextItem, DocstringResult, SemanticArtifact, Usage
from madoc.contracts.store import InMemoryArtifactStore
from madoc.interop.index_check import check_index
from madoc.testing.conformance import (
    check_context_policy,
    check_reducer,
    check_scheduling_policy,
    check_store,
    check_worker,
    check_writer,
    sample_index,
)
from madoc.testing.fakes import FakeReducer, FakeWorker, FakeWriter


def test_sample_index_is_valid():
    assert check_index(sample_index()) == []


def test_fakes_conform():
    for report in (check_worker(FakeWorker()), check_writer(FakeWriter()), check_reducer(FakeReducer()),
                   check_store(InMemoryArtifactStore)):
        report.assert_ok()
    assert check_worker(FakeWorker()).stats["chunk_requests"] >= 2


class LazyWorker:
    """Forgets one target and puts a set in its data."""

    def analyze(self, req):
        comps = FakeWorker().analyze(req).value.components[:-1]
        comps = tuple(dataclasses.replace(c, data={"tags": {"a"}}) for c in comps)
        return AgentOutput(SemanticArtifact(req.file_id, "p", comps), Usage(1, 1, 1))


class QuotingWriter:
    def describe(self):
        return {"client": object()}  # not JSON

    def write(self, req):
        if req.component.qualname == "unit_circle":
            raise ConnectionError("server gone")  # untyped error
        return AgentOutput(DocstringResult(req.component_id, 'Has """ inside.'), Usage(1, 1, 1))


class VerboseReducer:
    def reduce(self, req):
        return AgentOutput((ContextItem("reduced", req.target_ref, "x" * (req.budget_tokens * 10), 1),), Usage(1, 1, 1))


class ForgetfulStore(InMemoryArtifactStore):
    def get_artifact(self, file_id):
        art = super().get_artifact(file_id)
        return dataclasses.replace(art, metadata={}) if art else None


def test_broken_implementations_are_reported():
    w = check_worker(LazyWorker())
    assert not w.ok and any("missing" in p for p in w.problems)
    wr = check_writer(QuotingWriter())
    assert any("triple" in p for p in wr.problems) and any("untyped ConnectionError" in p for p in wr.problems)
    assert any("describe()" in p for p in wr.problems)
    assert any("tokens" in p for p in check_reducer(VerboseReducer()).problems)
    assert not check_store(ForgetfulStore).ok


class Reverse:
    name = "reverse"

    def select(self, ready, slots, view):
        return [t.task_id for t in reversed(ready)][:slots]


class Idle:
    name = "idle"

    def select(self, ready, slots, view):
        return []


class AllContext:
    name = "all"

    def select(self, task, candidates, budget):
        return list(candidates)


def test_policy_kits():
    good = check_scheduling_policy(Reverse())
    good.assert_ok()
    assert good.stats["decisions"] > 0 and good.stats["fallback_rate"] == 0
    bad = check_scheduling_policy(Idle())
    assert not bad.ok and bad.stats["fallback_rate"] == 1.0
    check_context_policy(AllContext()).assert_ok()
