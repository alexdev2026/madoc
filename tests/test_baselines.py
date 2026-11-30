"""Baselines share targets, writer, budgets, executor and metrics with MADoc-D;
only the context differs. These tests guard the fairness of the comparison."""

from __future__ import annotations

from helpers import cid, fid
from madoc.contracts.tokens import HeuristicTokenCounter
from madoc.orchestration.executor import run
from madoc.orchestration.journal import RunJournal
from madoc.orchestration.metrics import common_successful_components
from madoc.testing.fakes import FakeAgentsBundle

D = lambda p, q=None: cid("demo", p, q) if q else fid("demo", p)  # noqa: E731


def go(repo, config, journal_path, run_id):
    b = FakeAgentsBundle()
    s = run(repo("demo"), config, b.agents(), b.store, journal_path, run_id=run_id)
    return b, s


def test_baseline_1(repo, cfg, journal_path):
    b, s = go(repo, cfg(mode="baseline_1"), journal_path, "b1")
    assert s.finished and b.worker.calls == [] and b.reducer.calls == []
    for call in b.writer.calls:
        assert [(i.kind, i.ref) for i in call.request.context] == [("target_source", call.request.component_id)]
    assert len(RunJournal(journal_path).docstrings("b1")) == 3
    assert s.artifact_reuse == {}


def test_baseline_2(repo, cfg, journal_path):
    b, s = go(repo, cfg(mode="baseline_2"), journal_path, "b2")
    [call] = b.writer.calls_for(f"writer:{D('processor.py', 'process')}")
    assert [(i.kind, i.ref) for i in call.request.context] == [
        ("target_source", D("processor.py", "process")),
        ("dependency_source", D("utils.py")),
        ("dependency_source", D("processor.py")),
    ]
    assert b.worker.calls == [] and b.reducer.calls == []


def test_baseline_2_counts_context_failures_instead_of_truncating(repo, cfg, tmp_path):
    idx = repo("demo")
    c = HeuristicTokenCounter()
    run_need = c.count(idx.component_source(D("main.py", "run"))) + sum(
        c.count(idx.files[D(p)].source) for p in ("utils.py", "processor.py", "main.py"))
    budget = run_need - 1
    overhead, out = 1024, 1024
    config_kw = dict(context_window=budget + overhead + out, prompt_overhead_tokens=overhead, writer_output_tokens=out)
    b1_need = max(c.count(idx.component_source(x.component_id)) for x in idx.eligible_components())
    assert b1_need < budget

    j = tmp_path / "j.sqlite"
    _, s2 = go(repo, cfg(mode="baseline_2", **config_kw), j, "b2")
    _, s1 = go(repo, cfg(mode="baseline_1", **config_kw), j, "b1")
    assert s2.context_limits >= 1 and s2.status_counts["context_limit"] == s2.context_limits
    assert s1.context_limits == 0
    journal = RunJournal(j)
    assert D("main.py", "run") not in journal.docstrings("b2")
    common = common_successful_components(journal, ["b2", "b1"])
    assert common == set(journal.docstrings("b2")) & set(journal.docstrings("b1"))
    assert D("utils.py", "clean_data") in common and D("main.py", "run") not in common


def test_modes_have_distinct_config_hashes(cfg):
    hashes = {cfg(mode=m).config_hash() for m in ("madoc_d", "baseline_1", "baseline_2")}
    assert len(hashes) == 3
