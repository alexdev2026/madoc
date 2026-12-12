"""Run identity, sessions, persisted summaries and the extended exports."""

from __future__ import annotations

import json

import pytest

from helpers import cid
from madoc.contracts.agents import Agents, Usage
from madoc.orchestration.executor import run
from madoc.orchestration.journal import RunJournal
from madoc.orchestration.metrics import export_run
from madoc.testing.fakes import CrashAfter, FakeAgentsBundle, FakeWriter, SimulatedCrash


class DescribedWriter(FakeWriter):
    def describe(self):
        return {"model": "qwen-test", "temperature": 0.0, "prompt_version": "w1"}


class Reverse:
    name = "reverse-llm"
    usage = Usage(100, 10, 3, 1.5)

    def select(self, ready, slots, view):
        return [t.task_id for t in reversed(ready)][:slots]


def test_identity_and_summary_are_recorded(repo, cfg, journal_path):
    b = FakeAgentsBundle()
    agents = Agents(worker=b.worker, writer=DescribedWriter(store=b.store), reducer=b.reducer)
    s = run(repo("demo"), cfg(), agents, b.store, journal_path, run_id="r", policy=Reverse())
    assert s.system == "madoc_r" and s.policy_decisions >= 6
    j = RunJournal(journal_path)
    meta = j.meta("r")
    assert meta["system"] == "madoc_r"
    assert meta["agents"]["writer"]["details"]["model"] == "qwen-test"
    assert meta["agents"]["worker"]["class"].endswith("FakeWorker")
    assert meta["policies"]["scheduling"]["name"] == "reverse-llm" and meta["policies"]["context"] is None
    assert meta["config"]["max_attempts"] == 3
    assert meta["summary"]["status_counts"]["succeeded"] == 6
    [sess] = j.sessions("r")
    assert sess["status"] == "finished" and sess["scheduling_decisions"] == s.policy_decisions
    assert sess["scheduling_policy_usage"]["llm_calls"] == 3


@pytest.mark.parametrize("mode", ["madoc_d", "baseline_1"])
def test_deterministic_runs_are_labelled_by_mode(repo, cfg, journal_path, mode):
    b = FakeAgentsBundle()
    assert run(repo("demo"), cfg(mode=mode), b.agents(), b.store, journal_path, run_id="r").system == mode


def test_sessions_across_crash_and_resume(repo, cfg, journal_path, tmp_path):
    b = FakeAgentsBundle()
    agents = Agents(worker=b.worker, writer=CrashAfter(b.writer, 1), reducer=b.reducer)
    with pytest.raises(SimulatedCrash):
        run(repo("demo"), cfg(), agents, b.store, journal_path, run_id="r")
    b2 = FakeAgentsBundle(store=b.store)
    agents2 = Agents(worker=b2.worker, writer=DescribedWriter(store=b.store), reducer=b2.reducer)
    run(repo("demo"), cfg(max_concurrency=3), agents2, b.store, journal_path, run_id="r", resume=True)
    j = RunJournal(journal_path)
    s1, s2 = j.sessions("r")
    assert (s1["status"], s2["status"]) == ("interrupted", "finished")
    assert s2["resume"] and s2["max_concurrency"] == 3
    assert s1["identity_changed"] == [] and s2["identity_changed"] == ["agents"]

    paths = export_run(j, "r", tmp_path / "out", index=repo("demo"),
                       references={cid("demo", "utils.py", "clean_data"): "Strip and lowercase text."})
    info = json.loads(paths["run"].read_text())
    assert info["format_version"] == 1 and info["system"] == "madoc_d" and len(info["sessions"]) == 2
    assert info["summary"]["status_counts"]["succeeded"] == 6
    comps = {c["component_id"]: c for c in map(json.loads, paths["components"].read_text().splitlines())}
    assert comps[cid("demo", "main.py", "run")]["madoc_d_tier1"] == [cid("demo", "processor.py", "process")]
    [ref] = map(json.loads, paths["references"].read_text().splitlines())
    assert ref["reference"] == "Strip and lowercase text."


def test_export_refuses_a_different_index(repo, cfg, journal_path, tmp_path):
    b = FakeAgentsBundle()
    run(repo("demo"), cfg(), b.agents(), b.store, journal_path, run_id="r")
    with pytest.raises(ValueError, match="index hash"):
        export_run(RunJournal(journal_path), "r", tmp_path, index=repo("diamond"))
