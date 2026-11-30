from __future__ import annotations

import pytest

from madoc.contracts.agents import Usage
from madoc.orchestration.context import ContextManifest
from madoc.orchestration.core import TaskState, TaskStatus
from madoc.orchestration.errors import ResumeMismatch
from madoc.orchestration.journal import RunJournal

RUN = dict(mode="madoc_d", plan_hash="p1", index_hash="i1", config_hash="c1")


def test_runs(journal_path):
    j = RunJournal(journal_path)
    j.create_run("r1", **RUN)
    info = j.get_run("r1")
    assert (info.run_id, info.mode, info.plan_hash, info.status) == ("r1", "madoc_d", "p1", "running")
    with pytest.raises(ValueError):
        j.create_run("r1", **RUN)
    assert j.get_run("nope") is None
    j.set_run_status("r1", "finished")
    assert j.get_run("r1").status == "finished"


def test_check_resumable(journal_path):
    j = RunJournal(journal_path)
    j.create_run("r1", **RUN)
    assert j.check_resumable("r1", plan_hash="p1").run_id == "r1"
    with pytest.raises(ResumeMismatch, match="plan"):
        j.check_resumable("r1", plan_hash="p2")
    with pytest.raises(ResumeMismatch):
        j.check_resumable("ghost", plan_hash="p1")


def test_state_attempts_docstrings_survive_reopen(journal_path):
    j = RunJournal(journal_path)
    j.create_run("r1", **RUN)
    j.save_task_state("r1", "worker:a", TaskState(TaskStatus.RUNNING, 1))
    j.save_task_state("r1", "worker:a", TaskState(TaskStatus.SUCCEEDED, 1))
    j.save_task_state("r1", "writer:b", TaskState(TaskStatus.FAILED, 3, "FatalAgentError: x"))
    m = ContextManifest("worker:a", (("target_source", "a", 0, 10),), (), False, None, (), 10)
    j.record_attempt("r1", "worker:a", 1, outcome="succeeded", error=None, usage=Usage(10, 5, 1, 0.5), manifest=m)
    j.record_attempt("r1", "writer:b", 1, outcome="retry", error="TransientAgentError: t", usage=Usage(), manifest=None)
    j.save_docstring("r1", "a::f", "Doc.")
    j.save_docstring("r1", "a::f", "Doc v2.")  # upsert
    j.close()

    j2 = RunJournal(journal_path)
    assert j2.load_task_states("r1") == {
        "worker:a": TaskState(TaskStatus.SUCCEEDED, 1),
        "writer:b": TaskState(TaskStatus.FAILED, 3, "FatalAgentError: x"),
    }
    rows = j2.attempts("r1")
    assert [(r["task_id"], r["attempt"], r["outcome"]) for r in rows] == [
        ("worker:a", 1, "succeeded"), ("writer:b", 1, "retry")]
    assert rows[0]["input_tokens"] == 10 and rows[0]["llm_calls"] == 1
    assert rows[0]["manifest"]["included"][0][1] == "a" and rows[1]["manifest"] is None
    assert j2.attempts("r1", "writer:b")[0]["error"] == "TransientAgentError: t"
    assert j2.docstrings("r1") == {"a::f": "Doc v2."}


def test_runs_are_isolated(journal_path):
    j = RunJournal(journal_path)
    j.create_run("r1", **RUN)
    j.create_run("r2", **RUN)
    j.save_docstring("r1", "a::f", "one")
    assert j.docstrings("r2") == {}


def test_partials_round_trip(journal_path):
    from madoc.contracts.agents import ComponentSemantics, SemanticArtifact

    j = RunJournal(journal_path)
    j.create_run("r1", **RUN)
    art = SemanticArtifact("x::a.py", "p", (ComponentSemantics("x::a.py::f", {"k": [1, 2]}),),
                           uncertainties=("u",), partial=True, chunk_index=2, metadata={"m": 1})
    j.save_partial("r1", "worker:x::a.py#chunk2", art)
    j.close()
    assert RunJournal(journal_path).load_partial("r1", "worker:x::a.py#chunk2") == art
    assert RunJournal(journal_path).load_partial("r1", "worker:x::a.py#chunk0") is None
