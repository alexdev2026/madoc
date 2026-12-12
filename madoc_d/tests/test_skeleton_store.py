"""The skeleton SQLite store: conformance, namespaces, cross-process resume."""

from __future__ import annotations

from madoc.contracts.agents import Agents
from madoc.orchestration.executor import run
from madoc.skeletons.store import SQLiteArtifactStore
from madoc.testing.conformance import check_store, sample_index
from madoc.testing.fakes import CrashAfter, FakeAgentsBundle, FakeWorker, FakeWriter, SimulatedCrash


def test_conforms_and_is_durable(tmp_path):
    check_store(lambda: SQLiteArtifactStore(tmp_path / "a.sqlite", "ns"), persistent=True).assert_ok()


def test_namespaces_are_isolated(tmp_path):
    from madoc.testing.conformance import _sample_artifact

    a = SQLiteArtifactStore(tmp_path / "a.sqlite", "run-a")
    art = _sample_artifact(sample_index(), "conformance::shapes.py")
    a.put_artifact(art)
    assert SQLiteArtifactStore(tmp_path / "a.sqlite", "run-b").get_artifact(art.file_id) is None
    assert SQLiteArtifactStore(tmp_path / "a.sqlite", "run-a").get_artifact(art.file_id) == art


def test_resume_in_a_new_process_reuses_stored_artifacts(repo, cfg, tmp_path):
    """With a persistent store, resume after a crash does not redo the workers."""
    journal, db = tmp_path / "j.sqlite", tmp_path / "store.sqlite"
    agents = Agents(worker=FakeWorker(), writer=CrashAfter(FakeWriter(), 1))
    try:
        run(repo("demo"), cfg(), agents, SQLiteArtifactStore(db, "r"), journal, run_id="r")
    except SimulatedCrash:
        pass
    fresh = FakeAgentsBundle()  # "next GPU session": new objects, same files
    s = run(repo("demo"), cfg(), fresh.agents(), SQLiteArtifactStore(db, "r"), journal, run_id="r", resume=True)
    assert s.finished and fresh.worker.calls == [] and len(fresh.writer.calls) == 2
