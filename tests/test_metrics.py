from __future__ import annotations

import json

from madoc.orchestration.executor import run
from madoc.orchestration.journal import RunJournal
from madoc.orchestration.metrics import export_run
from madoc.testing.fakes import FakeAgentsBundle


def test_export_run(repo, cfg, journal_path, tmp_path):
    config = cfg()
    b = FakeAgentsBundle()
    run(repo("demo"), config, b.agents(), b.store, journal_path, run_id="r")
    paths = export_run(RunJournal(journal_path), "r", tmp_path / "out")
    assert set(paths) == {"docstrings", "attempts", "run"}

    lines = [json.loads(x) for x in paths["docstrings"].read_text().splitlines()]
    assert [x["component_id"] for x in lines] == sorted(x["component_id"] for x in lines)
    assert len(lines) == 3
    assert set(lines[0]) == {"run_id", "mode", "config_hash", "component_id", "docstring"}
    assert lines[0]["config_hash"] == config.config_hash() and lines[0]["mode"] == "madoc_d"

    attempts = paths["attempts"].read_text().splitlines()
    assert len(attempts) == len(RunJournal(journal_path).attempts("r")) == 6

    info = json.loads(paths["run"].read_text())
    assert info["run_id"] == "r" and info["status"] == "finished"
    assert info["status_counts"]["succeeded"] == 6
    assert info["usage"]["llm_calls"] == 6
