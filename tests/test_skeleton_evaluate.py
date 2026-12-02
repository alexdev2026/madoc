"""Skeleton evaluation over real export directories."""

from __future__ import annotations

import json

import pytest

from madoc.cli import main
from madoc.orchestration.executor import run
from madoc.orchestration.journal import RunJournal
from madoc.orchestration.metrics import export_run
from madoc.skeletons.evaluate import evaluate, rouge_l_f1, token_f1
from madoc.testing.fakes import FakeAgentsBundle


def test_text_metrics():
    assert token_f1("Strip and lowercase text.", "strip and lowercase text") == 1.0
    assert rouge_l_f1("a b c d", "a c d") == pytest.approx(2 * 0.75 * 1.0 / 1.75)
    assert token_f1("", "x") == rouge_l_f1("x", "") == 0.0


@pytest.fixture
def exports(repo, cfg, references, tmp_path):
    idx, refs = repo("itsdangerous"), references("itsdangerous")
    j = tmp_path / "j.sqlite"
    dirs = {}
    for mode in ("baseline_1", "baseline_2", "madoc_d"):
        b = FakeAgentsBundle()
        run(idx, cfg(mode=mode), b.agents(), b.store, j, run_id=mode)
        dirs[mode] = export_run(RunJournal(j), mode, tmp_path / mode, index=idx, references=refs)["run"].parent
    return dirs


def test_evaluate_three_systems(exports):
    report = evaluate([exports[m] for m in ("baseline_1", "baseline_2", "madoc_d")])
    by = {r["system"]: r for r in report["runs"]}
    assert report["common_successful"] == 72 and report["common_with_reference"] == 48
    assert all(r["completion"] == 1.0 for r in by.values())
    # MADoc-D's tier 1 IS the ground truth -> full recall; its tier 3 (depth-2 callees) is extra context
    # the ground truth does not list, so precision < 1. Baselines retrieve no component records.
    assert by["madoc_d"]["retrieval"]["component_recall"] == 1.0
    assert 0.5 < by["madoc_d"]["retrieval"]["component_precision"] < 1.0
    assert by["baseline_1"]["retrieval"]["component_recall"] == 0.0
    assert by["baseline_2"]["retrieval"]["file_recall"] == 1.0  # whole dependency files
    assert by["baseline_2"]["cost"]["input_tokens"] > by["madoc_d"]["cost"]["input_tokens"]


def test_evaluate_command(exports, tmp_path, capsys):
    out = tmp_path / "report.json"
    assert main(["evaluate", str(exports["baseline_1"]), str(exports["madoc_d"]), "--out", str(out)]) == 0
    assert "SKELETON" in capsys.readouterr().out
    assert len(json.loads(out.read_text())["runs"]) == 2


def test_evaluate_needs_components(tmp_path, repo, cfg):
    b = FakeAgentsBundle()
    run(repo("demo"), cfg(), b.agents(), b.store, tmp_path / "j.sqlite", run_id="r")
    export_run(RunJournal(tmp_path / "j.sqlite"), "r", tmp_path / "plain")
    with pytest.raises(ValueError, match="components.jsonl"):
        evaluate([tmp_path / "plain"])


EXAMPLES = __import__("pathlib").Path(__file__).parent.parent / "examples"


def test_skeleton_example_specs_end_to_end(tmp_path, capsys):
    """Every skeleton example spec: check -> run -> evaluate, over HTTP against the mock server."""
    from madoc.testing.mock_llm import MockLLMServer

    names = ["baseline_1", "baseline_2", "madoc_d", "madoc_r"]
    with MockLLMServer() as llm:
        for name in names:
            text = (EXAMPLES / f"skeleton_{name}.toml").read_text()
            text = text.replace("http://localhost:1234/v1", llm.base_url).replace('"data/', f'"{EXAMPLES}/data/')
            spec = tmp_path / f"{name}.toml"
            spec.write_text(text)
            assert main(["check", str(spec)]) == 0, capsys.readouterr().out
            assert main(["run", str(spec), "--run-id", name]) == 0
    report = evaluate([tmp_path / "runs" / "exports" / n for n in names])
    assert [r["system"] for r in report["runs"]] == names
    assert all(r["completion"] == 1.0 for r in report["runs"])
