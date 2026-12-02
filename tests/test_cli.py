"""Run specs and the madoc command line, end to end with fake agents."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from conftest import REPOS
from madoc.cli import main
from madoc.interop.index_files import save_preprocess_result
from madoc.orchestration.journal import RunJournal
from madoc.preprocess.stub import build_repo_index
from madoc.runspec import SpecError, load_spec

PLUGINS = '''
from madoc.testing.fakes import FakeWriter

class BrokenWriter(FakeWriter):
    def write(self, req):
        raise ConnectionError("no server")

class InterruptingWriter(FakeWriter):
    calls = 0
    def write(self, req):
        InterruptingWriter.calls += 1
        if InterruptingWriter.calls == 2:
            raise KeyboardInterrupt
        return super().write(req)

class Reverse:
    name = "reverse"
    def select(self, ready, slots, view):
        return [t.task_id for t in reversed(ready)][:slots]
'''


@pytest.fixture
def workspace(tmp_path):
    save_preprocess_result(build_repo_index(REPOS / "demo", "demo", source_roots=()), tmp_path / "data")
    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins" / "team_plugins.py").write_text(PLUGINS)

    def write_spec(body: str = "", *, mode: str = "madoc_d", writer: str = "madoc.testing.fakes:FakeWriter",
                   worker: bool = True, name: str = "spec.toml") -> Path:
        text = textwrap.dedent(f"""
            journal = "runs/journal.sqlite"
            export_dir = "runs/exports"
            python_path = ["plugins"]
            [index]
            path = "data/index.json"
            references = "data/references.json"
            [config]
            mode = "{mode}"
            retry_backoff_s = 0.0
            [agents.writer]
            factory = "{writer}"
        """)
        if worker:
            text += '[agents.worker]\nfactory = "madoc.testing.fakes:FakeWorker"\n'
        path = tmp_path / name
        path.write_text(text + textwrap.dedent(body))
        return path

    return tmp_path, write_spec


def test_run_export_and_resume(workspace, capsys):
    root, spec = workspace
    s = spec('[policy.scheduling]\nfactory = "team_plugins:Reverse"\n')
    assert main(["run", str(s), "--run-id", "r1"]) == 0
    out = root / "runs" / "exports" / "r1"
    assert {p.name for p in out.iterdir()} == {"docstrings.jsonl", "attempts.jsonl", "run.json",
                                               "components.jsonl", "references.jsonl"}
    info = json.loads((out / "run.json").read_text())
    assert info["system"] == "madoc_r" and info["policies"]["scheduling"]["name"] == "reverse"
    assert len((out / "references.jsonl").read_text().splitlines()) == 2  # demo: 2 of 3 have references
    assert main(["run", str(s), "--run-id", "r1"]) == 2  # a new run may not reuse an id
    assert "already exists" in capsys.readouterr().err
    assert main(["run", str(s), "--run-id", "r1", "--resume"]) == 0
    assert len(RunJournal(root / "runs" / "journal.sqlite").sessions("r1")) == 2
    assert main(["export", str(s), "--run-id", "r1", "--out", str(root / "again")]) == 0


def test_baseline_spec_needs_no_worker(workspace):
    root, spec = workspace
    assert main(["run", str(spec(mode="baseline_1", worker=False)), "--run-id", "b1"]) == 0
    assert len(RunJournal(root / "runs" / "journal.sqlite").docstrings("b1")) == 3


def test_interrupt_prints_resume_command_and_resume_finishes(workspace, capsys):
    root, spec = workspace
    s = spec(writer="team_plugins:InterruptingWriter")
    assert main(["run", str(s), "--run-id", "r"]) == 130
    assert f"madoc run {s} --run-id r --resume" in capsys.readouterr().err
    assert RunJournal(root / "runs" / "journal.sqlite").get_run("r").status == "interrupted"
    assert main(["run", str(s), "--run-id", "r", "--resume"]) == 0
    assert len(RunJournal(root / "runs" / "journal.sqlite").docstrings("r")) == 3


def test_dry_run_reports_context_limits_without_journaling(workspace, capsys):
    root, spec = workspace
    s = spec(mode="baseline_2", worker=False)
    # writer budget 50 tokens: baseline 2's full dependency files cannot fit
    s.write_text(s.read_text().replace("retry_backoff_s = 0.0", "retry_backoff_s = 0.0\ncontext_window = 2150\n"
                                       "prompt_overhead_tokens = 1000\nwriter_output_tokens = 1100"))
    assert main(["run", str(s), "--dry-run"]) == 0
    out = capsys.readouterr().out
    summary = json.loads(out[out.index("{"):])
    assert summary["context_limits"] >= 1 and summary["mode"] == "baseline_2"
    assert not (root / "runs").exists()


def test_check_reports_ok_and_problems(workspace, capsys):
    root, spec = workspace
    assert main(["check", str(spec())]) == 0
    assert "writer FakeWriter: OK" in capsys.readouterr().out
    assert main(["check", str(spec(writer="team_plugins:BrokenWriter", name="bad.toml"))]) == 1
    assert "untyped ConnectionError" in capsys.readouterr().out


def test_check_index_command(workspace, capsys):
    root, _ = workspace
    assert main(["check-index", str(root / "data" / "index.json")]) == 0
    data = json.loads((root / "data" / "index.json").read_text())
    data["components"][0]["calls"] = ["demo::ghost.py::x"]
    bad = root / "bad.json"
    bad.write_text(json.dumps(data))
    assert main(["check-index", str(bad)]) == 1
    assert "call target" in capsys.readouterr().out


@pytest.mark.parametrize("body,kwargs,message", [
    ("typo_key = 1\n", {}, "unknown key"),
    ("", {"worker": False}, "required for mode madoc_d"),
    ("[store]\nfactory = 'no_colon'\n", {}, "module:attribute"),
    ("[agents.reducer]\nfactory = 'madoc.testing.fakes:FakeReducer'\nextra = 1\n", {}, "unknown key"),
])
def test_spec_errors(workspace, body, kwargs, message):
    _, spec = workspace
    path = spec(body, **kwargs)
    if "no_colon" in body:
        from madoc.runspec import build_parts
        with pytest.raises(SpecError, match=message):
            build_parts(load_spec(path))
    else:
        with pytest.raises(SpecError, match=message):
            load_spec(path)


def test_bad_config_value_is_a_spec_error(workspace, capsys):
    _, spec = workspace
    s = spec()
    s.write_text(s.read_text().replace('mode = "madoc_d"', 'mode = "madoc_d"\ncontext_windw = 4096'))
    assert main(["run", str(s)]) == 2
    assert "context_windw" in capsys.readouterr().err


EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.mark.parametrize("name", sorted(str(p.relative_to(EXAMPLES)) for p in EXAMPLES.rglob("*.toml")))
def test_example_specs_load(name):
    spec = load_spec(EXAMPLES / name)
    assert spec.index.exists() and spec.references.exists()


@pytest.mark.parametrize("name", ["fake_madoc_d.toml", "fake_baseline_2.toml"])
def test_fake_example_specs_dry_run(name, capsys):
    assert main(["run", str(EXAMPLES / name), "--dry-run"]) == 0
    assert '"finished": true' in capsys.readouterr().out


def test_spec_dir_placeholder_and_store_check_target(workspace, capsys):
    root, spec = workspace
    s = spec('[store]\nfactory = "madoc.skeletons.store:SQLiteArtifactStore"\n'
             'options = { path = "{spec_dir}/runs/store.sqlite", namespace = "real" }\n')
    loaded = load_spec(s)
    assert loaded.store.options["path"] == f"{root}/runs/store.sqlite" and loaded.store_check is None
    assert main(["check", str(s)]) == 0
    assert "store: not checked" in capsys.readouterr().out
    s.write_text(s.read_text() + 'check_options = { path = "{spec_dir}/runs/check.sqlite", namespace = "t" }\n')
    for _ in range(2):  # repeatable on the same check target
        assert main(["check", str(s)]) == 0
        assert "artifact store: OK" in capsys.readouterr().out
    assert not (root / "runs" / "store.sqlite").exists()  # the real store was never touched by check
