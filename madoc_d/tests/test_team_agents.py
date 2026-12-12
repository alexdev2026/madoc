"""The teammates' worker/writer (src/madoc_agents/team.py) under the orchestrator,
against a mock LM Studio. Skipped unless their repository and a copy of their
database are available (work/team, work/team.db, or $MADOC_TEAM_REPO /
$MADOC_TEAM_DB) and Python >= 3.12 has pydantic and tokenizers ('.[team]')."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEAM_REPO = Path(os.environ.get("MADOC_TEAM_REPO", ROOT / "work" / "team"))
TEAM_DB = Path(os.environ.get("MADOC_TEAM_DB", ROOT / "work" / "team.db"))

if sys.version_info < (3, 12) or not (TEAM_REPO / "agents" / "worker.py").is_file() or not TEAM_DB.is_file():
    pytest.skip("teammates' repository/database or Python >= 3.12 not available", allow_module_level=True)
pytest.importorskip("pydantic")
pytest.importorskip("tokenizers")
if str(TEAM_REPO) not in sys.path:
    sys.path.insert(0, str(TEAM_REPO))

from madoc.contracts.agents import Agents  # noqa: E402
from madoc.orchestration.config import OrchestratorConfig  # noqa: E402
from madoc.orchestration.executor import run  # noqa: E402
from madoc.orchestration.journal import RunJournal  # noqa: E402
from madoc.orchestration.plan import TaskKind, build_plan  # noqa: E402
from madoc.contracts.tokens import HeuristicTokenCounter  # noqa: E402
from madoc.skeletons.store import SQLiteArtifactStore  # noqa: E402
from madoc_agents import team  # noqa: E402
from madoc_agents.team_index import build_index, select_components  # noqa: E402
from madoc_agents.team_mock import TeamMockServer  # noqa: E402
from storage.database import Database  # noqa: E402

LOADED = {"gemma-4-e4b": 131072, "gemma-4-e2b": 131072, "qwen3.5-4b": 262144}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """A database copy, word-level stand-in tokenizers, and the itsdangerous indexes."""
    tmp = tmp_path_factory.mktemp("team")
    db_path = tmp / "team.db"
    shutil.copyfile(TEAM_DB, db_path)
    from tokenizers import Tokenizer, models, pre_tokenizers
    for profile in team.PROFILES.values():
        folder = tmp / "tok" / profile.folder.name
        folder.mkdir(parents=True, exist_ok=True)
        tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(folder / "tokenizer.json"))
    with Database(db_path) as db:
        full = build_index(db, "itsdangerous", select_components(db, "itsdangerous", ["src/*"], []))
        small = build_index(db, "itsdangerous", select_components(
            db, "itsdangerous", [], ["src/itsdangerous/exc.py", "src/itsdangerous/encoding.py"]))
    return dict(tmp=tmp, db=str(db_path), tok=str(tmp / "tok"), full=full, small=small)


def _run(env, mode, index, server, *, profiles=None, concurrency=1, name="r", calls=True, writer_options=None):
    cfg = OrchestratorConfig(mode=mode, context_owner="agent", worker_retry_missing=False, max_concurrency=concurrency,
                             retry_backoff_s=0.0, max_docstring_chars=100_000)
    opts = dict(database=env["db"], base_url=server.base_url, tokenizers_dir=env["tok"], profiles=profiles or {},
                calls_log=str(env["tmp"] / f"{name}.jsonl") if calls else None)
    worker = team.TeamWorker(**opts) if mode == "madoc_d" else None
    writer = team.TeamWriter(mode=mode, **opts, **(writer_options or {}))
    journal = env["tmp"] / f"{name}.sqlite"
    store = SQLiteArtifactStore(env["tmp"] / f"{name}-art.sqlite", namespace=name)
    summary = run(index, cfg, Agents(worker=worker, writer=writer), store, journal, run_id=name)  # type: ignore[arg-type]
    return summary, RunJournal(journal)


def _messages(server):
    return [m["content"] for body in server.requests for m in body["messages"]]


def test_index_reproduces_their_files_ids_and_lines(env):
    idx = env["full"].index
    assert len(idx.eligible_components()) == 72 and not any("@overload" in c for c in idx.components)
    with Database(env["db"]) as db:
        for cid, c in idx.components.items():
            assert db.get_component_source(cid).rstrip("\n") == idx.component_source(cid)
    # Serializer reads the records of the files it refers to (their referenced_components).
    ser = idx.components["itsdangerous::src/itsdangerous/serializer.py::Serializer"]
    assert "itsdangerous::src/itsdangerous/signer.py" in ser.metadata["reads_files"]


def test_planned_workers_equal_their_worker_run_on_the_sample(env):
    """Agent-owned MADoc-D explains exactly the 388 files their fixed-order run explained."""
    ids = json.loads((TEAM_REPO / "experiments" / "sample_components.json").read_text())
    with sqlite3.connect(f"file:{env['db']}?mode=ro", uri=True) as c:
        theirs = {r[0] for r in c.execute(
            "SELECT file_id FROM artifacts WHERE run_id = 'madoc_workers_gemma-4-e4b_sample'")}
    if not theirs:
        pytest.skip("their saved worker run is not in this database")
    ours, writers = set(), 0
    with Database(env["db"]) as db:
        for repo, targets in sorted(ids.items()):
            plan = build_plan(build_index(db, repo, targets).index, OrchestratorConfig(context_owner="agent"),
                              HeuristicTokenCounter())
            assert not any(t.chunk for t in plan.tasks.values())
            ours |= {t.file_id for t in plan.tasks.values() if t.kind is TaskKind.WORKER}
            writers += sum(t.kind is TaskKind.WRITER for t in plan.tasks.values())
    assert ours == theirs and writers == 300


def test_madoc_d_end_to_end(env):
    idx, refs = env["full"].index, env["full"].references
    with TeamMockServer(loaded=LOADED) as llm:
        summary, journal = _run(env, "madoc_d", idx, llm, concurrency=4, name="madoc_d")
    assert summary.status_counts["succeeded"] == 6 + 72  # 6 files are read by writers; 72 writers
    assert len(journal.docstrings("madoc_d")) == 72
    texts = _messages(llm)
    # Worker records reach writers: Serializer's prompt shows signer.py's record, not its source.
    ser = [b for b in llm.requests if "Write the docstring for the class `Serializer`" in b["messages"][-1]["content"]]
    assert ser and "Mock behaviour of" in ser[0]["messages"][-1]["content"]
    assert '<dependency path="src/itsdangerous/signer.py">' in ser[0]["messages"][-1]["content"]
    # No original docstring reaches any prompt.
    leaked = [cid for cid, ref in refs.items() if len(ref) > 40 and any(ref[:40] in t for t in texts)]
    assert leaked == []
    # The manifest records what each writer actually looked up.
    attempts = journal.attempts("madoc_d")
    m = next(a["manifest"] for a in attempts if a["task_id"].endswith("serializer.py::Serializer"))
    assert {"itsdangerous::src/itsdangerous/signer.py"} <= {i[1] for i in m["included"]}
    assert summary.usage.llm_calls == len(llm.requests) and summary.usage.input_tokens > 0


@pytest.mark.parametrize("mode", ["baseline_1", "baseline_2"])
def test_baselines_send_their_exact_requests(env, mode):
    from experiments.baseline_2 import create_context
    from llm.client import ModelSettings
    from writer.messages import create_messages
    from writer.prompt import SYSTEM_PROMPT

    idx = env["small"].index
    with TeamMockServer(loaded=LOADED) as llm:
        summary, _ = _run(env, mode, idx, llm, name=mode)
    assert summary.status_counts["succeeded"] == 17
    expected = []
    with Database(env["db"]) as db:
        for c in idx.eligible_components():
            fid = c.file_id
            comp = db.get_component(c.component_id)
            ctx = create_context(db, db.get_all_dependencies(fid)) if mode == "baseline_2" else None
            expected.append(create_messages(SYSTEM_PROMPT, comp, db.get_component_source(c.component_id), ctx))
    sent = [b["messages"] for b in llm.requests]
    assert sorted(map(json.dumps, sent)) == sorted(map(json.dumps, expected))
    settings = ModelSettings("gemma-4-e2b").to_dict()  # their baseline settings
    for body in llm.requests:
        assert {k: body[k] for k in settings} == settings


def test_transient_error_is_retried(env):
    with TeamMockServer(loaded=LOADED, faults=[{"status": 500, "error": "boom"}]) as llm:
        summary, journal = _run(env, "baseline_1", env["small"].index, llm, name="transient")
    assert summary.status_counts["succeeded"] == 17 and summary.retries == 1
    assert any(a["outcome"] == "retry" for a in journal.attempts("transient"))


def test_unusable_reply_is_final_as_in_their_runs(env):
    with TeamMockServer(loaded=LOADED, faults=[{"content": "def f():\n    return 1"}]) as llm:
        summary, journal = _run(env, "baseline_1", env["small"].index, llm, name="unusable")
    assert summary.status_counts["failed"] == 1 and summary.retries == 0
    failed = [a for a in journal.attempts("unusable") if a["outcome"] == "failed"]
    assert len(failed) == 1 and "unusable reply" in failed[0]["error"] and failed[0]["llm_calls"] == 1


class _CodeFirst(TeamMockServer):
    """Writer requests for `name` get code (unusable) for the first `bad` of them."""

    def __init__(self, name: str, bad: int, **kw):
        super().__init__(**kw)
        self.name, self.bad, self.asked = name, bad, []

    def _reply(self, path, body):
        status, payload = super()._reply(path, body)
        text = json.dumps(body.get("messages", []))
        if status == 200 and not body.get("response_format") and f"`{self.name}`" in text:
            self.asked.append(body["messages"])
            if len(self.asked) <= self.bad:
                payload["choices"][0]["message"]["content"] = f"def {self.name}():\n    return 1"
        return status, payload


def _writer_target(env):
    # A function of exc.py/encoding.py whose writer reads records of another file, if any.
    idx = env["small"].index
    names = [c.component_id.rsplit("::", 1)[1] for c in idx.eligible_components()]
    return sorted(n for n in names if "." not in n and names.count(n) == 1 and n[0].islower())[0]


def test_madoc_d_unusable_reply_is_final_without_the_rerun_rule(env):
    name = _writer_target(env)
    with _CodeFirst(name, 1, loaded=LOADED) as llm:
        summary, _ = _run(env, "madoc_d", env["small"].index, llm, name="norerun")
    assert summary.by_kind["writer"]["failed"] == 1 and len(llm.asked) == 1


@pytest.mark.parametrize("bad, attempts", [(1, 2), (2, 3), (3, 3)])
def test_madoc_d_rerun_rule_less_context_with_feedback(env, bad, attempts):
    """MADoc-R's rule as a fixed rule: attempt 2 without the file, attempt 3 the target only,
    each with the earlier reply and the feedback message; at most 3 requests."""
    name = _writer_target(env)
    with _CodeFirst(name, bad, loaded=LOADED) as llm:
        summary, journal = _run(env, "madoc_d", env["small"].index, llm, name=f"rerun{bad}",
                                writer_options={"rerun_unusable": True})
    assert len(llm.asked) == attempts
    assert summary.by_kind["writer"].get("failed", 0) == (1 if bad == 3 else 0)
    first, *later = llm.asked
    assert len(first) == 2 and '<file path="' in first[1]["content"]
    assert "<dependencies>" in first[1]["content"] and "<dependencies>" in llm.asked[1][1]["content"]  # attempt 2: records
    for previous, messages in zip(llm.asked, later):
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert '<file path="' not in messages[1]["content"]  # never the file again
        assert messages[2]["content"] == f"def {name}():\n    return 1"
        assert messages[3]["content"] == team.RERUN_FEEDBACK.format(
            reason="the response contains code instead of a docstring", kind="function", name=name)
        assert messages[0] == first[0]  # the same system prompt
    if attempts == 3:
        assert "<context>" not in llm.asked[2][1]["content"]  # attempt 3: the target only
        assert llm.asked[2][1]["content"].split("<target>")[1] == first[1]["content"].split("<target>")[1]
    # Calls are counted for the task: one attempt in the journal, all its requests.
    task = [a for a in journal.attempts(f"rerun{bad}") if a["task_id"] == f"writer:{name}" or name in a["task_id"]]
    assert len(task) == 1 and task[0]["llm_calls"] == attempts


def test_rule_applied_to_a_finished_run_redoes_only_its_failed_writers(env):
    """The Great Lakes pass: a MADoc-D run made without the rule, resumed with --retry-failed
    and the rule on, sends requests only for the failed writer and fixes it."""
    name, idx = _writer_target(env), env["small"].index
    cfg = OrchestratorConfig(mode="madoc_d", context_owner="agent", worker_retry_missing=False, max_concurrency=1,
                             retry_backoff_s=0.0, max_docstring_chars=100_000)
    journal = env["tmp"] / "pass.sqlite"
    store = SQLiteArtifactStore(env["tmp"] / "pass-art.sqlite", namespace="pass")
    opts = dict(database=env["db"], tokenizers_dir=env["tok"], calls_log=None)
    with _CodeFirst(name, 1, loaded=LOADED) as llm:
        agents = Agents(worker=team.TeamWorker(base_url=llm.base_url, **opts),
                        writer=team.TeamWriter(mode="madoc_d", base_url=llm.base_url, **opts))
        first = run(idx, cfg, agents, store, journal, run_id="pass")  # type: ignore[arg-type]
    assert first.by_kind["writer"]["failed"] == 1
    with _CodeFirst(name, 1, loaded=LOADED) as llm:  # attempt 1 is unusable again (temperature 0)
        agents = Agents(worker=team.TeamWorker(base_url=llm.base_url, **opts),
                        writer=team.TeamWriter(mode="madoc_d", rerun_unusable=True, base_url=llm.base_url, **opts))
        again = run(idx, cfg, agents, store, journal, run_id="pass", resume=True, retry_failed=True)  # type: ignore[arg-type]
        assert len(llm.requests) == 2 and len(llm.asked) == 2  # only that writer: attempt 1, then records only
    assert again.by_kind["writer"].get("failed", 0) == 0
    docs = RunJournal(journal).docstrings("pass")
    assert any(cid.endswith(f"::{name}") for cid in docs) and len(docs) == first.by_kind["writer"]["succeeded"] + 1


def test_rerun_rule_is_madoc_only(env):
    with pytest.raises(ValueError):
        team.TeamWriter(mode="baseline_1", rerun_unusable=True, database=env["db"], base_url="http://127.0.0.1:9/v1")


def test_context_limit_without_sending(env):
    with TeamMockServer(loaded=LOADED) as llm:
        summary, _ = _run(env, "baseline_1", env["small"].index, llm, name="ctx",
                          profiles={"writer": {"context_length": 20}})
    assert summary.context_limits == 17 and llm.requests == []


def test_worker_outage_degrades_dependents(env):
    """Every worker call fails: workers retry then fail; writers still run (degrade)."""
    faults = [{"status": 503, "error": "down"}] * 200
    with TeamMockServer(loaded=LOADED, faults=faults) as llm:
        llm.faults = faults  # writers after the workers also fail -> transient retries
        summary, journal = _run(env, "madoc_d", env["small"].index, llm, name="outage")
    workers = [a for a in journal.attempts("outage") if a["task_id"].startswith("worker:")]
    assert workers and all(a["outcome"] in ("retry", "failed") for a in workers)
    assert summary.by_kind["worker"]["failed"] == len({a["task_id"] for a in workers})


def test_self_check_reports_unloaded_models(env):
    idx = env["small"].index
    with TeamMockServer(loaded=LOADED) as llm:
        ok = team.TeamWriter(mode="madoc_d", database=env["db"], base_url=llm.base_url, tokenizers_dir=env["tok"],
                             calls_log=None).self_check(idx)
    assert ok == []
    with TeamMockServer(loaded={"gemma-4-e2b": 4096}) as llm:
        bad = team.TeamWriter(mode="madoc_d", database=env["db"], base_url=llm.base_url, tokenizers_dir=env["tok"],
                              calls_log=None).self_check(idx)
    assert any("4096" in p for p in bad) and any("qwen3.5-4b" in p for p in bad)


def test_team_specs_are_valid():
    from madoc.runspec import load_spec
    from madoc_agents.team_specs import write_specs

    out = ROOT / "examples" / "team"
    specs = sorted(out.glob("*.toml"))
    assert len(specs) == 36  # 12 datasets x 3 systems
    for path in specs:
        spec = load_spec(path)
        assert spec.config.context_owner == "agent" and (spec.config.mode == "madoc_d") == (spec.worker is not None)
        assert path.stem.endswith(f"_{spec.config.mode}")
    # The committed specs are what the generator writes.
    tmp = ROOT / "work" / "spec-check"
    tmp.mkdir(parents=True, exist_ok=True)
    for p in write_specs(tmp):
        assert p.read_text() == (out / p.name).read_text(), p.name
    shutil.rmtree(tmp)


def test_dataclass_round_trip_of_artifacts(env):
    """A TeamWorker artifact survives the store's JSON round trip back into their schema."""
    from madoc.orchestration.journal import artifact_from_json, artifact_to_json
    with TeamMockServer(loaded=LOADED) as llm:
        w = team.TeamWorker(database=env["db"], base_url=llm.base_url, tokenizers_dir=env["tok"], calls_log=None)
        from madoc.contracts.agents import WorkerRequest
        fid = "itsdangerous::src/itsdangerous/exc.py"
        targets = tuple(c.component_id for c in env["small"].index.components_in(fid))
        out = w.analyze(WorkerRequest("t", fid, targets, {}, ()))
    back = team.to_stored(artifact_from_json(artifact_to_json(out.value)))
    assert {c.component_id for c in back.components} == set(targets) and back.purpose
    assert dataclasses.asdict(out.usage)["llm_calls"] == 1
