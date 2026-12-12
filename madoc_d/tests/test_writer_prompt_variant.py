"""Writer-prompt experiment (madoc_agents.writer_prompts, TeamWriter(writer_prompt=...)):
the variant replaces one block of the teammates' prompt and nothing else, reaches every writer
request (first attempt and reruns), and never reaches the baselines. The end-to-end parts need
the teammates' repository and database, like tests/test_team_agents.py."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from madoc_agents.writer_prompts import CONTRACT_BLOCK, THEIR_BLOCK, writer_prompt

ROOT = Path(__file__).resolve().parents[1]
TEAM_REPO = Path(os.environ.get("MADOC_TEAM_REPO", ROOT / "work" / "team"))
TEAM_DB = Path(os.environ.get("MADOC_TEAM_DB", ROOT / "work" / "team.db"))
HAVE_TEAM = sys.version_info >= (3, 12) and (TEAM_REPO / "agents" / "worker.py").is_file() and TEAM_DB.is_file()
LOADED = {"gemma-4-e4b": 131072, "gemma-4-e2b": 131072, "qwen3.5-4b": 262144}


def test_contract_variant_replaces_only_the_context_block():
    team = "intro\n\n" + THEIR_BLOCK + "\n\nThe docstring:\n- rules"
    contract = writer_prompt("contract", team)
    assert contract == "intro\n\n" + CONTRACT_BLOCK + "\n\nThe docstring:\n- rules"
    assert writer_prompt("team", team) == team
    with pytest.raises(ValueError):
        writer_prompt("contract", "a prompt without their block")
    with pytest.raises(ValueError):
        writer_prompt("other", team)


def test_variant_specs_are_generated_and_valid():
    from madoc.runspec import load_spec
    from madoc_agents.team_specs import write_variant_specs

    out = ROOT / "examples" / "team" / "variants"
    specs = sorted(out.glob("*.toml"))
    assert len(specs) == 5  # 5 sample repositories x madoc_d_contract
    tmp = ROOT / "work" / "variant-spec-check"
    for p in write_variant_specs(tmp):
        assert p.read_text() == (out / p.name).read_text(), p.name
    shutil.rmtree(tmp)
    if HAVE_TEAM:
        for path in specs:
            spec = load_spec(path)
            assert path.stem.endswith("madoc_d_contract")
            assert spec.config.mode == "madoc_d" and spec.worker is not None


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    if not HAVE_TEAM:
        pytest.skip("teammates' repository/database or Python >= 3.12 not available")
    pytest.importorskip("pydantic")
    pytest.importorskip("tokenizers")
    if str(TEAM_REPO) not in sys.path:
        sys.path.insert(0, str(TEAM_REPO))
    from tokenizers import Tokenizer, models, pre_tokenizers

    from madoc_agents import team
    from madoc_agents.team_index import build_index, select_components
    from storage.database import Database

    tmp = tmp_path_factory.mktemp("variant")
    db_path = tmp / "team.db"
    shutil.copyfile(TEAM_DB, db_path)
    for profile in team.PROFILES.values():
        folder = tmp / "tok" / profile.folder.name
        folder.mkdir(parents=True, exist_ok=True)
        tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(folder / "tokenizer.json"))
    with Database(db_path) as db:
        small = build_index(db, "itsdangerous", select_components(
            db, "itsdangerous", [], ["src/itsdangerous/exc.py", "src/itsdangerous/encoding.py"]))
    return dict(tmp=tmp, db=str(db_path), tok=str(tmp / "tok"), small=small, team=team)


def _run(env, mode, writer_mode, prompt, name, faults=None):
    from madoc.contracts.agents import Agents
    from madoc.orchestration.config import OrchestratorConfig
    from madoc.orchestration.executor import run
    from madoc.skeletons.store import SQLiteArtifactStore
    from madoc_agents.team_mock import TeamMockServer

    team = env["team"]
    cfg = OrchestratorConfig(mode=mode, context_owner="agent", worker_retry_missing=False, max_concurrency=1,
                             retry_backoff_s=0.0, max_docstring_chars=100_000)
    with TeamMockServer(loaded=LOADED) as llm:
        opts = dict(database=env["db"], base_url=llm.base_url, tokenizers_dir=env["tok"], calls_log=None)
        worker = team.TeamWorker(**opts) if mode == "madoc_d" else None
        writer = team.TeamWriter(mode=writer_mode, rerun_unusable=True, writer_prompt=prompt, **opts)
        summary = run(env["small"].index, cfg, Agents(worker=worker, writer=writer),  # type: ignore[arg-type]
                      SQLiteArtifactStore(env["tmp"] / f"{name}-art.sqlite", namespace=name),
                      env["tmp"] / f"{name}.sqlite", run_id=name)
        writes = [b["messages"] for b in llm.requests if "response_format" not in b]
    return summary, writes, writer


@pytest.mark.parametrize("mode,writer_mode", [("madoc_d", "madoc_d")])
def test_contract_prompt_reaches_every_writer_request_and_nothing_else_changes(env, mode, writer_mode):
    team = env["team"]
    contract = writer_prompt("contract", team.WRITER_PROMPT)
    s1, theirs, w1 = _run(env, mode, writer_mode, "team", f"{writer_mode}-team")
    s2, ours, w2 = _run(env, mode, writer_mode, "contract", f"{writer_mode}-contract")
    assert s1.by_kind["writer"] == s2.by_kind["writer"] and len(theirs) == len(ours) > 0
    assert all(m[0]["content"] == team.WRITER_PROMPT for m in theirs)
    assert all(m[0]["content"] == contract for m in ours)
    key = lambda ms: sorted(json.dumps(m[1:]) for m in ms)  # noqa: E731  (order may differ between runs)
    assert key(theirs) == key(ours)  # same user messages: only the system prompt differs
    assert w2.describe()["writer_prompt"] == "contract"
    assert w2.describe()["writer_prompt_sha256"] != w1.describe()["writer_prompt_sha256"]


def test_variant_is_for_madoc_writer_only_and_one_prompt_per_process(env):
    team = env["team"]
    opts = dict(database=env["db"], base_url="http://127.0.0.1:9/v1", tokenizers_dir=env["tok"], calls_log=None)
    with pytest.raises(ValueError):
        team.TeamWriter(mode="baseline_2", writer_prompt="contract", **opts)
    with pytest.raises(ValueError):
        team.TeamWriter(mode="madoc_d", writer_prompt="nope", **opts)
    with pytest.raises(ValueError):
        team.TeamWriter(mode="baseline_1", writer_prompt="contract", **opts)
    first = team.TeamWriter(mode="madoc_d", writer_prompt="contract", **opts)
    team.TeamWriter(mode="madoc_d", **opts)  # resets their module's prompt to theirs
    from madoc.contracts.agents import FatalAgentError, WriterRequest
    component = next(iter(env["small"].index.eligible_components()))
    request = WriterRequest(task_id="writer:x", component_id=component.component_id, component=component, context=())
    with pytest.raises(FatalAgentError, match="one prompt per process"):
        first.write(request)
