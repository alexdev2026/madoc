"""Index/references files and the RepoIndex contract checker."""

from __future__ import annotations

import dataclasses
import json

import pytest

from helpers import cid, fid
from madoc.contracts.repo import ComponentRecord
from madoc.interop.index_check import InvalidIndexError, check_index, validate_index
from madoc.interop.index_files import (
    IndexFormatError,
    index_from_json,
    index_to_json,
    load_index,
    load_references,
    save_preprocess_result,
)
from madoc.orchestration.executor import run
from madoc.preprocess.stub import build_repo_index
from madoc.testing.fakes import FakeAgentsBundle

REPOS = ["cycle", "demo", "diamond", "oversized", "reexport", "unresolved", "itsdangerous"]


@pytest.mark.parametrize("name", REPOS)
def test_fixture_indexes_are_valid_and_round_trip(repo, name):
    idx = repo(name)
    assert check_index(idx) == []
    back = index_from_json(index_to_json(idx))
    assert back == idx and back.content_hash() == idx.content_hash()


def test_save_and_load_preprocess_result(tmp_path, golden):
    from conftest import REPOS as ROOT

    res = build_repo_index(ROOT / "itsdangerous", "itsdangerous", include=("src/**/*.py",))
    paths = save_preprocess_result(res, tmp_path)
    assert load_index(paths["index"]).content_hash() == golden["index_hash"]
    repo_id, refs = load_references(paths["references"])
    assert repo_id == "itsdangerous" and refs == dict(res.references)
    # the orchestrator's file never contains reference text
    text = paths["index"].read_text()
    assert not any(r in text for r in refs.values() if len(r) > 40)


def test_loading_is_strict(repo):
    data = json.loads(index_to_json(repo("demo")))
    for mutate, msg in [
        (lambda d: d.update(format="other"), "format"),
        (lambda d: d.update(version=99), "version"),
        (lambda d: d["components"][0].update(extra=1), "metadata"),
        (lambda d: d["files"][0].pop("source"), "source"),
        (lambda d: d["files"].append(dict(d["files"][0])), "duplicate"),
    ]:
        d = json.loads(json.dumps(data))
        mutate(d)
        with pytest.raises(IndexFormatError, match=msg):
            index_from_json(json.dumps(d))
    with pytest.raises(IndexFormatError):
        index_from_json("{not json")


def test_non_json_metadata_fails_loudly(repo):
    idx = repo("demo")
    f = dataclasses.replace(idx.files[fid("demo", "main.py")], metadata={"s": {1, 2}})
    with pytest.raises(TypeError):
        index_to_json(dataclasses.replace(idx, files={**idx.files, f.file_id: f}))


def _with_component(idx, **changes):
    c = idx.components[cid("demo", "processor.py", "process")]
    c2 = dataclasses.replace(c, **changes)
    comps = {k: v for k, v in idx.components.items() if k != c.component_id}
    comps[c2.component_id] = c2
    return dataclasses.replace(idx, components=comps)


@pytest.mark.parametrize("changes,expect", [
    (dict(file_id="demo::nope.py"), "not a file"),
    (dict(end_line=999), "outside the file"),
    (dict(calls=("demo::utils.py::ghost",)), "call target"),
    (dict(bases=(cid("demo", "utils.py", "clean_data"),)), "not a class"),
    (dict(kind="method"), "parent class"),
    (dict(kind="lambda"), "kind"),
    # A function may nest in a function (team preprocessor), but only in the same file.
    (dict(parent_id=cid("demo", "utils.py", "clean_data")), "in another file"),
    (dict(kind="method", parent_id=cid("demo", "utils.py", "clean_data")), "only class members"),
])
def test_check_index_reports_violations(repo, changes, expect):
    problems = check_index(_with_component(repo("demo"), **changes))
    assert any(expect in p for p in problems), problems


def test_overlapping_siblings_and_bad_ids(repo):
    idx = repo("demo")
    extra = ComponentRecord("demo::processor.py::other", "demo::processor.py", "other", "function", 4, 6, True)
    wrong_id = ComponentRecord("demo::utils.py::x", "demo::utils.py", "y", "function", 1, 1, True)
    idx2 = dataclasses.replace(idx, components={**idx.components, extra.component_id: extra,
                                                wrong_id.component_id: wrong_id})
    problems = check_index(idx2)
    assert any("overlap" in p for p in problems) and any("component_id must be" in p for p in problems)


def test_run_rejects_an_invalid_index_up_front(repo, cfg, journal_path):
    bad = _with_component(repo("demo"), calls=("demo::utils.py::ghost",), end_line=999)
    b = FakeAgentsBundle()
    with pytest.raises(InvalidIndexError) as err:
        run(bad, cfg(), b.agents(), b.store, journal_path, run_id="r")
    assert len(err.value.problems) == 2 and b.worker.calls == []
    with pytest.raises(InvalidIndexError):
        validate_index(bad)
