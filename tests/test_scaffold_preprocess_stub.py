"""Scaffold tests: the stub preprocessor. These PASS before any orchestrator
code exists; they protect the fixtures the orchestrator tests rely on."""

from __future__ import annotations

import ast

from helpers import cid, fid


def test_itsdangerous_shape(repo, golden):
    idx = repo("itsdangerous")
    assert len(idx.files) == 8
    assert len(idx.components) == golden["n_components"] == 72
    assert len(idx.eligible_components()) == golden["n_eligible"]
    assert idx.content_hash() == golden["index_hash"]


def test_cleaned_sources_parse_and_have_no_reference_docstrings(repo, references):
    idx = repo("itsdangerous")
    refs = references("itsdangerous")
    assert refs, "references should be extracted"
    for f in idx.files.values():
        ast.parse(f.source)
    for comp_id, text in refs.items():
        src = idx.files[idx.components[comp_id].file_id].source
        assert text not in src


def test_overload_stubs_are_not_components(repo):
    idx = repo("itsdangerous")
    names = [c.qualname for c in idx.components.values()]
    assert names.count("Serializer.__init__") == 1
    assert names.count("TimestampSigner.unsign") == 1
    assert not any("#" in n for n in names)
    assert idx.files[fid("itsdangerous", "src/itsdangerous/serializer.py")].metadata["overload_stubs"] == 5


def test_cross_file_bases_and_self_calls(repo):
    idx = repo("itsdangerous")
    p = "src/itsdangerous/"
    timed = idx.components[cid("itsdangerous", p + "timed.py", "TimedSerializer")]
    assert timed.bases == (cid("itsdangerous", p + "serializer.py", "Serializer"),)
    loads = idx.components[cid("itsdangerous", p + "serializer.py", "Serializer.loads")]
    assert cid("itsdangerous", p + "serializer.py", "Serializer.iter_unsigners") in loads.calls
    assert loads.parent_id == cid("itsdangerous", p + "serializer.py", "Serializer")


def test_reexport_resolution(repo):
    idx = repo("reexport")
    render = idx.components[cid("reexport", "pkg/a.py", "Widget.render")]
    assert render.calls == (cid("reexport", "pkg/b.py", "helper"),)
    assert idx.files[fid("reexport", "pkg/a.py")].internal_dependencies == (fid("reexport", "pkg/__init__.py"),)


def test_unresolved_import_recorded(repo):
    f = repo("unresolved").files[fid("unresolved", "app/core.py")]
    assert f.unresolved_imports == ("app.missing.ghost",)
    assert f.internal_dependencies == (fid("unresolved", "app/helpers.py"),)


def test_has_reference_flags(repo):
    idx = repo("demo")
    assert idx.components[cid("demo", "utils.py", "clean_data")].has_reference
    assert idx.components[cid("demo", "processor.py", "process")].has_reference
    assert not idx.components[cid("demo", "main.py", "run")].has_reference
