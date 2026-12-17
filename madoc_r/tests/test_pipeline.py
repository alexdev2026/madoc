import json

import pytest

from preprocessing.discovery import discover_repository
from preprocessing.pipeline import process_repository, export_results


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "demo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg/good.py").write_text('"""Doc"""\n\nfrom pkg.middle import y\n')
    (root / "pkg/middle.py").write_text("from pkg.last import z\ny = 1\n")
    (root / "pkg/last.py").write_text("z = 1\n")
    (root / "pkg/unrelated.py").write_text("from bad import x\n")
    (root / "bad.py").write_text("print 'python 2'\n")
    return discover_repository(root)


def saved_files(output):
    return {str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()}


def test_whole_repository_continues_after_a_failure(repository, tmp_path):
    output = tmp_path / "output"

    results = process_repository(repository)
    export_results(results, output)

    names = ["good", "last", "middle", "unrelated"]
    assert list(results.files) == [f"demo::pkg/{name}.py" for name in names]
    assert list(results.failures) == ["demo::bad.py"]
    assert saved_files(output) == {
        *(f"cleaned/pkg/{name}.py" for name in names),
        *(f"metadata/pkg/{name}.py.json" for name in names),
    }
    assert (output / "cleaned/pkg/last.py").read_text() == "z = 1\n"


def test_saved_metadata_matches_the_results(repository, tmp_path):
    output = tmp_path / "output"

    results = process_repository(repository)
    export_results(results, output)
    saved = json.loads((output / "metadata/pkg/good.py.json").read_text())

    assert saved == results.files["demo::pkg/good.py"].metadata.to_dict()
    assert saved["docstring"] == "Doc"
    assert saved["imports"][0]["resolution"]["status"] == "internal"
    assert saved["dependencies"][0]["file_id"] == "demo::pkg/middle.py"


def test_single_file_includes_direct_and_indirect_dependencies(repository, tmp_path):
    output = tmp_path / "output"

    results = process_repository(repository).select(
        repository.get_file("pkg/good.py")
    )
    export_results(results, output)

    names = ["good", "last", "middle"]
    assert results.failures == {}
    assert saved_files(output) == {
        *(f"cleaned/pkg/{name}.py" for name in names),
        *(f"metadata/pkg/{name}.py.json" for name in names),
    }


def test_single_file_reports_failures_that_affect_it(repository):
    results = process_repository(repository)

    importing = results.select(repository.get_file("pkg/unrelated.py"))
    failed = results.select(repository.get_file("bad.py"))

    assert list(importing.files) == ["demo::pkg/unrelated.py"]
    assert list(importing.failures) == ["demo::bad.py"]
    assert list(failed.files) == []
    assert list(failed.failures) == ["demo::bad.py"]


def test_single_file_gives_the_same_result_as_the_whole_repository(repository):
    results = process_repository(repository)
    selected = results.select(repository.get_file("pkg/good.py"))

    for file_id, file in selected.files.items():
        assert file == results.files[file_id]


def test_originals_are_not_modified(repository, tmp_path):
    before = {file.path: file.path.read_bytes() for file in repository.files}

    export_results(process_repository(repository), tmp_path / "output")

    assert {path: path.read_bytes() for path in before} == before


def test_outdated_results_are_removed_when_a_file_fails(repository, tmp_path):
    output = tmp_path / "output"
    export_results(process_repository(repository), output)
    repository.get_file("pkg/good.py").path.write_text("def f(:\n")

    export_results(process_repository(repository), output)

    assert "cleaned/pkg/good.py" not in saved_files(output)
    assert "metadata/pkg/good.py.json" not in saved_files(output)


def test_problems_with_dependency_files_are_reported(repository):
    (repository.root / "pyproject.toml").write_text("not valid")

    results = process_repository(discover_repository(repository.root))

    assert results.warnings[0].startswith("cannot read pyproject.toml")


def test_unusual_characters_in_docstrings_can_be_saved(repository, tmp_path):
    output = tmp_path / "output"
    good = repository.get_file("pkg/good.py")
    good.path.write_text('"""Lone surrogate: \\ud800, and é"""\n', encoding="utf-8")

    export_results(process_repository(repository), output)
    saved = (output / "metadata/pkg/good.py.json").read_text(encoding="utf-8")

    assert json.loads(saved)["docstring"] == "Lone surrogate: \ud800, and é"
