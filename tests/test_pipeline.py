import json

import pytest

from preprocessing.discovery import discover_repository
from preprocessing.pipeline import process_files


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "demo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg/good.py").write_text('"""Doc"""\n\nx = 1\n')
    (root / "pkg/other.py").write_text("y = 1\n")
    (root / "bad.py").write_text("print 'python 2'\n")
    return discover_repository(root)


def test_whole_repository_continues_after_a_failure(repository, tmp_path):
    output = tmp_path / "output"

    report = process_files(repository.files, output)

    assert set(report.processed) == {"demo::pkg/good.py", "demo::pkg/other.py"}
    assert list(report.failures) == ["demo::bad.py"]
    assert (output / "cleaned/pkg/good.py").read_text() == "x = 1\n"
    assert not (output / "cleaned/bad.py").exists()
    assert not (output / "metadata/bad.py.json").exists()


def test_saved_metadata_matches_the_report(repository, tmp_path):
    output = tmp_path / "output"

    report = process_files(repository.files, output)
    saved = json.loads((output / "metadata/pkg/good.py.json").read_text())

    assert saved == report.processed["demo::pkg/good.py"].to_dict()
    assert saved["docstring"] == "Doc"


def test_single_file_leaves_the_rest_alone(repository, tmp_path):
    output = tmp_path / "output"

    report = process_files([repository.get_file("pkg/good.py")], output)

    assert list(report.processed) == ["demo::pkg/good.py"]
    assert not (output / "cleaned/pkg/other.py").exists()
    assert not (output / "metadata/pkg/other.py.json").exists()


def test_originals_are_not_modified(repository, tmp_path):
    before = {file.path: file.path.read_bytes() for file in repository.files}

    process_files(repository.files, tmp_path / "output")

    assert {path: path.read_bytes() for path in before} == before


def test_outdated_results_are_removed_when_a_file_fails(repository, tmp_path):
    output = tmp_path / "output"
    good = repository.get_file("pkg/good.py")
    process_files([good], output)
    good.path.write_text("def f(:\n")

    process_files([good], output)

    assert not (output / "cleaned/pkg/good.py").exists()
    assert not (output / "metadata/pkg/good.py.json").exists()


def test_unusual_characters_in_docstrings_can_be_saved(repository, tmp_path):
    output = tmp_path / "output"
    good = repository.get_file("pkg/good.py")
    good.path.write_text('"""Lone surrogate: \\ud800, and é"""\n', encoding="utf-8")

    process_files([good], output)
    saved = (output / "metadata/pkg/good.py.json").read_text(encoding="utf-8")

    assert json.loads(saved)["docstring"] == "Lone surrogate: \ud800, and é"
