import pytest

from preprocessing.discovery import discover_repository
from preprocessing.pipeline import clean_files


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

    report = clean_files(repository.files, output)

    assert set(report.cleaned) == {"demo::pkg/good.py", "demo::pkg/other.py"}
    assert list(report.failures) == ["demo::bad.py"]
    assert (output / "pkg/good.py").read_text() == "x = 1\n"
    assert not (output / "bad.py").exists()


def test_single_file_leaves_the_rest_alone(repository, tmp_path):
    output = tmp_path / "output"

    report = clean_files([repository.get_file("pkg/good.py")], output)

    assert list(report.cleaned) == ["demo::pkg/good.py"]
    assert not (output / "pkg/other.py").exists()


def test_originals_are_not_modified(repository, tmp_path):
    before = {file.path: file.path.read_bytes() for file in repository.files}

    clean_files(repository.files, tmp_path / "output")

    assert {path: path.read_bytes() for path in before} == before


def test_outdated_output_is_removed_when_a_file_fails(repository, tmp_path):
    output = tmp_path / "output"
    good = repository.get_file("pkg/good.py")
    clean_files([good], output)
    good.path.write_text("def f(:\n")

    clean_files([good], output)

    assert not (output / "pkg/good.py").exists()
