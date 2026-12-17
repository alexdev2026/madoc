import sqlite3
import threading
from pathlib import Path
from textwrap import dedent

import pytest

from preprocessing.discovery import discover_repository
from preprocessing.import_resolver import find_all_dependencies
from preprocessing.metadata import metadata_from_dict
from preprocessing.pipeline import process_repository
from storage.database import (
    SCHEMA_VERSION,
    AgentCall,
    Database,
    DatabaseError,
    GeneratedDocstring,
    RecordNotFoundError,
    StoredArtifact,
)

FIXTURES = Path(__file__).parent / "fixtures" / "imports"
FILES = {
    "pkg/a.py": '''\
        """Secret module docstring."""

        from typing import TYPE_CHECKING

        from pkg.b import B

        if TYPE_CHECKING:
            from pkg.c import C


        @decorator
        def f(x: int = 1) -> "C":
            """Secret function docstring."""

            # Comment
            return B(x)


        class A(B):
            """Secret class docstring."""
        ''',
    "pkg/b.py": "class B:\n    def method(self):\n        from pkg.c import C\n",
    "pkg/c.py": "class C: ...\n",
    "pkg/unrelated.py": "import os\n",
    "bad.py": "print 'python 2'\n",
}


class Repo:
    """A repository whose files can be changed between saves."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def write(self, path: str, text: str) -> None:
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(dedent(text))

    def process(self, only: str | None = None):
        repository = discover_repository(self.root)
        results = process_repository(repository)
        return results if only is None else results.select(repository.get_file(only))


@pytest.fixture
def repo(tmp_path):
    repo = Repo(tmp_path / "demo")
    for path, text in FILES.items():
        repo.write(path, text)
    return repo


@pytest.fixture
def path(tmp_path):
    return tmp_path / "data" / "madoc.db"


@pytest.fixture
def database(path):
    with Database(path) as database:
        yield database


def read_rows(path, query):
    """Read the database without using the code being tested."""
    connection = sqlite3.connect(path)
    try:
        return connection.execute(query).fetchall()
    finally:
        connection.close()


def contents(path):
    tables = [
        "repositories",
        "failures",
        "files",
        "components",
        "imports",
        "dependencies",
    ]
    return {t: sorted(read_rows(path, f"SELECT * FROM {t}"), key=repr) for t in tables}


# Saving and loading


def test_metadata_is_the_same_after_loading(repo, database):
    results = repo.process()
    database.save(results)

    assert database.get_file_ids("demo") == sorted(results.files)
    for file_id, file in results.files.items():
        assert database.get_metadata(file_id) == file.metadata
        for component in file.metadata.components:
            assert database.get_component(component.component_id) == component


@pytest.mark.parametrize("case", sorted(FIXTURES.iterdir()), ids=lambda case: case.name)
def test_every_import_case_is_the_same_after_loading(case, database):
    results = process_repository(discover_repository(case))
    database.save(results)
    metadata = {key: file.metadata for key, file in results.files.items()}

    for file_id, item in metadata.items():
        assert database.get_metadata(file_id) == item
        assert metadata_from_dict(item.to_dict()) == item
        assert database.get_all_dependencies(file_id) == find_all_dependencies(
            file_id, metadata
        )


def test_loaded_metadata_uses_the_same_types(repo, database):
    results = repo.process()
    database.save(results)
    original = results.files["demo::pkg/a.py"].metadata
    loaded = database.get_metadata("demo::pkg/a.py")

    # Plain strings are equal to the matching enum values, so compare types too.
    assert type(loaded.components[0]) is type(original.components[0])
    assert type(loaded.components[0].kind) is type(original.components[0].kind)
    assert type(loaded.imports[1].resolution.status) is type(
        original.imports[1].resolution.status
    )
    assert type(loaded.imports[1].resolution.targets[0].kind) is type(
        original.imports[1].resolution.targets[0].kind
    )


def test_repository_details(repo, database):
    repo.write("pyproject.toml", "not valid")
    results = repo.process()
    database.save(results)
    stored = database.get_repository("demo")

    assert stored.is_complete
    assert stored.source_roots == results.repository.source_roots
    assert stored.failures == results.failures
    assert list(stored.failures) == ["demo::bad.py"]
    assert stored.warnings == results.warnings
    assert len(stored.warnings) == 1


def test_results_are_kept_after_closing(repo, path):
    with Database(path) as database:
        database.save(repo.process())
    with Database(path) as database:
        assert database.get_cleaned_source("demo::pkg/c.py") == "class C: ...\n"


def test_several_repositories_are_kept_apart(repo, tmp_path, database):
    other = Repo(tmp_path / "other")
    other.write("pkg/c.py", "x = 1\n")
    database.save(repo.process())
    database.save(other.process())
    database.save(repo.process())

    assert database.get_file_ids("other") == ["other::pkg/c.py"]
    assert database.get_cleaned_source("other::pkg/c.py") == "x = 1\n"
    assert len(database.get_file_ids("demo")) == 4


def test_unusual_text_is_the_same_after_loading(repo, database):
    repo.write("pkg/c.py", 'def f(x="\\ud800 é 🎉"):\n    """Lone: \\udfff, \\0"""\n')
    results = repo.process()
    database.save(results)

    metadata = results.files["demo::pkg/c.py"].metadata
    assert database.get_metadata("demo::pkg/c.py") == metadata
    assert metadata.components[0].docstring == "Lone: \udfff, \0"


def test_cleaned_source_can_be_written_in_its_original_encoding(repo, database):
    path = repo.root / "pkg/c.py"
    path.write_bytes('# coding: latin-1\n\nx = "é"\n'.encode("latin-1"))
    (repo.root / "pkg/b.py").write_bytes(b"\xef\xbb\xbfclass B: ...\n")
    results = repo.process()
    database.save(results)

    assert database.get_cleaned_source("demo::pkg/c.py") == (
        '# coding: latin-1\nx = "é"\n'
    )
    assert database.get_cleaned_source("demo::pkg/b.py") == "class B: ...\n"
    for file_id in ("demo::pkg/b.py", "demo::pkg/c.py"):
        source = database.get_cleaned_source(file_id)
        data = source.encode(database.get_encoding(file_id))
        assert data == results.files[file_id].cleaned


# What agents and baselines are given


def test_source_for_agents_has_no_docstrings(repo, database):
    database.save(repo.process())

    source = database.get_cleaned_source("demo::pkg/a.py")
    assert "Secret" not in source
    assert "# Comment" in source
    for component in database.get_metadata("demo::pkg/a.py").components:
        assert "Secret" in component.docstring
        assert "Secret" not in database.get_component_source(component.component_id)


def test_component_source(repo, database):
    repo.write("pkg/c.py", 'x = "\f"\nclass C:\n    def f(self):\n        return "\f"\n')
    database.save(repo.process())

    assert database.get_component_source("demo::pkg/a.py::f") == dedent(
        """\
        @decorator
        def f(x: int = 1) -> "C":
            # Comment
            return B(x)
        """
    )
    assert database.get_component_source("demo::pkg/a.py::A") == (
        "class A(B):\n    pass\n"
    )
    # Form feeds do not start a new line, and indentation is kept.
    assert database.get_component_source("demo::pkg/c.py::C.f") == (
        '    def f(self):\n        return "\f"\n'
    )


def test_dependencies(repo, database):
    results = repo.process()
    database.save(results)

    file_id = "demo::pkg/a.py"
    direct = database.get_dependencies(file_id)
    assert direct == results.files[file_id].metadata.dependencies
    assert [(d.file_id, d.type_checking_only) for d in direct] == [
        ("demo::pkg/b.py", False),
        ("demo::pkg/c.py", True),
    ]
    [lazy] = database.get_dependencies("demo::pkg/b.py")
    assert lazy.in_function_only
    assert database.get_all_dependencies("demo::pkg/unrelated.py") == []


def test_all_dependencies_handles_cycles(repo, database):
    repo.write("pkg/c.py", "from pkg.a import f\nclass C: ...\n")
    database.save(repo.process())

    assert database.get_all_dependencies("demo::pkg/a.py") == [
        "demo::pkg/b.py",
        "demo::pkg/c.py",
    ]


@pytest.mark.parametrize(
    "method",
    [
        "get_repository",
        "get_file_ids",
        "get_cleaned_source",
        "get_component_source",
        "get_encoding",
        "get_metadata",
        "get_component",
        "get_dependencies",
        "get_all_dependencies",
    ],
)
def test_unknown_ids_are_errors(repo, database, method):
    database.save(repo.process())

    # A file that could not be processed is not the same as one that has no
    # dependencies.
    with pytest.raises(RecordNotFoundError, match="bad.py"):
        getattr(database, method)("demo::bad.py")


# Saving again


def test_saving_again_changes_nothing(repo, path, database):
    database.save(repo.process())
    before = contents(path)

    database.save(repo.process())

    assert contents(path) == before
    assert len(before["files"]) == 4


def test_whole_repository_removes_what_no_longer_exists(repo, database):
    database.save(repo.process())
    (repo.root / "pkg/unrelated.py").unlink()
    (repo.root / "bad.py").unlink()
    repo.write("pkg/a.py", "def g(): ...\n")

    results = repo.process()
    database.save(results)

    assert database.get_file_ids("demo") == sorted(results.files)
    assert "demo::pkg/unrelated.py" not in results.files
    assert database.get_repository("demo").failures == {}
    assert database.get_dependencies("demo::pkg/a.py") == []
    with pytest.raises(RecordNotFoundError):
        database.get_component("demo::pkg/a.py::f")
    with pytest.raises(RecordNotFoundError):
        database.get_cleaned_source("demo::pkg/unrelated.py")


def test_file_that_starts_to_fail_loses_its_old_results(repo, database):
    database.save(repo.process())
    repo.write("pkg/b.py", "def f(:\n")

    database.save(repo.process())

    assert "demo::pkg/b.py" in database.get_repository("demo").failures
    assert "demo::pkg/b.py" not in database.get_all_dependencies("demo::pkg/a.py")

    repo.write("pkg/b.py", "class B: ...\n")
    database.save(repo.process())

    assert list(database.get_repository("demo").failures) == ["demo::bad.py"]
    assert "demo::pkg/b.py" in database.get_all_dependencies("demo::pkg/a.py")


def test_later_work_is_kept_when_saving_again(repo, path, database):
    """Saving again must not delete work from later phases.

    This uses example tables for work that depends on the stored IDs.
    """
    database.save(repo.process())
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    for table, key, parent in [
        ("example_artifacts", "file_id", "files"),
        ("example_docstrings", "component_id", "components"),
    ]:
        connection.execute(
            f"CREATE TABLE {table} ({key} TEXT REFERENCES {parent} ON DELETE CASCADE)"
        )
        connection.execute(f"INSERT INTO {table} SELECT {key} FROM {parent}")
    connection.commit()
    connection.close()

    repo.write("pkg/a.py", FILES["pkg/a.py"].replace("return B(x)", "return B(2)"))
    database.save(repo.process())
    database.save(repo.process(only="pkg/a.py"))

    assert "B(2)" in database.get_cleaned_source("demo::pkg/a.py")
    assert len(read_rows(path, "SELECT * FROM example_artifacts")) == 4
    assert sorted(read_rows(path, "SELECT * FROM example_docstrings")) == sorted(
        read_rows(path, "SELECT component_id FROM components")
    )


# Saving a single file


def test_single_file_saves_its_dependencies_and_is_not_complete(repo, database):
    database.save(repo.process(only="pkg/a.py"))

    assert database.get_file_ids("demo") == [
        "demo::pkg/a.py",
        "demo::pkg/b.py",
        "demo::pkg/c.py",
    ]
    assert not database.get_repository("demo").is_complete

    database.save(repo.process())

    assert database.get_repository("demo").is_complete


def test_single_file_leaves_other_files_unchanged(repo, database):
    database.save(repo.process())
    repo.write("pkg/unrelated.py", "changed = 1\n")
    repo.write("pkg/c.py", "class C:\n    changed = 1\n")

    database.save(repo.process(only="pkg/a.py"))

    stored = database.get_repository("demo")
    assert stored.is_complete
    assert list(stored.failures) == ["demo::bad.py"]
    assert database.get_cleaned_source("demo::pkg/unrelated.py") == "import os\n"
    assert "changed" in database.get_cleaned_source("demo::pkg/c.py")


def test_single_file_that_fails_loses_its_old_results(repo, database):
    database.save(repo.process())
    repo.write("pkg/c.py", "def f(:\n")

    database.save(repo.process(only="pkg/c.py"))

    assert list(database.get_repository("demo").failures) == [
        "demo::bad.py",
        "demo::pkg/c.py",
    ]
    assert "demo::pkg/c.py" not in database.get_file_ids("demo")


def test_single_file_that_works_again_is_no_longer_a_failure(repo, database):
    database.save(repo.process())
    repo.write("bad.py", "x = 1\n")

    database.save(repo.process(only="bad.py"))

    assert database.get_repository("demo").failures == {}
    assert database.get_cleaned_source("demo::bad.py") == "x = 1\n"


# Generated docstrings


def test_generated_docstrings(database):
    database.create_run("run", "baseline_1", {"model": "a", "seed": 0})
    result = GeneratedDocstring(
        component_id="demo::a.py::f",
        input_hash="abc",
        docstring="Do it. é",
        response='"""Do it. é"""',
        finish_reason="stop",
        input_tokens=10,
        output_tokens=5,
        reasoning_tokens=0,
        seconds=1.5,
    )
    failed = GeneratedDocstring("demo::a.py::g", "def", None, error="timed out")
    database.save_docstring("run", failed)
    database.save_docstring("run", result)

    assert database.get_run_details("run") == {"model": "a", "seed": 0}
    assert database.get_docstrings("run") == {
        result.component_id: result,
        failed.component_id: failed,
    }

    retried = GeneratedDocstring("demo::a.py::g", "def", "Worked.")
    database.save_docstring("run", retried)
    assert database.get_docstrings("run")[failed.component_id] == retried


def test_runs_cannot_mix_different_details(database):
    database.create_run("run", "baseline_1", {"model": "a"})
    database.create_run("run", "baseline_1", {"model": "a"})

    with pytest.raises(DatabaseError, match="different details"):
        database.create_run("run", "baseline_1", {"model": "b"})
    with pytest.raises(DatabaseError, match="different details"):
        database.create_run("run", "baseline_2", {"model": "a"})
    assert database.get_run_details("run") == {"model": "a"}


def test_docstrings_need_a_run(database):
    with pytest.raises(DatabaseError, match="FOREIGN KEY"):
        database.save_docstring("missing", GeneratedDocstring("a", "b", "c"))
    with pytest.raises(RecordNotFoundError):
        database.get_docstrings("missing")


def test_docstrings_are_kept_if_their_component_is_removed(repo, database):
    database.save(repo.process())
    database.create_run("run", "baseline_1", {})
    result = GeneratedDocstring("demo::pkg/a.py::f", "abc", "Do it.")
    database.save_docstring("run", result)
    repo.write("pkg/a.py", "x = 1\n")

    database.save(repo.process())

    assert database.get_docstrings("run") == {result.component_id: result}


def test_text_that_cannot_be_stored_is_replaced(database):
    database.create_run("run", "baseline_1", {})
    database.save_docstring("run", GeneratedDocstring("a", "b", "Bad: \ud800"))

    assert database.get_docstrings("run")["a"].docstring == "Bad: ?"


# Errors and several connections


def test_failed_save_changes_nothing(repo, path, database, monkeypatch):
    database.save(repo.process())
    before = contents(path)
    repo.write("pkg/a.py", "changed = 1\n")
    (repo.root / "pkg/unrelated.py").unlink()
    results = repo.process()

    def fail(_):
        raise sqlite3.OperationalError("disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(database, "_save_dependencies", fail)
        with pytest.raises(DatabaseError, match="disk is full"):
            database.save(results)

    assert contents(path) == before
    database.save(results)
    assert database.get_cleaned_source("demo::pkg/a.py") == "changed = 1\n"


def test_original_error_is_kept_if_sqlite_already_undid_the_changes(
    repo, database, monkeypatch
):
    def fail(_):
        database._connection.execute("ROLLBACK")
        raise sqlite3.OperationalError("disk is full")

    monkeypatch.setattr(database, "_save_dependencies", fail)

    with pytest.raises(DatabaseError, match="disk is full"):
        database.save(repo.process())


def test_dependency_on_a_missing_file_is_rejected(repo, database):
    results = repo.process()
    del results.files["demo::pkg/c.py"]

    with pytest.raises(DatabaseError, match="FOREIGN KEY"):
        database.save(results)


def test_reading_works_while_another_connection_is_writing(repo, path, database):
    database.save(repo.process())
    repo.write("pkg/c.py", "changed = 1\n")

    with Database(path) as writer, writer._transaction(write=True):
        results = repo.process()
        writer._save_repository(results)
        writer._remove_old_files(results)
        writer._save_files(results)
        # The change has not been saved yet, so others still see the old one.
        assert database.get_cleaned_source("demo::pkg/c.py") == "class C: ...\n"

    assert database.get_cleaned_source("demo::pkg/c.py") == "changed = 1\n"


def test_threads_can_create_and_write_to_the_same_database(tmp_path, path):
    count = 8
    all_results = []
    for number in range(count):
        repo = Repo(tmp_path / f"repo{number}")
        repo.write("a.py", f"x = {number}\n")
        all_results.append(repo.process())
    start = threading.Barrier(count)
    errors = []

    def save(results):
        try:
            start.wait()
            with Database(path) as database:
                database.save(results)
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=save, args=(r,)) for r in all_results]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    with Database(path) as database:
        for number in range(count):
            source = database.get_cleaned_source(f"repo{number}::a.py")
            assert source == f"x = {number}\n"


def test_threads_can_open_a_new_database_at_the_same_time(tmp_path):
    # The timing has to be just right to cause a problem, so try many times.
    count = 8
    errors = []

    for attempt in range(30):
        path = tmp_path / f"{attempt}.db"
        start = threading.Barrier(count)

        def open_database(path=path, start=start):
            try:
                start.wait()
                Database(path).close()
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=open_database) for _ in range(count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert errors == []


def test_database_from_another_version_is_not_changed(path):
    with Database(path):
        pass
    connection = sqlite3.connect(path)
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    connection.close()

    with pytest.raises(DatabaseError, match="version"):
        Database(path)

    assert read_rows(path, "PRAGMA user_version") == [(SCHEMA_VERSION + 1,)]


def test_file_that_is_not_a_database_is_an_error(path):
    path.parent.mkdir(parents=True)
    path.write_text("This is not a database. " * 100)

    with pytest.raises(DatabaseError, match="cannot open"):
        Database(path)


# MADoc runs


def test_artifacts(database):
    database.create_run("madoc", "madoc_d", {"model": "a"})
    artifact = StoredArtifact("demo::a.py", {"purpose": "Do things é", "components": []})
    failed = StoredArtifact("demo::b.py", None, error="invalid JSON", chunks=3)
    database.save_artifact("madoc", artifact)
    database.save_artifact("madoc", failed)

    assert database.get_artifacts("madoc") == {
        "demo::a.py": artifact,
        "demo::b.py": failed,
    }

    retried = StoredArtifact("demo::b.py", {"purpose": "Fixed", "components": []})
    database.save_artifact("madoc", retried)
    assert database.get_artifacts("madoc")["demo::b.py"] == retried


def test_agent_calls_keep_every_attempt(database):
    database.create_run("madoc", "madoc_d", {"model": "a"})
    first = AgentCall(
        task_id="worker:demo::a.py",
        role="worker",
        model="gemma-4-e4b",
        attempt=1,
        input_hash="abc",
        waited_seconds=0.5,
        started_at="2026-12-01T00:00:00+00:00",
        error="invalid JSON",
        response="{",
        finish_reason="stop",
        input_tokens=100,
        output_tokens=1,
        reasoning_tokens=0,
        seconds=2.0,
    )
    second = AgentCall(
        "worker:demo::a.py", "worker", "gemma-4-e4b", 2, "abc", 0.0,
        "2026-12-01T00:00:03+00:00", response="{}",
    )
    database.save_agent_call("madoc", first)
    database.save_agent_call("madoc", second)

    assert database.get_agent_calls("madoc") == [first, second]


def test_madoc_results_need_a_run_and_go_with_it(database):
    with pytest.raises(DatabaseError, match="FOREIGN KEY"):
        database.save_artifact("missing", StoredArtifact("a", None))
    with pytest.raises(RecordNotFoundError):
        database.get_artifacts("missing")
    with pytest.raises(RecordNotFoundError):
        database.get_agent_calls("missing")

    database.create_run("madoc", "madoc_d", {})
    database.save_artifact("madoc", StoredArtifact("a", None))
    database._connection.execute("DELETE FROM runs WHERE run_id = 'madoc'")
    rows = database._connection.execute("SELECT COUNT(*) FROM artifacts").fetchone()
    assert rows[0] == 0
