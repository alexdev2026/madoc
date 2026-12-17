"""Store preprocessing results and generated docstrings in SQLite.

Other tables can refer to the file and component IDs used here. Saving a
repository again updates its rows instead of replacing them, so rows that refer
to them are kept.
"""

import json
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Self

from preprocessing.discovery import FileRole, RootKind, SourceRoot
from preprocessing.metadata import (
    ClassComponent,
    Dependency,
    FileMetadata,
    FunctionComponent,
    component_from_dict,
    metadata_from_dict,
)
from preprocessing.pipeline import ProcessedFile, ProcessedRepository

# Increase this whenever a change to the tables or to the metadata means that
# existing databases can no longer be read.
SCHEMA_VERSION = 1

# How long to wait for another process to finish writing.
BUSY_TIMEOUT_SECONDS = 30

# The `metadata` columns hold JSON. Anything in its own table is left out of the
# file's JSON, so that it is only stored once. The other columns are for finding
# rows.
SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS repositories (
        repository_id TEXT PRIMARY KEY,
        is_complete INTEGER NOT NULL,
        source_roots TEXT NOT NULL,  -- JSON
        warnings TEXT NOT NULL  -- JSON
    ) STRICT
    """,
    """
    CREATE TABLE IF NOT EXISTS failures (
        file_id TEXT PRIMARY KEY,
        repository_id TEXT NOT NULL
            REFERENCES repositories ON DELETE CASCADE,
        reason TEXT NOT NULL
    ) STRICT
    """,
    """
    CREATE TABLE IF NOT EXISTS files (
        file_id TEXT PRIMARY KEY,
        repository_id TEXT NOT NULL
            REFERENCES repositories ON DELETE CASCADE,
        path TEXT NOT NULL,
        role TEXT NOT NULL,
        encoding TEXT NOT NULL,
        cleaned_source TEXT NOT NULL,
        metadata TEXT NOT NULL
    ) STRICT
    """,
    """
    CREATE TABLE IF NOT EXISTS components (
        component_id TEXT PRIMARY KEY,
        file_id TEXT NOT NULL REFERENCES files ON DELETE CASCADE,
        position INTEGER NOT NULL,  -- Order in the file.
        kind TEXT NOT NULL,
        qualified_name TEXT NOT NULL,
        has_docstring INTEGER NOT NULL,
        metadata TEXT NOT NULL
    ) STRICT
    """,
    """
    CREATE TABLE IF NOT EXISTS imports (
        file_id TEXT NOT NULL REFERENCES files ON DELETE CASCADE,
        position INTEGER NOT NULL,  -- Order in the file.
        module TEXT NOT NULL,
        name TEXT,
        status TEXT,
        metadata TEXT NOT NULL,
        PRIMARY KEY (file_id, position)
    ) STRICT
    """,
    """
    CREATE TABLE IF NOT EXISTS dependencies (
        file_id TEXT NOT NULL REFERENCES files ON DELETE CASCADE,
        depends_on TEXT NOT NULL REFERENCES files ON DELETE CASCADE,
        type_checking_only INTEGER NOT NULL,
        in_function_only INTEGER NOT NULL,
        PRIMARY KEY (file_id, depends_on)
    ) STRICT
    """,
    # Every set of docstrings generated with the same model, settings and prompt.
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        configuration TEXT NOT NULL,  -- Such as "baseline_1".
        details TEXT NOT NULL,  -- JSON, such as the model and prompt.
        created_at TEXT NOT NULL  -- UTC
    ) STRICT
    """,
    # These do not refer to the components table. Results can take hours to
    # create, so they are kept even if a component is later removed.
    """
    CREATE TABLE IF NOT EXISTS generated_docstrings (
        run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE,
        component_id TEXT NOT NULL,
        input_hash TEXT NOT NULL,  -- Identifies the exact messages sent.
        docstring TEXT,  -- NULL if there was an error.
        error TEXT,
        response TEXT,  -- Exactly what the model wrote. NULL if it did not reply.
        finish_reason TEXT,
        input_tokens INTEGER,
        output_tokens INTEGER,
        reasoning_tokens INTEGER,
        seconds REAL,
        PRIMARY KEY (run_id, component_id)
    ) STRICT
    """,
    # A worker's semantic artifact for one file, in one MADoc run. Whether a
    # worker task is finished is decided from this table, so that the progress
    # of a run cannot disagree with its results.
    """
    CREATE TABLE IF NOT EXISTS artifacts (
        run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE,
        file_id TEXT NOT NULL,
        artifact TEXT,  -- JSON. NULL if the worker failed.
        error TEXT,
        chunks INTEGER NOT NULL,  -- 1 if the file was analysed in one piece.
        created_at TEXT NOT NULL,  -- UTC
        PRIMARY KEY (run_id, file_id)
    ) STRICT
    """,
    # Every request to a model in a MADoc run, including retries and failures.
    # The efficiency results (tokens, time, calls, retries) come from here.
    """
    CREATE TABLE IF NOT EXISTS agent_calls (
        call_id INTEGER PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE,
        task_id TEXT NOT NULL,  -- Such as "worker:<file ID>".
        role TEXT NOT NULL,
        model TEXT NOT NULL,
        attempt INTEGER NOT NULL,  -- 1 for the first try.
        input_hash TEXT NOT NULL,
        response TEXT,  -- NULL if the model did not reply.
        error TEXT,
        finish_reason TEXT,
        input_tokens INTEGER,
        output_tokens INTEGER,
        reasoning_tokens INTEGER,
        seconds REAL,
        waited_seconds REAL NOT NULL,  -- Waiting for memory before it was sent.
        started_at TEXT NOT NULL  -- UTC
    ) STRICT
    """,
    # The choices that MADoc-R's orchestrator made, only where there was a real
    # choice. Each row says what was offered, what was chosen and who chose it.
    """
    CREATE TABLE IF NOT EXISTS decisions (
        decision_id INTEGER PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE,
        kind TEXT NOT NULL,  -- "schedule" or "failure".
        offered TEXT NOT NULL,  -- JSON: the options and the facts shown.
        chosen TEXT NOT NULL,  -- JSON: what was done.
        source TEXT NOT NULL,  -- "model", "model_retry" or "fallback".
        rejected TEXT,  -- JSON list: why earlier replies were not used.
        started_at TEXT NOT NULL  -- UTC
    ) STRICT
    """,
    "CREATE INDEX IF NOT EXISTS agent_calls_by_run ON agent_calls (run_id, role)",
    "CREATE INDEX IF NOT EXISTS files_by_repository ON files (repository_id)",
    "CREATE INDEX IF NOT EXISTS failures_by_repository ON failures (repository_id)",
    "CREATE INDEX IF NOT EXISTS components_by_file ON components (file_id, position)",
    "CREATE INDEX IF NOT EXISTS dependencies_by_target ON dependencies (depends_on)",
)

# Parts of a file's metadata that are in their own tables.
SEPARATE_TABLES = ("components", "imports", "dependencies")


class DatabaseError(Exception):
    """The database could not be opened or written to."""


class RecordNotFoundError(LookupError):
    """There is nothing in the database with the given ID."""


@dataclass(frozen=True)
class StoredRepository:
    repository_id: str
    # False if only some files have been saved, by using `--file`. Do not build
    # a graph of the whole repository unless this is True.
    is_complete: bool
    source_roots: tuple[SourceRoot, ...]
    failures: dict[str, str]  # Reason for each failure, by file ID.
    warnings: list[str]


@dataclass(frozen=True)
class GeneratedDocstring:
    component_id: str
    input_hash: str  # Identifies the exact messages sent to the model.
    docstring: str | None  # None if there was an error.
    error: str | None = None
    response: str | None = None  # Exactly what the model wrote, if it replied.
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    seconds: float | None = None


@dataclass(frozen=True)
class StoredArtifact:
    file_id: str
    artifact: dict[str, Any] | None  # None if the worker failed.
    error: str | None = None
    chunks: int = 1


@dataclass(frozen=True)
class AgentCall:
    task_id: str
    role: str
    model: str
    attempt: int
    input_hash: str
    waited_seconds: float
    started_at: str  # UTC, in ISO format.
    response: str | None = None
    error: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    seconds: float | None = None


@dataclass(frozen=True)
class Decision:
    kind: str
    offered: dict[str, Any]
    chosen: dict[str, Any]
    source: str
    started_at: str  # UTC, in ISO format.
    rejected: list[str] | None = None


class Database:
    """A connection to the database, which is created if it does not exist.

    Each thread or process needs its own connection. They can all read at the
    same time, even while one of them is writing.
    """

    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        try:
            # Transactions are started explicitly, in _transaction().
            self._connection = sqlite3.connect(
                path, timeout=BUSY_TIMEOUT_SECONDS, autocommit=True
            )
        except sqlite3.Error as error:
            raise DatabaseError(f"cannot open {path}: {error}") from error

        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._create_tables(path)
        except sqlite3.Error as error:
            self.close()
            raise DatabaseError(f"cannot open {path}: {error}") from error
        except DatabaseError:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    # Saving

    def save(self, results: ProcessedRepository) -> None:
        """Save all of the results, or none of them if something goes wrong.

        Results for a whole repository also remove files that no longer exist.
        Results for some of its files leave the other files unchanged.
        """
        try:
            with self._transaction(write=True):
                self._save_repository(results)
                self._remove_old_files(results)
                self._save_files(results)
        except sqlite3.Error as error:
            raise DatabaseError(str(error)) from error

    def _save_repository(self, results: ProcessedRepository) -> None:
        roots = [
            {"path": str(root.path), "kinds": sorted(root.kinds)}
            for root in results.repository.source_roots
        ]
        # Saving some files does not make a complete repository incomplete.
        self._connection.execute(
            """
            INSERT INTO repositories VALUES (?, ?, ?, ?)
            ON CONFLICT (repository_id) DO UPDATE SET
                is_complete = max(is_complete, excluded.is_complete),
                source_roots = excluded.source_roots,
                warnings = excluded.warnings
            """,
            (
                results.repository.repository_id,
                results.is_complete,
                _to_json(roots),
                _to_json(results.warnings),
            ),
        )

    def _remove_old_files(self, results: ProcessedRepository) -> None:
        repository_id = results.repository.repository_id
        if results.is_complete:
            old_files = self._file_ids(repository_id) - results.files.keys()
            self._execute_for_each(
                "DELETE FROM failures WHERE repository_id = ?", [repository_id]
            )
        else:
            # A file that fails must not keep results from an earlier version.
            old_files = results.failures.keys()
            self._execute_for_each(
                "DELETE FROM failures WHERE file_id = ?",
                [*results.files, *results.failures],
            )
        self._execute_for_each("DELETE FROM files WHERE file_id = ?", old_files)
        self._connection.executemany(
            "INSERT INTO failures VALUES (?, ?, ?)",
            [
                (file_id, repository_id, reason)
                for file_id, reason in results.failures.items()
            ],
        )

    def _save_files(self, results: ProcessedRepository) -> None:
        # Save every file first, because dependencies refer to other files.
        for file in results.files.values():
            self._save_file(file)
        for file in results.files.values():
            self._save_components(file.metadata)
            self._save_imports(file.metadata)
            self._save_dependencies(file.metadata)

    def _save_file(self, file: ProcessedFile) -> None:
        metadata = file.metadata
        data = {
            key: value
            for key, value in metadata.to_dict().items()
            if key not in SEPARATE_TABLES
        }
        self._connection.execute(
            """
            INSERT INTO files VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (file_id) DO UPDATE SET
                repository_id = excluded.repository_id,
                path = excluded.path,
                role = excluded.role,
                encoding = excluded.encoding,
                cleaned_source = excluded.cleaned_source,
                metadata = excluded.metadata
            """,
            (
                metadata.file_id,
                metadata.repository_id,
                metadata.path,
                metadata.role,
                file.encoding,
                file.cleaned_text,
                _to_json(data),
            ),
        )

    def _save_components(self, metadata: FileMetadata) -> None:
        current = {component.component_id for component in metadata.components}
        rows = self._connection.execute(
            "SELECT component_id FROM components WHERE file_id = ?",
            (metadata.file_id,),
        )
        saved = {row["component_id"] for row in rows}
        self._execute_for_each(
            "DELETE FROM components WHERE component_id = ?", saved - current
        )
        self._connection.executemany(
            """
            INSERT INTO components VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (component_id) DO UPDATE SET
                file_id = excluded.file_id,
                position = excluded.position,
                kind = excluded.kind,
                qualified_name = excluded.qualified_name,
                has_docstring = excluded.has_docstring,
                metadata = excluded.metadata
            """,
            [
                (
                    component.component_id,
                    metadata.file_id,
                    position,
                    component.kind,
                    component.qualified_name,
                    component.docstring is not None,
                    _to_json(asdict(component)),
                )
                for position, component in enumerate(metadata.components)
            ],
        )

    def _save_imports(self, metadata: FileMetadata) -> None:
        self._connection.execute(
            "DELETE FROM imports WHERE file_id = ?", (metadata.file_id,)
        )
        self._connection.executemany(
            "INSERT INTO imports VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    metadata.file_id,
                    position,
                    item.module,
                    item.name,
                    item.resolution.status if item.resolution else None,
                    _to_json(asdict(item)),
                )
                for position, item in enumerate(metadata.imports)
            ],
        )

    def _save_dependencies(self, metadata: FileMetadata) -> None:
        self._connection.execute(
            "DELETE FROM dependencies WHERE file_id = ?", (metadata.file_id,)
        )
        self._connection.executemany(
            "INSERT INTO dependencies VALUES (?, ?, ?, ?)",
            [
                (
                    metadata.file_id,
                    dependency.file_id,
                    dependency.type_checking_only,
                    dependency.in_function_only,
                )
                for dependency in metadata.dependencies
            ],
        )

    def create_run(
        self, run_id: str, configuration: str, details: dict[str, Any]
    ) -> None:
        """Create a run, or continue one that has exactly the same details.

        Mixing different prompts, models or settings in one run would make its
        results meaningless, so that is an error.
        """
        saved = _to_json(details)
        try:
            with self._transaction(write=True):
                row = self._connection.execute(
                    "SELECT * FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if row is None:
                    self._connection.execute(
                        "INSERT INTO runs VALUES (?, ?, ?, ?)",
                        (
                            run_id,
                            configuration,
                            saved,
                            datetime.now(UTC).isoformat(timespec="seconds"),
                        ),
                    )
                    return
        except sqlite3.Error as error:
            raise DatabaseError(str(error)) from error
        if (row["configuration"], json.loads(row["details"])) != (
            configuration,
            json.loads(saved),
        ):
            raise DatabaseError(
                f"run {run_id} already exists with different details, "
                "so use another name"
            )

    def save_docstring(self, run_id: str, result: GeneratedDocstring) -> None:
        """Save one result, replacing any earlier one for the same component."""
        values = {
            key: _replace_surrogates(value) for key, value in asdict(result).items()
        }
        try:
            with self._transaction(write=True):
                self._connection.execute(
                    """
                    INSERT OR REPLACE INTO generated_docstrings VALUES (
                        :run_id, :component_id, :input_hash, :docstring, :error,
                        :response, :finish_reason, :input_tokens, :output_tokens,
                        :reasoning_tokens, :seconds
                    )
                    """,
                    {"run_id": run_id, **values},
                )
        except sqlite3.Error as error:
            raise DatabaseError(str(error)) from error

    def save_artifact(self, run_id: str, result: StoredArtifact) -> None:
        """Save one file's artifact, replacing any earlier one in the run."""
        artifact = None if result.artifact is None else _to_json(result.artifact)
        try:
            with self._transaction(write=True):
                self._connection.execute(
                    "INSERT OR REPLACE INTO artifacts VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        result.file_id,
                        artifact,
                        _replace_surrogates(result.error),
                        result.chunks,
                        datetime.now(UTC).isoformat(timespec="seconds"),
                    ),
                )
        except sqlite3.Error as error:
            raise DatabaseError(str(error)) from error

    def save_agent_call(self, run_id: str, call: AgentCall) -> None:
        values = {key: _replace_surrogates(value) for key, value in asdict(call).items()}
        try:
            with self._transaction(write=True):
                self._connection.execute(
                    """
                    INSERT INTO agent_calls (
                        run_id, task_id, role, model, attempt, input_hash,
                        response, error, finish_reason, input_tokens,
                        output_tokens, reasoning_tokens, seconds, waited_seconds,
                        started_at
                    ) VALUES (
                        :run_id, :task_id, :role, :model, :attempt, :input_hash,
                        :response, :error, :finish_reason, :input_tokens,
                        :output_tokens, :reasoning_tokens, :seconds,
                        :waited_seconds, :started_at
                    )
                    """,
                    {"run_id": run_id, **values},
                )
        except sqlite3.Error as error:
            raise DatabaseError(str(error)) from error

    def save_decision(self, run_id: str, decision: Decision) -> None:
        try:
            with self._transaction(write=True):
                self._connection.execute(
                    """
                    INSERT INTO decisions (
                        run_id, kind, offered, chosen, source, rejected, started_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        decision.kind,
                        _to_json(decision.offered),
                        _to_json(decision.chosen),
                        decision.source,
                        None if decision.rejected is None else _to_json(decision.rejected),
                        decision.started_at,
                    ),
                )
        except sqlite3.Error as error:
            raise DatabaseError(str(error)) from error

    # Looking things up

    def get_decisions(self, run_id: str) -> list[Decision]:
        """Return a run's decisions in the order they were made."""
        with self._transaction():
            self._get_row("runs", "run_id", run_id)
            rows = self._connection.execute(
                "SELECT * FROM decisions WHERE run_id = ? ORDER BY decision_id",
                (run_id,),
            ).fetchall()
        return [
            Decision(
                kind=row["kind"],
                offered=json.loads(row["offered"]),
                chosen=json.loads(row["chosen"]),
                source=row["source"],
                started_at=row["started_at"],
                rejected=None if row["rejected"] is None else json.loads(row["rejected"]),
            )
            for row in rows
        ]

    def get_artifacts(self, run_id: str) -> dict[str, StoredArtifact]:
        """Return a run's artifacts so far, by file ID."""
        with self._transaction():
            self._get_row("runs", "run_id", run_id)
            rows = self._connection.execute(
                "SELECT * FROM artifacts WHERE run_id = ? ORDER BY file_id",
                (run_id,),
            ).fetchall()
        return {
            row["file_id"]: StoredArtifact(
                file_id=row["file_id"],
                artifact=None if row["artifact"] is None else json.loads(row["artifact"]),
                error=row["error"],
                chunks=row["chunks"],
            )
            for row in rows
        }

    def get_agent_calls(self, run_id: str) -> list[AgentCall]:
        """Return a run's calls in the order they were saved."""
        with self._transaction():
            self._get_row("runs", "run_id", run_id)
            rows = self._connection.execute(
                "SELECT * FROM agent_calls WHERE run_id = ? ORDER BY call_id",
                (run_id,),
            ).fetchall()
        calls = []
        for row in rows:
            values = dict(row)
            del values["run_id"], values["call_id"]
            calls.append(AgentCall(**values))
        return calls

    def get_run_details(self, run_id: str) -> dict[str, Any]:
        return json.loads(self._get_row("runs", "run_id", run_id)["details"])

    def get_docstrings(self, run_id: str) -> dict[str, GeneratedDocstring]:
        """Return a run's results so far, by component ID."""
        with self._transaction():
            self._get_row("runs", "run_id", run_id)
            rows = self._connection.execute(
                "SELECT * FROM generated_docstrings WHERE run_id = ? "
                "ORDER BY component_id",
                (run_id,),
            ).fetchall()
        results = {}
        for row in rows:
            values = dict(row)
            del values["run_id"]
            results[row["component_id"]] = GeneratedDocstring(**values)
        return results

    def snapshot(self) -> AbstractContextManager[None]:
        """Make several lookups see the same version of the data.

        Use this in a `with` statement when another process could save new
        results between the lookups.
        """
        return self._transaction()

    def get_repository(self, repository_id: str) -> StoredRepository:
        with self._transaction():
            row = self._get_row("repositories", "repository_id", repository_id)
            failures = self._connection.execute(
                "SELECT * FROM failures WHERE repository_id = ? ORDER BY file_id",
                (repository_id,),
            ).fetchall()
        return StoredRepository(
            repository_id=repository_id,
            is_complete=bool(row["is_complete"]),
            source_roots=tuple(
                SourceRoot(
                    PurePosixPath(root["path"]),
                    frozenset(RootKind(kind) for kind in root["kinds"]),
                )
                for root in json.loads(row["source_roots"])
            ),
            failures={failure["file_id"]: failure["reason"] for failure in failures},
            warnings=json.loads(row["warnings"]),
        )

    def get_file_ids(
        self, repository_id: str, role: FileRole | None = None
    ) -> list[str]:
        """Return the IDs of the saved files in a repository.

        With a role, only return the files that have it.
        """
        with self._transaction():
            self._get_row("repositories", "repository_id", repository_id)
            rows = self._connection.execute(
                """
                SELECT file_id FROM files
                WHERE repository_id = :repository_id
                    AND (:role IS NULL OR role = :role)
                ORDER BY file_id
                """,
                {"repository_id": repository_id, "role": role},
            ).fetchall()
        return [row["file_id"] for row in rows]

    def get_cleaned_source(self, file_id: str) -> str:
        """Return a file's cleaned source, which is what agents should be given.

        Unlike the metadata, it does not contain the original docstrings.
        """
        return self._get_row("files", "file_id", file_id)["cleaned_source"]

    def get_component_source(self, component_id: str) -> str:
        """Return one component's cleaned source, including its decorators."""
        with self._transaction():
            row = self._get_row("components", "component_id", component_id)
            source = self.get_cleaned_source(row["file_id"])
        lines = component_from_dict(json.loads(row["metadata"])).lines
        # Only "\n" ends a line. str.splitlines() also splits on others.
        selected = source.split("\n")[lines.cleaned_start - 1 : lines.cleaned_end]
        return "\n".join(selected) + "\n"

    def get_encoding(self, file_id: str) -> str:
        """Return the encoding to use when writing a version of the file."""
        return self._get_row("files", "file_id", file_id)["encoding"]

    def get_metadata(self, file_id: str) -> FileMetadata:
        """Return a file's metadata, including the original docstrings."""
        with self._transaction():
            row = self._get_row("files", "file_id", file_id)
            data: dict[str, Any] = json.loads(row["metadata"])
            for table in ("components", "imports"):
                rows = self._connection.execute(
                    f"SELECT metadata FROM {table} WHERE file_id = ? ORDER BY position",
                    (file_id,),
                )
                data[table] = [json.loads(item["metadata"]) for item in rows]
            dependencies = self.get_dependencies(file_id)
        data["dependencies"] = [asdict(dependency) for dependency in dependencies]
        return metadata_from_dict(data)

    def get_component(self, component_id: str) -> ClassComponent | FunctionComponent:
        """Return a component's metadata, including its original docstring."""
        row = self._get_row("components", "component_id", component_id)
        return component_from_dict(json.loads(row["metadata"]))

    def get_dependencies(self, file_id: str) -> list[Dependency]:
        """Return a file's direct dependencies."""
        with self._transaction():
            # An unknown file is an error, not a file without dependencies.
            self._get_row("files", "file_id", file_id)
            rows = self._connection.execute(
                "SELECT * FROM dependencies WHERE file_id = ? ORDER BY depends_on",
                (file_id,),
            ).fetchall()
        return [_to_dependency(row) for row in rows]

    def get_repository_dependencies(
        self, repository_id: str
    ) -> dict[str, list[Dependency]]:
        """Return the direct dependencies of every saved file in a repository.

        Files without dependencies are included, with an empty list.
        """
        with self._transaction():
            dependencies: dict[str, list[Dependency]] = {
                file_id: [] for file_id in self.get_file_ids(repository_id)
            }
            rows = self._connection.execute(
                """
                SELECT dependencies.* FROM dependencies JOIN files USING (file_id)
                WHERE repository_id = ? ORDER BY file_id, depends_on
                """,
                (repository_id,),
            ).fetchall()
        for row in rows:
            dependencies[row["file_id"]].append(_to_dependency(row))
        return dependencies

    def get_all_dependencies(self, file_id: str) -> list[str]:
        """Return the IDs of a file's direct and indirect dependencies."""
        with self._transaction():
            self._get_row("files", "file_id", file_id)
            # UNION leaves out files already found, so cycles do not repeat
            # forever.
            rows = self._connection.execute(
                """
                WITH RECURSIVE found (file_id) AS (
                    SELECT depends_on FROM dependencies WHERE file_id = :file_id
                    UNION
                    SELECT dependencies.depends_on
                    FROM dependencies JOIN found USING (file_id)
                )
                SELECT file_id FROM found WHERE file_id != :file_id ORDER BY file_id
                """,
                {"file_id": file_id},
            ).fetchall()
        return [row["file_id"] for row in rows]

    def _file_ids(self, repository_id: str) -> set[str]:
        rows = self._connection.execute(
            "SELECT file_id FROM files WHERE repository_id = ?", (repository_id,)
        )
        return {row["file_id"] for row in rows}

    def _get_row(self, table: str, key: str, value: str) -> sqlite3.Row:
        # The table and key always come from this file, never from user input.
        row = self._connection.execute(
            f"SELECT * FROM {table} WHERE {key} = ?", (value,)
        ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"{value} is not in the {table} table")
        return row

    def _execute_for_each(self, statement: str, values: Iterable[str]) -> None:
        self._connection.executemany(statement, [(value,) for value in values])

    # Setup

    def _create_tables(self, path: Path | str) -> None:
        self._use_write_ahead_log()
        with self._transaction(write=True):
            version = self._connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, SCHEMA_VERSION):  # A new database has version 0.
                raise DatabaseError(
                    f"{path} uses database version {version}, "
                    f"but this code needs version {SCHEMA_VERSION}"
                )
            for statement in SCHEMA:
                self._connection.execute(statement)
            self._connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _use_write_ahead_log(self) -> None:
        """Use the mode in which reading and writing do not block each other.

        If several connections change the mode of a new database at once,
        SQLite can report that it is busy without waiting, so try again.
        """
        deadline = time.monotonic() + BUSY_TIMEOUT_SECONDS
        while True:
            try:
                self._connection.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as error:
                # The lowest 8 bits are the main error code.
                is_busy = error.sqlite_errorcode & 0xFF == sqlite3.SQLITE_BUSY
                if not is_busy or time.monotonic() > deadline:
                    raise
            time.sleep(0.01)

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[None]:
        """Make several statements act as one.

        Reads all see the same version of the data. Writes are all undone if
        there is an error. A read inside another transaction joins it.
        """
        if self._connection.in_transaction and not write:
            yield
            return
        # Taking the write lock at the start avoids failing partway through.
        self._connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield
            self._connection.execute("COMMIT")
        except BaseException:
            # SQLite has already undone the changes after some errors, such as
            # a full disk.
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            raise


def _replace_surrogates(value: Any) -> Any:
    """Replace characters that SQLite cannot store, which a model could write."""
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace").decode("utf-8")
    return value


def _to_dependency(row: sqlite3.Row) -> Dependency:
    return Dependency(
        file_id=row["depends_on"],
        type_checking_only=bool(row["type_checking_only"]),
        in_function_only=bool(row["in_function_only"]),
    )


def _to_json(value: Any) -> str:
    # Keep the default of escaping non-ASCII characters. Strings in source code
    # can contain characters that SQLite cannot store directly.
    return json.dumps(value)
