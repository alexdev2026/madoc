"""Run journal: SQLite (stdlib ``sqlite3``), the source of truth for resume.

Semantic artifacts live in the ArtifactStore; everything about EXECUTION lives
here (spec: execution status is kept separately from generation knowledge).

Durability rules (the executor relies on them):
  * every write commits before returning (WAL mode);
  * a worker task is saved SUCCEEDED only after ``store.put_artifact`` returned;
  * a writer task is saved SUCCEEDED only after ``save_docstring`` returned.
Used only from the executor's main thread.

Schema (suggested; tests use only the methods below):
  runs(run_id PK, mode, plan_hash, index_hash, config_hash, status, created_at, updated_at)
  task_state(run_id, task_id, status, attempts, last_error, PK(run_id, task_id))
  attempts(run_id, task_id, attempt, outcome, error, input_tokens, output_tokens,
           llm_calls, latency_s, manifest_json, ts)
  docstrings(run_id, component_id, docstring, PK(run_id, component_id))
  partials(run_id, task_id, artifact_json, PK(run_id, task_id))   chunk outputs
  run_meta(run_id, key, value_json)       who/what ran it: system, agents, policies, config, summary
  sessions(run_id, session, started_at, ended_at, status, info_json)   one row per run()/resume call

Chunk-worker outputs are journaled (not put in the ArtifactStore, which is keyed
by file and holds only complete artifacts) so combine can run after a resume.
A chunk task is saved SUCCEEDED only after ``save_partial`` returned.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from madoc.contracts.agents import ComponentSemantics, SemanticArtifact, Usage
from madoc.orchestration.context import ContextManifest
from madoc.orchestration.core import TaskState, TaskStatus
from madoc.orchestration.errors import ResumeMismatch

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, mode TEXT NOT NULL, plan_hash TEXT NOT NULL, index_hash TEXT NOT NULL,
    config_hash TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS task_state (
    run_id TEXT NOT NULL, task_id TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL,
    last_error TEXT, PRIMARY KEY (run_id, task_id));
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, task_id TEXT NOT NULL,
    attempt INTEGER NOT NULL, outcome TEXT NOT NULL, error TEXT, input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL, llm_calls INTEGER NOT NULL, latency_s REAL NOT NULL,
    manifest_json TEXT, ts TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS attempts_by_task ON attempts (run_id, task_id, attempt);
CREATE TABLE IF NOT EXISTS docstrings (
    run_id TEXT NOT NULL, component_id TEXT NOT NULL, docstring TEXT NOT NULL,
    PRIMARY KEY (run_id, component_id));
CREATE TABLE IF NOT EXISTS partials (
    run_id TEXT NOT NULL, task_id TEXT NOT NULL, artifact_json TEXT NOT NULL,
    PRIMARY KEY (run_id, task_id));
CREATE TABLE IF NOT EXISTS run_meta (
    run_id TEXT NOT NULL, key TEXT NOT NULL, value_json TEXT NOT NULL, PRIMARY KEY (run_id, key));
CREATE TABLE IF NOT EXISTS sessions (
    run_id TEXT NOT NULL, session INTEGER NOT NULL, started_at TEXT NOT NULL, ended_at TEXT,
    status TEXT NOT NULL, info_json TEXT NOT NULL, PRIMARY KEY (run_id, session));
"""


def artifact_to_json(a: SemanticArtifact) -> str:
    """Canonical JSON for a SemanticArtifact (shared by the journal and stores)."""
    return _artifact_to_json(a)


def artifact_from_json(text: str) -> SemanticArtifact:
    return _artifact_from_json(text)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _artifact_to_json(a: SemanticArtifact) -> str:
    return json.dumps({
        "file_id": a.file_id, "purpose": a.purpose,
        "components": [{"component_id": c.component_id, "data": dict(c.data)} for c in a.components],
        "uncertainties": list(a.uncertainties), "partial": a.partial, "chunk_index": a.chunk_index,
        "metadata": dict(a.metadata),
    }, sort_keys=True)  # no default=: non-JSON data fails loudly instead of changing type


def _artifact_from_json(text: str) -> SemanticArtifact:
    d = json.loads(text)
    return SemanticArtifact(
        file_id=d["file_id"], purpose=d["purpose"],
        components=tuple(ComponentSemantics(c["component_id"], c["data"]) for c in d["components"]),
        uncertainties=tuple(d["uncertainties"]), partial=d["partial"], chunk_index=d["chunk_index"],
        metadata=d["metadata"],
    )


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    mode: str
    plan_hash: str
    index_hash: str
    config_hash: str
    status: str  # "running" | "finished" | "stopped" | "interrupted"


class RunJournal:
    def __init__(self, path: str | Path) -> None:
        """Open (creating if needed) the database and schema."""
        self._conn = sqlite3.connect(str(path), isolation_level=None)  # we manage transactions
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.executescript(_SCHEMA)
        self._depth = 0

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Group several writes into ONE transaction (all-or-nothing on a crash).
        Nested batches join the outer one."""
        if self._depth == 0:
            self._conn.execute("BEGIN IMMEDIATE")
        self._depth += 1
        try:
            yield
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                self._conn.execute("ROLLBACK")
            raise
        self._depth -= 1
        if self._depth == 0:
            self._conn.execute("COMMIT")

    def _write(self, sql: str, params: tuple[Any, ...]) -> None:
        with self.batch():  # a lone write is its own committed transaction
            self._conn.execute(sql, params)

    # runs
    def create_run(self, run_id: str, *, mode: str, plan_hash: str, index_hash: str, config_hash: str) -> None:
        """Insert a run with status "running". Existing run_id -> ValueError."""
        if self.get_run(run_id) is not None:
            raise ValueError(f"run {run_id!r} already exists")
        now = _now()
        self._write("INSERT INTO runs VALUES (?, ?, ?, ?, ?, 'running', ?, ?)",
                    (run_id, mode, plan_hash, index_hash, config_hash, now, now))

    def get_run(self, run_id: str) -> RunInfo | None:
        row = self._conn.execute(
            "SELECT run_id, mode, plan_hash, index_hash, config_hash, status FROM runs WHERE run_id = ?",
            (run_id,)).fetchone()
        return RunInfo(**dict(row)) if row else None

    def set_run_status(self, run_id: str, status: str) -> None:
        self._write("UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?", (status, _now(), run_id))

    def check_resumable(self, run_id: str, *, plan_hash: str) -> RunInfo:
        """ResumeMismatch if the run is unknown or its plan_hash differs (message
        must say which). Returns the RunInfo otherwise."""
        info = self.get_run(run_id)
        if info is None:
            raise ResumeMismatch(f"cannot resume: run {run_id!r} is not in the journal")
        if info.plan_hash != plan_hash:
            raise ResumeMismatch(f"cannot resume {run_id!r}: plan hash differs (journal {info.plan_hash[:12]}, "
                                 f"now {plan_hash[:12]}); the index, config or mode changed")
        return info

    # task state
    def save_task_state(self, run_id: str, task_id: str, state: TaskState) -> None:
        self._write("INSERT OR REPLACE INTO task_state VALUES (?, ?, ?, ?, ?)",
                    (run_id, task_id, state.status.value, state.attempts, state.last_error))

    def load_task_states(self, run_id: str) -> dict[str, TaskState]:
        rows = self._conn.execute(
            "SELECT task_id, status, attempts, last_error FROM task_state WHERE run_id = ? ORDER BY task_id",
            (run_id,)).fetchall()
        return {r["task_id"]: TaskState(TaskStatus(r["status"]), r["attempts"], r["last_error"]) for r in rows}

    # attempts / usage / manifests
    def record_attempt(self, run_id: str, task_id: str, attempt: int, *, outcome: str,
                       error: str | None, usage: Usage, manifest: ContextManifest | None) -> None:
        """``outcome``: "succeeded" | "retry" | "failed" | "context_limit" | "interrupted"."""
        manifest_json = json.dumps(dataclasses.asdict(manifest), sort_keys=True) if manifest else None
        self._write("INSERT INTO attempts (run_id, task_id, attempt, outcome, error, input_tokens, output_tokens, "
                    "llm_calls, latency_s, manifest_json, ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (run_id, task_id, attempt, outcome, error, usage.input_tokens, usage.output_tokens,
                     usage.llm_calls, usage.latency_s, manifest_json, _now()))

    def attempts(self, run_id: str, task_id: str | None = None) -> list[dict[str, Any]]:
        """Attempt rows as dicts (keys = column names, manifest decoded to a dict
        or None), ordered by (task_id, attempt)."""
        sql = ("SELECT run_id, task_id, attempt, outcome, error, input_tokens, output_tokens, llm_calls, "
               "latency_s, manifest_json, ts FROM attempts WHERE run_id = ?")
        params: tuple[Any, ...] = (run_id,)
        if task_id is not None:
            sql += " AND task_id = ?"
            params += (task_id,)
        rows = self._conn.execute(sql + " ORDER BY task_id, attempt, id", params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            raw = d.pop("manifest_json")
            d["manifest"] = json.loads(raw) if raw else None
            out.append(d)
        return out

    # outputs
    def save_docstring(self, run_id: str, component_id: str, docstring: str) -> None:
        self._write("INSERT OR REPLACE INTO docstrings VALUES (?, ?, ?)", (run_id, component_id, docstring))

    def docstrings(self, run_id: str) -> dict[str, str]:
        rows = self._conn.execute(
            "SELECT component_id, docstring FROM docstrings WHERE run_id = ? ORDER BY component_id",
            (run_id,)).fetchall()
        return {r["component_id"]: r["docstring"] for r in rows}

    # chunk partials
    def save_partial(self, run_id: str, task_id: str, artifact: SemanticArtifact) -> None:
        """Upsert. Must round-trip exactly (tuples stay tuples, metadata kept)."""
        self._write("INSERT OR REPLACE INTO partials VALUES (?, ?, ?)", (run_id, task_id, _artifact_to_json(artifact)))

    def load_partial(self, run_id: str, task_id: str) -> SemanticArtifact | None:
        row = self._conn.execute("SELECT artifact_json FROM partials WHERE run_id = ? AND task_id = ?",
                                 (run_id, task_id)).fetchone()
        return _artifact_from_json(row["artifact_json"]) if row else None

    # run metadata (JSON values) and sessions
    def set_meta(self, run_id: str, key: str, value: Any) -> None:
        self._write("INSERT OR REPLACE INTO run_meta VALUES (?, ?, ?)",
                    (run_id, key, json.dumps(value, sort_keys=True)))

    def meta(self, run_id: str) -> dict[str, Any]:
        rows = self._conn.execute("SELECT key, value_json FROM run_meta WHERE run_id = ? ORDER BY key",
                                  (run_id,)).fetchall()
        return {r["key"]: json.loads(r["value_json"]) for r in rows}

    def start_session(self, run_id: str, info: dict[str, Any]) -> int:
        """Record the start of one run()/resume call; returns its 1-based number."""
        row = self._conn.execute("SELECT COALESCE(MAX(session), 0) + 1 FROM sessions WHERE run_id = ?",
                                 (run_id,)).fetchone()
        n = int(row[0])
        self._write("INSERT INTO sessions VALUES (?, ?, ?, NULL, 'running', ?)",
                    (run_id, n, _now(), json.dumps(info, sort_keys=True)))
        return n

    def end_session(self, run_id: str, session: int, status: str, info: dict[str, Any]) -> None:
        """Close a session; ``info`` is merged into what start_session recorded."""
        row = self._conn.execute("SELECT info_json FROM sessions WHERE run_id = ? AND session = ?",
                                 (run_id, session)).fetchone()
        merged = {**(json.loads(row["info_json"]) if row else {}), **info}
        self._write("UPDATE sessions SET ended_at = ?, status = ?, info_json = ? WHERE run_id = ? AND session = ?",
                    (_now(), status, json.dumps(merged, sort_keys=True), run_id, session))

    def sessions(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT session, started_at, ended_at, status, info_json FROM sessions "
                                  "WHERE run_id = ? ORDER BY session", (run_id,)).fetchall()
        return [{"session": r["session"], "started_at": r["started_at"], "ended_at": r["ended_at"],
                 "status": r["status"], **json.loads(r["info_json"])} for r in rows]
