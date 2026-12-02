"""SKELETON persistent ArtifactStore on SQLite (stands in for the Qdrant store).

Durable on return (WAL, synchronous=FULL), idempotent upsert by file_id,
safe to call from several threads. ``namespace`` keeps several runs' artifacts
apart in one database: a first answer to the store-keying question (review b2).
For example, use the run id, so a degraded run never reads another run's artifact.

    [store]
    factory = "madoc.skeletons.store:SQLiteArtifactStore"
    options = { path = "runs/artifacts.sqlite", namespace = "madoc_d-v1" }
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from madoc.contracts.agents import SemanticArtifact
from madoc.orchestration.journal import artifact_from_json, artifact_to_json


class SQLiteArtifactStore:
    def __init__(self, path: str | Path, namespace: str = "") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path, self.namespace = str(path), namespace
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("CREATE TABLE IF NOT EXISTS artifacts (namespace TEXT NOT NULL, file_id TEXT NOT NULL, "
                           "artifact_json TEXT NOT NULL, PRIMARY KEY (namespace, file_id))")

    def put_artifact(self, artifact: SemanticArtifact) -> None:
        blob = artifact_to_json(artifact)
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO artifacts VALUES (?, ?, ?)",
                               (self.namespace, artifact.file_id, blob))

    def get_artifact(self, file_id: str) -> SemanticArtifact | None:
        with self._lock:
            row = self._conn.execute("SELECT artifact_json FROM artifacts WHERE namespace = ? AND file_id = ?",
                                     (self.namespace, file_id)).fetchone()
        return artifact_from_json(row[0]) if row else None

    def file_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT file_id FROM artifacts WHERE namespace = ? ORDER BY file_id",
                                      (self.namespace,)).fetchall()
        return [r[0] for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def describe(self) -> dict[str, str]:
        return {"implementation": "skeleton-sqlite", "path": self.path, "namespace": self.namespace}
