"""Artifact store contract.

The production implementation is Qdrant-backed (payload = artifact + metadata,
vector = embedding) and owned by the storage/embedding side of the team. The
orchestrator needs only ID lookup; similarity search is optional and not used
by MADoc-D's core path.

Contract: ``put_artifact`` is an idempotent upsert keyed by ``file_id`` and must
be durable before it returns (the orchestrator marks a worker task SUCCEEDED
only after ``put_artifact`` returns, and resume relies on that ordering).
"""

from __future__ import annotations

import threading
from typing import Protocol

from madoc.contracts.agents import SemanticArtifact


class ArtifactStore(Protocol):
    def put_artifact(self, artifact: SemanticArtifact) -> None: ...

    def get_artifact(self, file_id: str) -> SemanticArtifact | None: ...


class InMemoryArtifactStore:
    """Thread-safe dict store for tests and dry runs."""

    def __init__(self) -> None:
        self._data: dict[str, SemanticArtifact] = {}
        self._lock = threading.Lock()

    def put_artifact(self, artifact: SemanticArtifact) -> None:
        with self._lock:
            self._data[artifact.file_id] = artifact

    def get_artifact(self, file_id: str) -> SemanticArtifact | None:
        with self._lock:
            return self._data.get(file_id)

    def file_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._data)
