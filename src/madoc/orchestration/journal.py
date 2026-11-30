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

Chunk-worker outputs are journaled (not put in the ArtifactStore, which is keyed
by file and holds only complete artifacts) so combine can run after a resume.
A chunk task is saved SUCCEEDED only after ``save_partial`` returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from madoc.contracts.agents import SemanticArtifact, Usage
from madoc.orchestration.context import ContextManifest
from madoc.orchestration.core import TaskState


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
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    # runs
    def create_run(self, run_id: str, *, mode: str, plan_hash: str, index_hash: str, config_hash: str) -> None:
        """Insert a run with status "running". Existing run_id -> ValueError."""
        raise NotImplementedError

    def get_run(self, run_id: str) -> RunInfo | None:
        raise NotImplementedError

    def set_run_status(self, run_id: str, status: str) -> None:
        raise NotImplementedError

    def check_resumable(self, run_id: str, *, plan_hash: str) -> RunInfo:
        """ResumeMismatch if the run is unknown or its plan_hash differs (message
        must say which). Returns the RunInfo otherwise."""
        raise NotImplementedError

    # task state
    def save_task_state(self, run_id: str, task_id: str, state: TaskState) -> None:
        raise NotImplementedError

    def load_task_states(self, run_id: str) -> dict[str, TaskState]:
        raise NotImplementedError

    # attempts / usage / manifests
    def record_attempt(self, run_id: str, task_id: str, attempt: int, *, outcome: str,
                       error: str | None, usage: Usage, manifest: ContextManifest | None) -> None:
        """``outcome``: "succeeded" | "retry" | "failed" | "context_limit" | "interrupted"."""
        raise NotImplementedError

    def attempts(self, run_id: str, task_id: str | None = None) -> list[dict[str, Any]]:
        """Attempt rows as dicts (keys = column names, manifest decoded to a dict
        or None), ordered by (task_id, attempt)."""
        raise NotImplementedError

    # outputs
    def save_docstring(self, run_id: str, component_id: str, docstring: str) -> None:
        raise NotImplementedError

    def docstrings(self, run_id: str) -> dict[str, str]:
        raise NotImplementedError

    # chunk partials
    def save_partial(self, run_id: str, task_id: str, artifact: SemanticArtifact) -> None:
        """Upsert. Must round-trip exactly (tuples stay tuples, metadata kept)."""
        raise NotImplementedError

    def load_partial(self, run_id: str, task_id: str) -> SemanticArtifact | None:
        raise NotImplementedError
