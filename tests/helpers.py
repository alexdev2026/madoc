"""Plain helper functions shared by tests (import with ``from helpers import ...``)."""

from __future__ import annotations

from madoc.contracts.agents import ComponentSemantics, SemanticArtifact
from madoc.contracts.repo import RepoIndex
from madoc.contracts.store import InMemoryArtifactStore


def fid(repo_id: str, path: str) -> str:
    return f"{repo_id}::{path}"


def cid(repo_id: str, path: str, qualname: str) -> str:
    return f"{repo_id}::{path}::{qualname}"


def full_artifact(index: RepoIndex, file_id: str, tag: str = "") -> SemanticArtifact:
    """An artifact covering every component of a file (what a perfect worker returns)."""
    return SemanticArtifact(
        file_id=file_id,
        purpose=f"Purpose of {file_id}{tag}",
        components=tuple(ComponentSemantics(c.component_id, {"behavior": f"Behavior of {c.component_id}"})
                         for c in index.components_in(file_id)),
    )


def store_with_artifacts(index: RepoIndex, file_ids=None) -> InMemoryArtifactStore:
    store = InMemoryArtifactStore()
    for f in (file_ids if file_ids is not None else index.files):
        store.put_artifact(full_artifact(index, f))
    return store
