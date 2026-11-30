"""Repository index contract: what the preprocessor hands to the orchestrator.

This is the seam between the preprocessing team and the orchestrator. The
orchestrator relies ONLY on the required fields below. Anything else the
preprocessor wants to record (parameter types, explicit exceptions, decorators,
callers, ...) goes in the free-form ``metadata`` mapping and is passed through
to agents untouched, so the preprocessing schema can evolve without breaking
orchestration.

ID scheme (stable, human-readable, deterministic):
    file_id      = "{repo_id}::{posix relpath}"          e.g. "demo::utils.py"
    component_id = "{file_id}::{qualname}"                e.g. "demo::utils.py::clean_data"
A qualname that repeats within one file (conditional definitions, property
setters) gets a "#n" suffix on the 2nd+ occurrence: "Foo.x", "Foo.x#2".
``typing.overload`` stubs are not components.

Components are module-level functions/classes and members of classes (at any
class depth). Nothing defined inside a FUNCTION body is a component; calls made
there are attributed to the enclosing component. ``parent_id`` is set exactly
for class members, so "top-level" means ``parent_id is None``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

ComponentKind = Literal["function", "async_function", "class", "method", "async_method"]


@dataclass(frozen=True)
class FileRecord:
    """One cleaned Python file."""

    file_id: str
    path: str  # posix path relative to repo root
    module: str  # dotted module name, e.g. "itsdangerous.signer"
    source: str  # CLEANED source (reference docstrings already removed)
    internal_dependencies: tuple[str, ...] = ()  # file_ids this file imports from
    unresolved_imports: tuple[str, ...] = ()  # dotted names that look internal but did not resolve
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ComponentRecord:
    """One function / async function / class / method found in a cleaned file."""

    component_id: str
    file_id: str
    qualname: str
    kind: ComponentKind
    start_line: int  # 1-based, inclusive, in the CLEANED source (decorators included)
    end_line: int  # 1-based, inclusive
    eligible: bool  # is this a docstring-generation target?
    has_reference: bool = False  # had an original docstring (reference text lives elsewhere)
    parent_id: str | None = None  # enclosing class component_id for methods / nested classes
    bases: tuple[str, ...] = ()  # resolved internal component_ids of base classes
    calls: tuple[str, ...] = ()  # resolved internal component_ids this component calls
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RepoIndex:
    """Everything the orchestrator knows statically about one repository."""

    repo_id: str
    files: Mapping[str, FileRecord]
    components: Mapping[str, ComponentRecord]

    def components_in(self, file_id: str) -> list[ComponentRecord]:
        """Components of a file in source order (start_line, then component_id)."""
        comps = [c for c in self.components.values() if c.file_id == file_id]
        return sorted(comps, key=lambda c: (c.start_line, c.component_id))

    def eligible_components(self) -> list[ComponentRecord]:
        """All docstring targets, ordered by (file_id, start_line, component_id)."""
        comps = [c for c in self.components.values() if c.eligible]
        return sorted(comps, key=lambda c: (c.file_id, c.start_line, c.component_id))

    def component_source(self, component_id: str) -> str:
        """Cleaned source lines [start_line, end_line] of a component."""
        comp = self.components[component_id]
        lines = self.files[comp.file_id].source.splitlines()
        return "\n".join(lines[comp.start_line - 1 : comp.end_line])

    def content_hash(self) -> str:
        """Deterministic hash of the fields the orchestrator depends on.

        Used to refuse resuming a run against a different repository state.
        """
        payload = {
            "repo_id": self.repo_id,
            "files": {
                fid: [f.path, f.module, f.source, list(f.internal_dependencies)]
                for fid, f in sorted(self.files.items())
            },
            "components": {
                cid: [c.file_id, c.qualname, c.kind, c.start_line, c.end_line, c.eligible,
                      c.parent_id, list(c.bases), list(c.calls)]
                for cid, c in sorted(self.components.items())
            },
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class PreprocessResult:
    """Preprocessor output. ``references`` is for the evaluator ONLY and must
    never be handed to the orchestrator or any agent."""

    index: RepoIndex
    references: Mapping[str, str]  # component_id -> original docstring text
