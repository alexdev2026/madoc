"""Exact text of every ContextItem. Fully implemented: pinning the format is
what makes token budgets testable. Agents may re-format for their prompts,
but budgets are always computed on THESE strings."""

from __future__ import annotations

import json
from collections.abc import Sequence

from madoc.contracts.agents import ComponentSemantics, ContextItem
from madoc.contracts.repo import ComponentRecord


def _dumps(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def metadata_text(components: Sequence[ComponentRecord]) -> str:
    """One compact JSON object per line, in the given order."""
    return "\n".join(
        _dumps({
            "component_id": c.component_id,
            "qualname": c.qualname,
            "kind": c.kind,
            "parent_id": c.parent_id,
            "bases": list(c.bases),
            "calls": list(c.calls),
            "metadata": dict(c.metadata),
        })
        for c in components
    )


def semantics_text(sem: ComponentSemantics) -> str:
    return f"{sem.component_id}\n{_dumps(dict(sem.data))}"


def purpose_text(file_id: str, purpose: str) -> str:
    return f"{file_id}\n{purpose}"


def target_source_item(ref: str, source: str) -> ContextItem:
    return ContextItem("target_source", ref, source, 0)


def target_metadata_item(ref: str, components: Sequence[ComponentRecord]) -> ContextItem:
    return ContextItem("target_metadata", ref, metadata_text(components), 0)


def semantics_item(sem: ComponentSemantics, tier: int) -> ContextItem:
    return ContextItem("component_semantics", sem.component_id, semantics_text(sem), tier)


def purpose_item(file_id: str, purpose: str, tier: int) -> ContextItem:
    return ContextItem("file_purpose", file_id, purpose_text(file_id, purpose), tier)


def peer_source_item(component_id: str, source: str) -> ContextItem:
    return ContextItem("peer_source", component_id, source, 1)


def dependency_source_item(file_id: str, source: str) -> ContextItem:
    return ContextItem("dependency_source", file_id, source, 0)
