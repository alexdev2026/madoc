"""Deterministic checks on agent output. Cheap, and the main lever for
robustness: a small local model's bad output is caught here and retried
instead of poisoning downstream context."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from madoc.contracts.agents import DocstringResult, InvalidOutputError, SemanticArtifact


def validate_artifact(
    artifact: SemanticArtifact,
    file_id: str,
    target_ids: Sequence[str],
    *,
    final_attempt: bool,
) -> SemanticArtifact:
    """Check a worker artifact against what was requested.

    * ``artifact.file_id != file_id`` -> InvalidOutputError.
    * Components not in ``target_ids`` are dropped; their ids are listed in
      metadata["unexpected_components"].
    * Targets with no component record:
        - not final attempt -> InvalidOutputError (the task is retried)
        - final attempt     -> accept; list them in metadata["missing_components"]
    * Duplicate component ids -> keep the first.
    Returns the cleaned artifact (component order = order of ``target_ids``),
    with any existing metadata preserved.
    """
    if artifact.file_id != file_id:
        raise InvalidOutputError(f"artifact is for {artifact.file_id!r}, expected {file_id!r}")
    wanted = set(target_ids)
    first: dict[str, object] = {}
    unexpected: list[str] = []
    for comp in artifact.components:
        if comp.component_id not in wanted:
            if comp.component_id not in unexpected:
                unexpected.append(comp.component_id)
        else:
            first.setdefault(comp.component_id, comp)
    missing = [t for t in target_ids if t not in first]
    if missing and not final_attempt:
        raise InvalidOutputError(f"artifact is missing {len(missing)} target component(s): {missing[:3]}")
    metadata = dict(artifact.metadata)
    if unexpected:
        metadata["unexpected_components"] = unexpected
    if missing:
        metadata["missing_components"] = missing
    return dataclasses.replace(
        artifact,
        components=tuple(first[t] for t in target_ids if t in first),  # type: ignore[misc]
        metadata=metadata,
    )


def validate_docstring(result: DocstringResult, component_id: str, max_chars: int, *,
                       agent_owned: bool = False) -> DocstringResult:
    """Normalise and check writer output.

    ``agent_owned`` (``context_owner = "agent"``): the agent has already
    extracted the docstring by its own rules (the team's ``read_response``),
    which decide what is usable. The text is then kept exactly as given and only
    the component ID, emptiness and length are checked; a triple quote inside
    is allowed, because their runs count such a docstring as usable and their
    evaluation scores the text, not an insertion into source.

    Normalise: strip surrounding whitespace; if the text starts AND ends with
    triple quotes (\"\"\" or '''), remove them and strip again.
    Then InvalidOutputError if: component_id mismatch, empty, still contains
    \"\"\" (would break insertion), or longer than ``max_chars``.
    """
    if result.component_id != component_id:
        raise InvalidOutputError(f"docstring is for {result.component_id!r}, expected {component_id!r}")
    if agent_owned:
        if not result.docstring.strip():
            raise InvalidOutputError("empty docstring")
        if len(result.docstring) > max_chars:
            raise InvalidOutputError(f"docstring has {len(result.docstring)} chars, limit is {max_chars}")
        return DocstringResult(component_id, result.docstring)
    text = result.docstring.strip()
    for q in ('"""', "'''"):
        if len(text) >= 6 and text.startswith(q) and text.endswith(q):
            text = text[3:-3].strip()
            break
    if not text:
        raise InvalidOutputError("empty docstring")
    if '"""' in text:
        raise InvalidOutputError("docstring contains a triple double quote")
    if len(text) > max_chars:
        raise InvalidOutputError(f"docstring has {len(text)} chars, limit is {max_chars}")
    return DocstringResult(component_id, text)
