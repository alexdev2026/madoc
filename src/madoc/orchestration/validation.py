"""Deterministic checks on agent output. Cheap, and the main lever for
robustness: a small local model's bad output is caught here and retried
instead of poisoning downstream context."""

from __future__ import annotations

from collections.abc import Sequence

from madoc.contracts.agents import DocstringResult, SemanticArtifact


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
    raise NotImplementedError


def validate_docstring(result: DocstringResult, component_id: str, max_chars: int) -> DocstringResult:
    """Normalise and check writer output.

    Normalise: strip surrounding whitespace; if the text starts AND ends with
    triple quotes (\"\"\" or '''), remove them and strip again.
    Then InvalidOutputError if: component_id mismatch, empty, still contains
    \"\"\" (would break insertion), or longer than ``max_chars``.
    """
    raise NotImplementedError
