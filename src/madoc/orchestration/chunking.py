"""Chunker (split an oversized file) and combiner (merge chunk artifacts).

Both are deterministic. Chunking happens at PLAN time from source size alone;
dependency context is fitted later, at dispatch, in the budget the plan left over.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from madoc.contracts.agents import ChunkSpec, SemanticArtifact
from madoc.contracts.repo import ComponentRecord, FileRecord
from madoc.contracts.tokens import TokenCounter

OMITTED_MARKER = "# [madoc] lines {start}-{end} omitted"

# NORMALISED line ranges (used by every function here): 1-based inclusive,
# sorted, overlapping/adjacent ranges merged, and two ranges separated ONLY by
# blank lines merged into one (the blank lines are included). So blank lines
# between methods never produce omitted-markers.


def preamble_ranges(file: FileRecord, components: Sequence[ComponentRecord]) -> tuple[tuple[int, int], ...]:
    """Normalised ranges of the NON-BLANK lines of ``file.source`` not covered by
    any top-level component (parent_id is None): imports, constants, module
    code. Empty tuple if there is no such line."""
    raise NotImplementedError


def class_header_ranges(file: FileRecord, cls: ComponentRecord, children: Sequence[ComponentRecord]) -> tuple[tuple[int, int], ...]:
    """Normalised ranges of the NON-BLANK lines of ``cls`` not covered by its
    DIRECT children (methods, nested classes): decorators, the ``class`` line,
    class attributes."""
    raise NotImplementedError


def render_chunk(file: FileRecord, spec: ChunkSpec) -> str:
    """Join ``spec.line_ranges`` of the source with newlines. Between two
    non-contiguous ranges insert one line ``OMITTED_MARKER.format(start, end)``
    naming the skipped (1-based, inclusive) lines. This exact text is what the
    worker sees and what budget checks count."""
    raise NotImplementedError


def plan_chunks(
    file: FileRecord,
    components: Sequence[ComponentRecord],
    budget_tokens: int,
    counter: TokenCounter,
) -> list[ChunkSpec]:
    """Split ``file`` into chunks whose ``render_chunk`` text fits ``budget_tokens``.

    Algorithm (greedy, source order):
      1. Units = top-level components. Every chunk starts with the preamble ranges.
      2. Add units to the current chunk while it still fits; when the next unit
         does not fit, close the chunk (if it has a unit) and start a new one.
      3. A unit that does not fit even alone:
           * class -> split into its class header + direct children; pack the
             children greedily, repeating preamble + class header in each chunk.
             Apply recursively to nested classes.
           * function/method -> its own chunk with ``oversized=True``.
         Chunks produced by a class split, and oversized chunks, are closed
         immediately: the next unit always starts a fresh chunk.
      4. If the preamble alone does not fit: return ONE chunk covering the whole
         file with ``oversized=True`` and every component as a target.
      5. If the whole file fits, return one chunk (index 0, count 1) covering it.
    Targets: every component of the file is a target of exactly one chunk -- the
    chunk holding its start line (a split class: the first chunk holding its header).
    ``line_ranges`` are normalised. ``index``/``count`` are set on all chunks.
    The single whole-file chunk (rules 4 and 5) has ``line_ranges == ((1, n),)``
    with n = number of source lines.
    """
    raise NotImplementedError


@dataclass(frozen=True)
class CombineResult:
    artifact: SemanticArtifact
    missing: tuple[str, ...]  # expected components absent from every partial
    conflicts: tuple[str, ...]  # components present in >1 partial with different data


def combine(
    file_id: str,
    expected_component_ids: Sequence[str],
    partials: Sequence[SemanticArtifact | None],
) -> CombineResult:
    """Merge chunk artifacts (in chunk order; ``None`` = that chunk failed).

    * components: expected ids in the given (source) order, each taken from the
      first partial that has it. Present in a later partial with DIFFERENT data
      -> listed in ``conflicts`` (first one still wins). Ids not expected are dropped.
    * purpose: first non-empty purpose in chunk order, else "".
    * uncertainties: concatenated in chunk order, duplicates removed (first kept).
    * result artifact: partial=False, chunk_index=None, metadata =
      {"missing_components": [...], "conflicts": [...], "chunks": len(partials),
       "failed_chunks": [indices of None partials]}.
    """
    raise NotImplementedError
