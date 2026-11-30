"""Chunker (split an oversized file) and combiner (merge chunk artifacts).

Both are deterministic. Chunking happens at PLAN time from source size alone;
dependency context is fitted later, at dispatch, in the budget the plan left over.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from madoc.contracts.agents import ChunkSpec, SemanticArtifact
from madoc.contracts.repo import ComponentRecord, FileRecord
from madoc.contracts.tokens import TokenCounter

OMITTED_MARKER = "# [madoc] lines {start}-{end} omitted"

Ranges = tuple[tuple[int, int], ...]

# NORMALISED line ranges (used by every function here): 1-based inclusive,
# sorted, overlapping/adjacent ranges merged, and two ranges separated ONLY by
# blank lines merged into one (the blank lines are included). So blank lines
# between methods never produce omitted-markers.


def preamble_ranges(file: FileRecord, components: Sequence[ComponentRecord]) -> tuple[tuple[int, int], ...]:
    """Normalised ranges of the NON-BLANK lines of ``file.source`` not covered by
    any top-level component (parent_id is None): imports, constants, module
    code. Empty tuple if there is no such line."""
    lines = file.source.splitlines()
    covered = _covered(c for c in components if c.parent_id is None)
    return _normalise(_runs(n for n in range(1, len(lines) + 1)
                            if n not in covered and lines[n - 1].strip()), lines)


def class_header_ranges(file: FileRecord, cls: ComponentRecord, children: Sequence[ComponentRecord]) -> tuple[tuple[int, int], ...]:
    """Normalised ranges of the NON-BLANK lines of ``cls`` not covered by its
    DIRECT children (methods, nested classes): decorators, the ``class`` line,
    class attributes."""
    lines = file.source.splitlines()
    covered = _covered(c for c in children if c.parent_id == cls.component_id)
    return _normalise(_runs(n for n in range(cls.start_line, cls.end_line + 1)
                            if n not in covered and lines[n - 1].strip()), lines)


def render_chunk(file: FileRecord, spec: ChunkSpec) -> str:
    """Join ``spec.line_ranges`` of the source with newlines. Between two
    non-contiguous ranges insert one line ``OMITTED_MARKER.format(start, end)``
    naming the skipped (1-based, inclusive) lines. This exact text is what the
    worker sees and what budget checks count."""
    return render_ranges(file, spec.line_ranges)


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
    lines = file.source.splitlines()
    comps = sorted(components, key=lambda c: (c.start_line, c.component_id))
    children: dict[str | None, list[ComponentRecord]] = {}
    for c in comps:
        children.setdefault(c.parent_id, []).append(c)
    ids = {c.component_id for c in comps}
    top = [c for c in comps if c.parent_id is None or c.parent_id not in ids]

    def subtree(c: ComponentRecord) -> list[str]:
        out, stack = [], [c]
        while stack:
            x = stack.pop()
            out.append(x.component_id)
            stack.extend(children.get(x.component_id, ()))
        return out

    def fits(ranges: Iterable[tuple[int, int]]) -> bool:
        return counter.count(render_ranges(file, _normalise(ranges, lines))) <= budget_tokens

    whole: Ranges = ((1, len(lines)),)
    every = tuple(c.component_id for c in comps)
    preamble = preamble_ranges(file, comps)
    if fits(whole):
        return [ChunkSpec(file.file_id, 0, 1, whole, every)]
    if not fits(preamble):
        return [ChunkSpec(file.file_id, 0, 1, whole, every, oversized=True)]

    out: list[_Draft] = []

    def pack(units: Sequence[ComponentRecord], base: list[tuple[int, int]]) -> None:
        """Greedy packing of ``units`` on top of ``base`` ranges; appends closed chunks."""
        cur: _Draft | None = None
        for u in units:
            span = (u.start_line, u.end_line)
            if cur is not None and fits(cur.ranges + [span]):
                cur.ranges.append(span)
                cur.targets += subtree(u)
                continue
            if cur is not None:
                out.append(cur)
                cur = None
            if fits(base + [span]):
                cur = _Draft(base + [span], subtree(u))
                continue
            kids = children.get(u.component_id, [])
            if u.kind == "class" and kids:
                header = list(class_header_ranges(file, u, kids))
                if fits(base + header):
                    first = len(out)
                    pack(kids, base + header)
                    out[first].targets.insert(0, u.component_id)  # split class: first chunk with its header
                    continue
            # A function/method, or a class that cannot be split, that does not fit alone.
            out.append(_Draft(base + [span], subtree(u), oversized=True))
        if cur is not None:
            out.append(cur)

    pack(top, list(preamble))
    order = {c.component_id: (c.start_line, c.component_id) for c in comps}
    return [
        ChunkSpec(file.file_id, i, len(out), _normalise(d.ranges, lines),
                  tuple(sorted(d.targets, key=order.__getitem__)), oversized=d.oversized)
        for i, d in enumerate(out)
    ]


@dataclass
class _Draft:
    ranges: list[tuple[int, int]]
    targets: list[str]
    oversized: bool = False


def render_ranges(file: FileRecord, ranges: Ranges) -> str:
    """Lines of ``ranges`` joined by newlines, with one OMITTED_MARKER line per gap."""
    lines = file.source.splitlines()
    parts: list[str] = []
    prev_end = 0
    for start, end in ranges:
        if parts and start > prev_end + 1:
            parts.append(OMITTED_MARKER.format(start=prev_end + 1, end=start - 1))
        parts.extend(lines[start - 1:end])
        prev_end = end
    return "\n".join(parts)


def _covered(components: Iterable[ComponentRecord]) -> set[int]:
    return {n for c in components for n in range(c.start_line, c.end_line + 1)}


def _runs(numbers: Iterable[int]) -> list[tuple[int, int]]:
    """Consecutive runs of ascending line numbers as (start, end) ranges."""
    out: list[tuple[int, int]] = []
    for n in numbers:
        if out and n == out[-1][1] + 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    return out


def _normalise(ranges: Iterable[tuple[int, int]], lines: Sequence[str]) -> Ranges:
    """Sort and merge overlapping/adjacent ranges, and ranges separated only by blank lines."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged:
            p_start, p_end = merged[-1]
            gap = range(p_end + 1, start)
            if start <= p_end + 1 or all(not lines[n - 1].strip() for n in gap):
                merged[-1] = (p_start, max(p_end, end))
                continue
        merged.append((start, end))
    return tuple(merged)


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
    expected = list(expected_component_ids)
    expected_set = set(expected)
    chosen: dict[str, object] = {}
    conflicts: list[str] = []
    purpose = ""
    uncertainties: list[str] = []
    for part in partials:
        if part is None:
            continue
        if not purpose and part.purpose:
            purpose = part.purpose
        for u in part.uncertainties:
            if u not in uncertainties:
                uncertainties.append(u)
        for comp in part.components:
            cid = comp.component_id
            if cid not in expected_set:
                continue
            if cid not in chosen:
                chosen[cid] = comp
            elif chosen[cid].data != comp.data and cid not in conflicts:  # type: ignore[attr-defined]
                conflicts.append(cid)
    components = tuple(chosen[c] for c in expected if c in chosen)
    missing = tuple(c for c in expected if c not in chosen)
    conflicts_sorted = tuple(c for c in expected if c in conflicts)
    artifact = SemanticArtifact(
        file_id=file_id, purpose=purpose, components=components,  # type: ignore[arg-type]
        uncertainties=tuple(uncertainties), partial=False, chunk_index=None,
        metadata={"missing_components": list(missing), "conflicts": list(conflicts_sorted),
                  "chunks": len(partials), "failed_chunks": [i for i, p in enumerate(partials) if p is None]},
    )
    return CombineResult(artifact, missing, conflicts_sorted)
