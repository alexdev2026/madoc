"""Chunker and combiner."""

from __future__ import annotations

import pytest

from helpers import cid, fid
from madoc.contracts.agents import ChunkSpec, ComponentSemantics, SemanticArtifact
from madoc.contracts.repo import FileRecord
from madoc.orchestration.chunking import (
    OMITTED_MARKER,
    class_header_ranges,
    combine,
    plan_chunks,
    preamble_ranges,
    render_chunk,
)

BIG = fid("oversized", "big.py")


def _lines(ranges):
    return {n for a, b in ranges for n in range(a, b + 1)}


@pytest.fixture
def big(repo):
    idx = repo("oversized")
    return idx, idx.files[BIG], idx.components_in(BIG)


def test_preamble_ranges(big):
    idx, f, comps = big
    pre = _lines(preamble_ranges(f, comps))
    assert {1, 2, 4, 5} <= pre  # imports and constants
    top_level = [c for c in comps if c.parent_id is None]
    assert not any(c.start_line <= n <= c.end_line for c in top_level for n in pre)


def test_class_header_ranges(big):
    idx, f, comps = big
    reg = idx.components[cid("oversized", "big.py", "Registry")]
    children = [c for c in comps if c.parent_id == reg.component_id]
    header = _lines(class_header_ranges(f, reg, children))
    assert reg.start_line in header
    assert not any(c.start_line <= n <= c.end_line for c in children for n in header)
    text = "\n".join(f.source.splitlines()[n - 1] for n in sorted(header))
    assert "kind = REGISTRY_NAME" in text and "def method_" not in text


def test_render_chunk_marks_gaps():
    f = FileRecord("x::a.py", "a.py", "a", "\n".join(f"l{i}" for i in range(1, 7)) + "\n")
    spec = ChunkSpec("x::a.py", 0, 1, ((1, 2), (5, 6)), ())
    assert render_chunk(f, spec) == "l1\nl2\n" + OMITTED_MARKER.format(start=3, end=4) + "\nl5\nl6"
    assert render_chunk(f, ChunkSpec("x::a.py", 0, 1, ((1, 6),), ())) == "l1\nl2\nl3\nl4\nl5\nl6"


def test_small_file_is_one_chunk(repo, counter):
    idx = repo("demo")
    f = idx.files[fid("demo", "processor.py")]
    [chunk] = plan_chunks(f, idx.components_in(f.file_id), 10_000, counter)
    assert (chunk.index, chunk.count, chunk.oversized) == (0, 1, False)
    assert chunk.target_component_ids == (cid("demo", "processor.py", "process"),)
    assert render_chunk(f, chunk) == f.source.rstrip("\n")


def test_oversized_file_invariants(big, counter):
    idx, f, comps = big
    budget = 1000
    chunks = plan_chunks(f, comps, budget, counter)
    by_target = {t: ch for ch in chunks for t in ch.target_component_ids}
    q = lambda name: cid("oversized", "big.py", name)  # noqa: E731

    # every component is a target of exactly one chunk
    all_targets = [t for ch in chunks for t in ch.target_component_ids]
    assert sorted(all_targets) == sorted(c.component_id for c in comps)
    # index/count bookkeeping, source order
    assert [ch.index for ch in chunks] == list(range(len(chunks)))
    assert all(ch.count == len(chunks) for ch in chunks)
    firsts = [min(idx.components[t].start_line for t in ch.target_component_ids) for ch in chunks]
    assert firsts == sorted(firsts)
    # budgets: everything fits except the oversized function, which is alone
    for ch in chunks:
        if not ch.oversized:
            assert counter.count(render_chunk(f, ch)) <= budget
    huge = by_target[q("huge_function")]
    assert huge.oversized and huge.target_component_ids == (q("huge_function"),)
    assert sum(ch.oversized for ch in chunks) == 1
    # small neighbours share a chunk; small_c starts fresh after the oversized chunk
    assert by_target[q("small_a")] is by_target[q("small_b")]
    assert by_target[q("small_c")].index > huge.index
    # Registry is split; preamble and class line repeated in each Registry chunk
    reg = idx.components[q("Registry")]
    reg_chunks = {by_target[q(f"Registry.method_{i}")].index for i in range(10)}
    assert len(reg_chunks) >= 2
    for i in reg_chunks:
        covered = _lines(chunks[i].line_ranges)
        assert reg.start_line in covered and 1 in covered
    assert by_target[q("Registry")].index == min(reg_chunks)


def test_preamble_too_big_gives_single_oversized_chunk(big, counter):
    idx, f, comps = big
    [chunk] = plan_chunks(f, comps, 5, counter)
    assert chunk.oversized and chunk.count == 1
    assert sorted(chunk.target_component_ids) == sorted(c.component_id for c in comps)


def _part(i, comps, purpose="p", unc=()):
    return SemanticArtifact("x::a.py", purpose, tuple(ComponentSemantics(c, d) for c, d in comps),
                            uncertainties=unc, partial=True, chunk_index=i)


def test_combine_merges_in_source_order_and_reports_problems():
    expected = ["x::a.py::A", "x::a.py::B", "x::a.py::C", "x::a.py::D"]
    parts = [
        _part(0, [("x::a.py::B", {"v": 1}), ("x::a.py::A", {"v": 1}), ("x::a.py::ZZ", {})],
              purpose="", unc=("u1", "u2")),
        None,  # chunk 1 failed
        _part(2, [("x::a.py::B", {"v": 2}), ("x::a.py::D", {"v": 1})], purpose="file purpose", unc=("u2", "u3")),
    ]
    res = combine("x::a.py", expected, parts)
    art = res.artifact
    assert [c.component_id for c in art.components] == ["x::a.py::A", "x::a.py::B", "x::a.py::D"]
    assert art.component("x::a.py::B").data == {"v": 1}  # first wins
    assert res.missing == ("x::a.py::C",)
    assert res.conflicts == ("x::a.py::B",)
    assert art.purpose == "file purpose"
    assert art.uncertainties == ("u1", "u2", "u3")
    assert (art.partial, art.chunk_index) == (False, None)
    assert art.metadata["failed_chunks"] == [1]
    assert art.metadata["chunks"] == 3
    assert art.metadata["missing_components"] == ["x::a.py::C"]
    assert art.metadata["conflicts"] == ["x::a.py::B"]


def test_combine_identical_duplicates_are_not_conflicts():
    parts = [_part(0, [("x::a.py::A", {"v": 1})]), _part(1, [("x::a.py::A", {"v": 1})])]
    res = combine("x::a.py", ["x::a.py::A"], parts)
    assert res.conflicts == () and res.missing == ()
