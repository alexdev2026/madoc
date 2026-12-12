"""Contract checks on a ``RepoIndex`` (see ``madoc.contracts.repo``).

``check_index`` returns human-readable problems (empty list = valid). The
executor calls ``validate_index`` before planning, so a bad index fails up
front with every problem listed instead of as a KeyError deep inside a run.
The preprocessing team can run the same check in its own tests.

What is checked (only what the orchestrator relies on):
  * ids follow the scheme: file_id == "{repo_id}::{path}",
    component_id == "{file_id}::{qualname}", map keys equal record ids
  * paths are relative posix ``.py`` paths without ``..``
  * every referenced id exists: internal_dependencies (files), file_id,
    parent_id (a class in the same file), bases (classes), calls (components)
  * line ranges are inside the cleaned source; children lie inside their parent;
    siblings (same parent, including top level) do not overlap
  * kinds: method/async_method iff the parent is a class; a function or class
    may also be nested in a function or method of the same file (the teammates'
    preprocessor records these, and evaluation targets include some)
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping

from madoc.contracts.repo import ComponentRecord, RepoIndex
from madoc.orchestration.errors import PlanError

KINDS = {"function", "async_function", "class", "method", "async_method"}
METHOD_KINDS = {"method", "async_method"}
FUNCTION_KINDS = {"function", "async_function"}
CALLABLE_KINDS = FUNCTION_KINDS | METHOD_KINDS


class InvalidIndexError(PlanError):
    """The RepoIndex violates the contract. ``problems`` lists every violation."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        shown = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        super().__init__(f"invalid RepoIndex ({len(problems)} problem(s)):\n  {shown}{more}")


def check_index(index: RepoIndex, *, max_problems: int = 1000) -> list[str]:
    problems: list[str] = []

    def bad(msg: str) -> None:
        if len(problems) < max_problems:
            problems.append(msg)

    if not index.repo_id or "::" in index.repo_id:
        bad(f"repo_id {index.repo_id!r} must be non-empty and must not contain '::'")

    n_lines: dict[str, int] = {}
    for key in sorted(index.files):
        f = index.files[key]
        if key != f.file_id:
            bad(f"files[{key!r}] holds a record with file_id {f.file_id!r}")
        if f.file_id != f"{index.repo_id}::{f.path}":
            bad(f"{f.file_id}: file_id must be '{index.repo_id}::{f.path}'")
        if f.path.startswith("/") or "\\" in f.path or ".." in f.path.split("/") or not f.path.endswith(".py"):
            bad(f"{f.file_id}: path {f.path!r} must be a relative posix path to a .py file")
        if not isinstance(f.source, str):
            bad(f"{f.file_id}: source must be a string")
            continue
        n_lines[key] = len(f.source.splitlines())
        for d in sorted(set(f.internal_dependencies)):  # duplicates are harmless
            if d == f.file_id:
                bad(f"{f.file_id}: depends on itself")
            elif d not in index.files:
                bad(f"{f.file_id}: internal dependency {d!r} is not a file in the index")

    comps = index.components
    siblings: dict[tuple[str, str | None], list[ComponentRecord]] = defaultdict(list)
    for key in sorted(comps):
        c = comps[key]
        cid = c.component_id
        if key != cid:
            bad(f"components[{key!r}] holds a record with component_id {cid!r}")
        if c.kind not in KINDS:
            bad(f"{cid}: kind {c.kind!r} is not one of {sorted(KINDS)}")
        if not isinstance(c.eligible, bool):
            bad(f"{cid}: eligible must be a bool")
        if c.file_id not in index.files:
            bad(f"{cid}: file_id {c.file_id!r} is not a file in the index")
            continue
        if cid != f"{c.file_id}::{c.qualname}":
            bad(f"{cid}: component_id must be '{c.file_id}::{c.qualname}'")
        if not (1 <= c.start_line <= c.end_line <= n_lines.get(c.file_id, 0)):
            bad(f"{cid}: lines {c.start_line}-{c.end_line} are outside the file "
                f"(1-{n_lines.get(c.file_id, 0)})")
        _check_parent(c, comps, bad)
        for b in c.bases:
            if b not in comps:
                bad(f"{cid}: base {b!r} is not a component in the index")
            elif comps[b].kind != "class":
                bad(f"{cid}: base {b!r} is a {comps[b].kind}, not a class")
        if c.bases and c.kind != "class":
            bad(f"{cid}: only classes have bases")
        for callee in c.calls:
            if callee not in comps:
                bad(f"{cid}: call target {callee!r} is not a component in the index")
        siblings[(c.file_id, c.parent_id)].append(c)

    for (fid, parent), group in sorted(siblings.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        group.sort(key=lambda c: (c.start_line, c.component_id))
        for a, b in zip(group, group[1:]):
            if b.start_line <= a.end_line:
                bad(f"{b.component_id}: lines {b.start_line}-{b.end_line} overlap sibling "
                    f"{a.component_id} ({a.start_line}-{a.end_line})")
    return problems


def _check_parent(c: ComponentRecord, comps: Mapping[str, ComponentRecord], bad) -> None:
    cid = c.component_id
    if c.parent_id is None:
        if c.kind in METHOD_KINDS:
            bad(f"{cid}: a {c.kind} must have a parent class (parent_id is None)")
        return
    p = comps.get(c.parent_id)
    if p is None:
        bad(f"{cid}: parent_id {c.parent_id!r} is not a component in the index")
        return
    nested = p.kind in CALLABLE_KINDS and c.kind in FUNCTION_KINDS | {"class"}
    if p.kind != "class" and not nested:
        bad(f"{cid}: parent {p.component_id} is a {p.kind}; only class members and functions "
            "definitions nested in functions are components")
    if p.file_id != c.file_id:
        bad(f"{cid}: parent {p.component_id} is in another file")
    elif not (p.start_line <= c.start_line and c.end_line <= p.end_line):
        bad(f"{cid}: lines {c.start_line}-{c.end_line} are outside parent {p.component_id} "
            f"({p.start_line}-{p.end_line})")
    if p.kind == "class" and c.kind in FUNCTION_KINDS:
        bad(f"{cid}: a class member must have kind method/async_method/class, not {c.kind}")


def validate_index(index: RepoIndex) -> None:
    """Raise InvalidIndexError listing every problem, if there are any."""
    problems = check_index(index)
    if problems:
        raise InvalidIndexError(problems)
