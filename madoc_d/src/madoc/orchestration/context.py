"""Deterministic context selection for workers and writers.

This is the retrieval half of the orchestrator's job. Every dispatched task
gets a ``ContextManifest`` recording what was included, dropped and reduced;
retrieval evaluation (precision/recall vs. the parser) reads those manifests.

Tiers (0 = mandatory):
  Writer (madoc_d), target component c in file f:
    T0  target_source(c)       full source; for a CLASS whose source exceeds half
                               the writer budget, only its class header lines
        target_metadata(c)     compact JSON of the ComponentRecord
        component_semantics(c) c's record from f's artifact, if present
    T1  component_semantics of
          method c: its parent class; the parent's base classes (transitive);
                    the method c overrides = nearest same-named method found by a
                    breadth-first walk of the parent's bases (in ``bases`` order)
          class c:  its base classes (transitive); its direct children
          any c:    its direct callees (``calls``)
        Deduped, sorted by ref, never c itself.
    T2  file_purpose of f, then of each other file owning a T1 item (sorted)
    T3  component_semantics of callees at depth 2..config.writer_call_depth,
        sorted by (depth, ref), excluding anything already included
  Worker (madoc_d), file f (or one chunk of it):
    T0  target_source(f or chunk; ref = file_id or f"{file_id}#chunk{i}")
        target_metadata(f)     compact JSON of the target ComponentRecords
    T1  component_semantics of components the targets reference (calls/bases)
        in direct prerequisite files OUTSIDE f's group;
        peer_source of referenced components in OTHER files of f's group
    T2  file_purpose of each direct prerequisite file outside f's group (sorted)
    T3  remaining component_semantics of those files (sorted by ref)
  Files in the same cycle group NEVER see each other's artifacts, even if a
  peer happens to finish first: that would make context depend on timing.
  Baseline 1: T0 target_source(c) only.
  Baseline 2: T0 target_source(c) + dependency_source(g) for every file g reachable
    from f in the contracted graph (plus f itself if baseline2_include_own_file),
    ordered by (group_index, file_id). All tier 0: no dropping, no reduction.

Item text is produced ONLY by ``madoc.orchestration.render`` (pinned formats).

Missing artifacts (a prerequisite failed under the degrade policy) are skipped
and the file_id is recorded in ``missing_dependencies``.
"""

from __future__ import annotations

import weakref
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from madoc.contracts.agents import ContextItem, ReduceRequest, ReducerAgent, SemanticArtifact, Usage
from madoc.contracts.repo import ComponentRecord, RepoIndex
from madoc.contracts.store import ArtifactStore
from madoc.contracts.tokens import TokenCounter
from madoc.orchestration import render
from madoc.orchestration.chunking import class_header_ranges, render_chunk, render_ranges
from madoc.orchestration.config import OrchestratorConfig
from madoc.orchestration.errors import ContextLimitReached
from madoc.orchestration.plan import Plan, Task, TaskKind, writer_reads


@dataclass(frozen=True)
class Candidates:
    items: tuple[ContextItem, ...]
    missing_dependencies: tuple[str, ...]  # sorted file_ids


@dataclass(frozen=True)
class Selection:
    items: tuple[ContextItem, ...]  # chosen, in tier order (stable within tier)
    dropped: tuple[ContextItem, ...]  # tier >= 2 items that did not fit
    to_reduce: tuple[ContextItem, ...]  # all tier-1 items, if tier 1 did not fit whole
    fits: bool  # False iff tier 0 alone exceeds the budget


@dataclass(frozen=True)
class ContextManifest:
    task_id: str
    included: tuple[tuple[str, str, int, int], ...]  # (kind, ref, tier, tokens)
    dropped: tuple[tuple[str, str, int], ...]  # (kind, ref, tier)
    reduced: bool
    reduction_ratio: float | None  # tokens after / tokens before, if reduced
    missing_dependencies: tuple[str, ...]
    total_tokens: int
    # Items handed to the reducer (kind, ref, tier, tokens). Without this a reduced
    # context's retrieval choices would be lost (see docs/review_notes.md b8).
    reduced_from: tuple[tuple[str, str, int, int], ...] = ()


@dataclass(frozen=True)
class PreparedContext:
    items: tuple[ContextItem, ...]
    manifest: ContextManifest
    usage: Usage  # reducer usage, if any


def writer_candidates(component_id: str, plan: Plan, index: RepoIndex, store: ArtifactStore,
                      config: OrchestratorConfig, counter: TokenCounter) -> Candidates:
    """Writer context candidates for ``plan.mode`` (madoc_d / baseline_1 / baseline_2),
    per the tier table in the module docstring."""
    c = index.components[component_id]
    f = c.file_id
    if plan.mode == "baseline_1":
        return Candidates((render.target_source_item(component_id, index.component_source(component_id)),), ())
    if plan.mode == "baseline_2":
        files = _reachable(plan.file_graph, f) - {f}
        if config.baseline2_include_own_file:
            files.add(f)
        items = [render.target_source_item(component_id, index.component_source(component_id))]
        items += [render.dependency_source_item(g, index.files[g].source)
                  for g in sorted(files, key=lambda g: (plan.group_of(g), g))]
        return Candidates(tuple(items), ())

    maps = _maps(index)
    # Only read artifacts the writer's dependencies guarantee are final: its own
    # group and its transitive prerequisites. Anything else could depend on timing.
    allowed = set(plan.groups[plan.group_of(f)]) | _reachable(plan.file_graph, f)
    arts = _ArtifactReader(store, allowed)

    source = index.component_source(component_id)
    if c.kind == "class" and counter.count(source) > config.writer_input_budget / 2:
        file = index.files[f]
        source = render_ranges(file, class_header_ranges(file, c, maps.children.get(component_id, [])))
    items: list[ContextItem] = [render.target_source_item(component_id, source),
                                render.target_metadata_item(component_id, [c])]
    own = arts.get(f)
    if own is not None and (sem := own.component(component_id)) is not None:
        items.append(render.semantics_item(sem, 0))

    t1 = sorted(_writer_tier1(c, index, maps) - {component_id})
    t1_files: set[str] = set()
    for ref in t1:
        g = index.components[ref].file_id
        art = arts.get(g)
        if art is None:
            continue
        t1_files.add(g)
        if (sem := art.component(ref)) is not None:
            items.append(render.semantics_item(sem, 1))

    for g in ([f] if own is not None else []) + sorted(t1_files - {f}):
        items.append(render.purpose_item(g, arts.get(g).purpose, 2))  # type: ignore[union-attr]

    seen = set(t1) | {component_id}
    for depth, ref in _callees_by_depth(c, index, config.writer_call_depth):
        if depth < 2 or ref in seen:
            continue
        art = arts.get(index.components[ref].file_id)
        if art is not None and (sem := art.component(ref)) is not None:
            items.append(render.semantics_item(sem, 3))
    return Candidates(tuple(items), arts.missing())


def worker_candidates(task: Task, plan: Plan, index: RepoIndex, store: ArtifactStore) -> Candidates:
    """Worker context candidates for a worker task (chunked or not)."""
    f = task.file_id
    assert f is not None, task.task_id
    file = index.files[f]
    targets = [index.components[t] for t in worker_targets(task, index)]
    if task.chunk is not None:
        items = [render.target_source_item(f"{f}#chunk{task.chunk.index}", render_chunk(file, task.chunk))]
    else:
        items = [render.target_source_item(f, file.source)]
    items.append(render.target_metadata_item(f, targets))

    group = set(plan.groups[plan.group_of(f)])
    prereqs = [d for d in plan.file_graph[f] if d not in group]  # sorted (plan invariant)
    arts = _ArtifactReader(store, set(prereqs))
    present = [d for d in prereqs if arts.get(d) is not None]

    referenced = sorted({r for t in targets for r in (*t.calls, *t.bases) if r in index.components})
    t1: set[str] = set()
    peers: list[ContextItem] = []
    for ref in referenced:
        g = index.components[ref].file_id
        if g in present:
            sem = arts.get(g).component(ref)  # type: ignore[union-attr]
            if sem is not None:
                items.append(render.semantics_item(sem, 1))
                t1.add(ref)
        elif g in group and g != f:  # same cycle group: never its artifact, only its source
            peers.append(render.peer_source_item(ref, index.component_source(ref)))
    items += peers
    items += [render.purpose_item(d, arts.get(d).purpose, 2) for d in present]  # type: ignore[union-attr]
    rest = sorted((sem for d in present for sem in arts.get(d).components  # type: ignore[union-attr]
                   if sem.component_id not in t1), key=lambda sem: sem.component_id)
    items += [render.semantics_item(sem, 3) for sem in rest]
    return Candidates(tuple(items), arts.missing())


def worker_targets(task: Task, index: RepoIndex) -> tuple[str, ...]:
    """Components a worker task must explain: the chunk's targets, or every
    component of the file in source order."""
    if task.chunk is not None:
        return task.chunk.target_component_ids
    return tuple(c.component_id for c in _maps(index).by_file.get(task.file_id or "", []))


def select(candidates: Sequence[ContextItem], budget_tokens: int, counter: TokenCounter) -> Selection:
    """Fit candidates to ``budget_tokens`` (sum of ``counter.count(item.text)``).

    1. Stable-sort by tier.
    2. Tier 0 must fit entirely, else ``fits=False`` (nothing else selected).
    3. Tier 1 is all-or-nothing: if it fits in what remains, include all of it;
       otherwise put all of it in ``to_reduce`` and drop every tier >= 2 item.
    4. Tiers >= 2: greedy in order; include an item if it fits, else drop it and
       keep going (a later, smaller item may still fit).
    """
    ordered = sorted(candidates, key=lambda i: i.tier)  # sorted() is stable
    tier0 = [i for i in ordered if i.tier == 0]
    tier1 = [i for i in ordered if i.tier == 1]
    later = [i for i in ordered if i.tier >= 2]
    used = _tokens(tier0, counter)
    if used > budget_tokens:
        return Selection((), tuple(tier1 + later), (), fits=False)
    t1_tokens = _tokens(tier1, counter)
    if used + t1_tokens > budget_tokens:
        return Selection(tuple(tier0), tuple(later), tuple(tier1), fits=True)
    chosen, dropped = tier0 + tier1, []
    used += t1_tokens
    for item in later:
        n = counter.count(item.text)
        if used + n <= budget_tokens:
            chosen.append(item)
            used += n
        else:
            dropped.append(item)
    return Selection(tuple(chosen), tuple(dropped), (), fits=True)


def prepare_context(
    task_id: str,
    candidates: Candidates,
    budget_tokens: int,
    counter: TokenCounter,
    reducer: ReducerAgent | None,
    allow_reduction: bool,
) -> PreparedContext:
    """select() then, if needed, reduce.

    * ``fits`` False -> raise ContextLimitReached.
    * ``to_reduce`` non-empty: if not allow_reduction or reducer is None -> raise
      ContextLimitReached. Otherwise call ``reducer.reduce(ReduceRequest(task_id,
      target_ref=task_id, items=to_reduce, budget_tokens=remaining))`` where
      remaining = budget - tier-0 tokens. If the returned items exceed
      ``remaining`` -> raise ContextLimitReached. AgentErrors from the reducer
      propagate unchanged (the task's normal retry handling applies).
    * Final items = tier 0 + (reduced output or tier 1) + selected tiers >= 2.
    * Manifest records everything (reduction_ratio = after/before tokens of the
      reduced set).
    """
    sel = select(candidates.items, budget_tokens, counter)
    if not sel.fits:
        need = _tokens([i for i in candidates.items if i.tier == 0], counter)
        raise ContextLimitReached(f"{task_id}: tier 0 needs {need} tokens, budget is {budget_tokens}")
    items = list(sel.items)
    usage = Usage()
    ratio: float | None = None
    if sel.to_reduce:
        if not allow_reduction or reducer is None:
            raise ContextLimitReached(f"{task_id}: tier 1 does not fit {budget_tokens} tokens and "
                                      "reduction is not available")
        remaining = budget_tokens - _tokens(items, counter)
        out = reducer.reduce(ReduceRequest(task_id, target_ref=task_id, items=sel.to_reduce,
                                           budget_tokens=remaining))
        usage = out.usage
        reduced = tuple(out.value)
        after = _tokens(reduced, counter)
        if after > remaining:
            err = ContextLimitReached(f"{task_id}: reducer returned {after} tokens, budget is {remaining}")
            err.usage = usage  # type: ignore[attr-defined]  # so the attempt still records what was spent
            raise err
        before = _tokens(sel.to_reduce, counter)
        ratio = after / before if before else 0.0
        items += reduced
    manifest = _manifest(task_id, items, sel.dropped, candidates.missing_dependencies, counter,
                         reduced_from=sel.to_reduce, ratio=ratio)
    return PreparedContext(tuple(items), manifest, usage)


def prepared_from_choice(task_id: str, candidates: Candidates, choice: Sequence[ContextItem],
                         counter: TokenCounter) -> PreparedContext:
    """PreparedContext for a (validated) ContextPolicy choice. Items keep
    candidate order so MADoc-R and MADoc-D differ only in WHAT is included."""
    picked = set(choice)
    chosen = [i for i in candidates.items if i in picked]
    dropped = tuple(i for i in candidates.items if i not in picked)
    manifest = _manifest(task_id, chosen, dropped, candidates.missing_dependencies, counter)
    return PreparedContext(tuple(chosen), manifest, Usage())


# --------------------------------------------------------------------------- helpers


def _tokens(items: Iterable[ContextItem], counter: TokenCounter) -> int:
    return sum(counter.count(i.text) for i in items)


def _manifest(task_id: str, items: Sequence[ContextItem], dropped: Sequence[ContextItem],
              missing: tuple[str, ...], counter: TokenCounter, *,
              reduced_from: Sequence[ContextItem] = (), ratio: float | None = None) -> ContextManifest:
    included = tuple((i.kind, i.ref, i.tier, counter.count(i.text)) for i in items)
    return ContextManifest(
        task_id=task_id,
        included=included,
        dropped=tuple((i.kind, i.ref, i.tier) for i in dropped),
        reduced=bool(reduced_from),
        reduction_ratio=ratio,
        missing_dependencies=missing,
        total_tokens=sum(n for *_, n in included),
        reduced_from=tuple((i.kind, i.ref, i.tier, counter.count(i.text)) for i in reduced_from),
    )


class _ArtifactReader:
    """Memoised store reads restricted to ``allowed`` files; remembers which
    allowed files had no artifact (-> ``missing_dependencies``)."""

    def __init__(self, store: ArtifactStore, allowed: set[str]) -> None:
        self._store = store
        self._allowed = allowed
        self._cache: dict[str, SemanticArtifact | None] = {}

    def get(self, file_id: str) -> SemanticArtifact | None:
        if file_id not in self._allowed:
            return None
        if file_id not in self._cache:
            self._cache[file_id] = self._store.get_artifact(file_id)
        return self._cache[file_id]

    def missing(self) -> tuple[str, ...]:
        return tuple(sorted(f for f, a in self._cache.items() if a is None))


def _reachable(graph: Mapping[str, tuple[str, ...]], start: str) -> set[str]:
    """Files reachable from ``start`` along prerequisite edges (``start`` only if on a cycle)."""
    seen: set[str] = set()
    stack = list(graph.get(start, ()))
    while stack:
        g = stack.pop()
        if g not in seen:
            seen.add(g)
            stack.extend(graph.get(g, ()))
    return seen


@dataclass(frozen=True)
class _IndexMaps:
    by_file: dict[str, list[ComponentRecord]]  # source order
    children: dict[str, list[ComponentRecord]]  # parent_id -> direct children, source order


_MAPS: dict[int, tuple[weakref.ref, _IndexMaps]] = {}


def _maps(index: RepoIndex) -> _IndexMaps:
    """Per-index lookup tables, built once (RepoIndex itself only offers O(C) scans)."""
    key = id(index)
    hit = _MAPS.get(key)
    if hit is not None and hit[0]() is index:
        return hit[1]
    by_file: dict[str, list[ComponentRecord]] = {}
    children: dict[str, list[ComponentRecord]] = {}
    for comp in sorted(index.components.values(), key=lambda x: (x.start_line, x.component_id)):
        by_file.setdefault(comp.file_id, []).append(comp)
        if comp.parent_id is not None:
            children.setdefault(comp.parent_id, []).append(comp)
    maps = _IndexMaps(by_file, children)
    _MAPS[key] = (weakref.ref(index, lambda _ref, k=key: _MAPS.pop(k, None)), maps)
    return maps


def _base_name(qualname: str) -> str:
    return qualname.rsplit(".", 1)[-1].split("#", 1)[0]


def _bases_transitive(cls_id: str, index: RepoIndex) -> list[str]:
    """Breadth-first over ``bases`` (in ``bases`` order), cycle-safe."""
    out: list[str] = []
    seen = {cls_id}
    queue = deque(index.components[cls_id].bases)
    while queue:
        b = queue.popleft()
        if b in seen or b not in index.components:
            continue
        seen.add(b)
        out.append(b)
        queue.extend(index.components[b].bases)
    return out


def _overridden(method: ComponentRecord, index: RepoIndex, maps: _IndexMaps) -> str | None:
    """Nearest same-named method in the parent's bases (breadth-first)."""
    if method.parent_id is None:
        return None
    name = _base_name(method.qualname)
    for base in _bases_transitive(method.parent_id, index):
        for child in maps.children.get(base, []):
            if child.kind in ("method", "async_method") and _base_name(child.qualname) == name:
                return child.component_id
    return None


def _writer_tier1(c: ComponentRecord, index: RepoIndex, maps: _IndexMaps) -> set[str]:
    refs: set[str] = set()
    if c.kind in ("method", "async_method") and c.parent_id in index.components:
        refs.add(c.parent_id)  # type: ignore[arg-type]
        refs.update(_bases_transitive(c.parent_id, index))  # type: ignore[arg-type]
        if (o := _overridden(c, index, maps)) is not None:
            refs.add(o)
    elif c.kind == "class":
        refs.update(_bases_transitive(c.component_id, index))
        refs.update(x.component_id for x in maps.children.get(c.component_id, []))
    refs.update(r for r in c.calls if r in index.components)
    return refs


def _callees_by_depth(c: ComponentRecord, index: RepoIndex, max_depth: int) -> list[tuple[int, str]]:
    """(shortest call depth, component_id) for callees up to ``max_depth``,
    sorted by (depth, ref)."""
    depth = {c.component_id: 0}
    frontier = [c.component_id]
    for d in range(1, max_depth + 1):
        nxt = []
        for x in frontier:
            for callee in index.components[x].calls:
                if callee in index.components and callee not in depth:
                    depth[callee] = d
                    nxt.append(callee)
        frontier = nxt
    return sorted((d, r) for r, d in depth.items() if d > 0)


# --------------------------------------------------------------------------- agent-owned context


def agent_offer(task: Task, plan: Plan, index: RepoIndex) -> tuple[str, ...]:
    """context_owner="agent": files whose artifacts a task may read, sorted.

    * Worker: its file's direct prerequisites outside its cycle group (peers in
      the group are never offered, so context never depends on timing).
    * Writer (madoc_d): ``plan.writer_reads`` (the files its component refers to).
    * Baselines: nothing (the agent builds the baseline prompt from source alone).
    Every offered file's artifact task is a (transitive) dependency of the task,
    so what is present is final when the task runs."""
    if plan.mode != "madoc_d":
        return ()
    f = task.file_id
    assert f is not None, task.task_id
    if task.kind is TaskKind.WRITER:
        return writer_reads(index.components[task.component_id], plan.file_graph,  # type: ignore[index]
                            plan.groups, {g: plan.group_of(g) for g in plan.file_graph})
    group = set(plan.groups[plan.group_of(f)])
    return tuple(d for d in plan.file_graph[f] if d not in group)


class ArtifactAccess(Mapping[str, SemanticArtifact]):
    """Read-only mapping of the offered artifacts that records every lookup.
    Used by ONE agent call on one pool thread; not shared."""

    def __init__(self, store: ArtifactStore, offered: Sequence[str]) -> None:
        self._reader = _ArtifactReader(store, set(offered))
        self._offered = tuple(offered)
        self.looked_up: list[str] = []

    def __getitem__(self, file_id: str) -> SemanticArtifact:
        if file_id not in self.looked_up:
            self.looked_up.append(file_id)
        art = self._reader.get(file_id)
        if art is None:
            raise KeyError(file_id)
        return art

    def __iter__(self):  # type: ignore[override]
        return iter(f for f in self._offered if self._reader.get(f) is not None)

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __contains__(self, file_id: object) -> bool:
        return isinstance(file_id, str) and self._reader.get(file_id) is not None

    def missing(self) -> tuple[str, ...]:
        """Offered files without an artifact (their worker failed or hit a limit)."""
        return tuple(sorted(f for f in self._offered if self._reader.get(f) is None))


def agent_prepared(task_id: str, access: ArtifactAccess, counter: TokenCounter) -> PreparedContext:
    """The manifest of an agent-owned call: the artifacts it actually read (in
    lookup order), and the offered files that had none."""
    items = [render.file_artifact_item(art) for f in access.looked_up
             if (art := access._reader.get(f)) is not None]
    return PreparedContext((), _manifest(task_id, items, (), access.missing(), counter), Usage())
