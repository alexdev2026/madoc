"""Static plan: scheduling groups (file-level DAG) and the task graph.

The plan is a PURE function of (RepoIndex, OrchestratorConfig, TokenCounter):
same inputs -> identical plan and identical ``plan_hash``. Everything is sorted
by stable IDs; never iterate a set or dict without sorting.

Task IDs:
    worker:{file_id}                 one worker per file (file fits the source budget)
    worker:{file_id}#chunk{i}        one per chunk when the file is oversized
    combine:{file_id}                merges the chunk artifacts (deterministic, no LLM)
    writer:{component_id}            one per eligible component
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import heapq
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from functools import cached_property

from madoc.contracts.agents import ChunkSpec
from madoc.contracts.repo import ComponentRecord, FileRecord, RepoIndex
from madoc.contracts.tokens import TokenCounter
from madoc.orchestration.config import Mode, OrchestratorConfig
from madoc.orchestration.errors import PlanError


class TaskKind(str, Enum):
    WORKER = "worker"
    COMBINE = "combine"
    WRITER = "writer"


@dataclass(frozen=True)
class Task:
    task_id: str
    kind: TaskKind
    depends_on: tuple[str, ...]  # task_ids, sorted
    file_id: str | None = None  # worker/combine: the file; writer: the component's file
    component_id: str | None = None  # writer only
    chunk: ChunkSpec | None = None  # chunked worker only
    group_index: int = 0  # topological index of the file's scheduling group
    priority: tuple = ()  # sort key; smaller runs first (see build_plan)


@dataclass(frozen=True)
class Plan:
    mode: Mode
    repo_id: str
    groups: tuple[tuple[str, ...], ...]  # topologically ordered; each group sorted
    file_graph: Mapping[str, tuple[str, ...]]  # contracted graph: file_id -> prerequisite file_ids
    tasks: Mapping[str, Task]
    plan_hash: str

    @cached_property
    def _group_index(self) -> dict[str, int]:
        return {f: i for i, grp in enumerate(self.groups) for f in grp}

    def group_of(self, file_id: str) -> int:
        """Index into ``groups`` of the group containing ``file_id``."""
        return self._group_index[file_id]

    def artifact_task_for(self, file_id: str) -> str | None:
        """Task whose SUCCESS means the file's artifact is in the store:
        ``combine:{fid}`` for chunked files, else ``worker:{fid}``; None if the
        file has no worker (passthrough file, or a baseline mode)."""
        for tid in (f"combine:{file_id}", f"worker:{file_id}"):
            if tid in self.tasks:
                return tid
        return None

    def tasks_of_kind(self, kind: TaskKind) -> list[Task]:
        """Tasks of one kind sorted by priority."""
        return sorted((t for t in self.tasks.values() if t.kind is kind), key=lambda t: t.priority)

    def chunk_tasks_for(self, file_id: str) -> list[Task]:
        """Chunk-worker tasks of a chunked file, in CHUNK order (not task_id
        order: ``#chunk10`` sorts before ``#chunk2`` as a string)."""
        tasks = [t for t in self.tasks.values()
                 if t.kind is TaskKind.WORKER and t.file_id == file_id and t.chunk is not None]
        return sorted(tasks, key=lambda t: t.chunk.index)  # type: ignore[union-attr]


def is_passthrough_file(file: FileRecord, index: RepoIndex) -> bool:
    """True if the file has no components AND every top-level statement is an
    import, an ``__all__`` assignment, ``pass``, a bare string/constant
    expression, or an ``if``/``try`` block containing only such statements.

    Passthrough files (re-export ``__init__.py``, empty files) get no worker
    and are contracted out of the file graph. A constants-only module is NOT
    passthrough: it gets a worker with zero targets so dependents can see it.
    Parse ``file.source`` with ``ast``; a file that fails to parse is not passthrough.
    """
    if any(c.file_id == file.file_id for c in index.components.values()):
        return False
    return _is_passthrough_source(file.source)


def _is_passthrough_source(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return all(_is_passthrough_stmt(s) for s in tree.body)


def _is_dunder_all(target: ast.expr) -> bool:
    return isinstance(target, ast.Name) and target.id == "__all__"


def _is_passthrough_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
        return True
    if isinstance(stmt, ast.Expr):
        return isinstance(stmt.value, ast.Constant)
    if isinstance(stmt, ast.Assign):
        return len(stmt.targets) == 1 and _is_dunder_all(stmt.targets[0])
    if isinstance(stmt, (ast.AugAssign, ast.AnnAssign)):
        return _is_dunder_all(stmt.target)
    if isinstance(stmt, ast.If):
        return all(_is_passthrough_stmt(s) for s in stmt.body + stmt.orelse)
    if isinstance(stmt, (ast.Try, ast.TryStar)):
        bodies = stmt.body + stmt.orelse + stmt.finalbody + [s for h in stmt.handlers for s in h.body]
        return all(_is_passthrough_stmt(s) for s in bodies)
    return False


def _components_by_file(index: RepoIndex) -> dict[str, list[ComponentRecord]]:
    """file_id -> components in source order, built in one pass (``components_in`` is O(C) per call)."""
    by_file: dict[str, list[ComponentRecord]] = {fid: [] for fid in index.files}
    for c in index.components.values():
        by_file.setdefault(c.file_id, []).append(c)
    for comps in by_file.values():
        comps.sort(key=lambda c: (c.start_line, c.component_id))
    return by_file


def _passthrough_ids(index: RepoIndex, by_file: Mapping[str, list[ComponentRecord]]) -> set[str]:
    return {fid for fid, f in index.files.items() if not by_file.get(fid) and _is_passthrough_source(f.source)}


def contracted_file_graph(index: RepoIndex) -> dict[str, tuple[str, ...]]:
    """file_id -> sorted prerequisite file_ids, over NON-passthrough files only.

    Edges come from ``FileRecord.internal_dependencies``. An edge into a
    passthrough file is replaced by edges to that file's own prerequisites,
    transitively (so ``a -> pkg/__init__ -> b`` becomes ``a -> b``). This removes
    the false cycles created by package ``__init__`` re-exports. Self-edges are
    dropped. A dependency on an unknown file_id raises ``PlanError``.
    """
    return _contract(index, _passthrough_ids(index, _components_by_file(index)))


def _contract(index: RepoIndex, passthrough: set[str]) -> dict[str, tuple[str, ...]]:
    graph: dict[str, tuple[str, ...]] = {}
    for fid in sorted(index.files):
        if fid in passthrough:
            continue
        prereqs: set[str] = set()
        stack = list(index.files[fid].internal_dependencies)
        seen: set[str] = set()
        while stack:  # iterative: chains of passthrough files (and passthrough cycles) are fine
            d = stack.pop()
            if d in seen:
                continue
            seen.add(d)
            if d not in index.files:
                raise PlanError(f"{fid} depends on unknown file_id {d!r}")
            if d in passthrough:
                stack.extend(index.files[d].internal_dependencies)
            elif d != fid:
                prereqs.add(d)
        graph[fid] = tuple(sorted(prereqs))
    return graph


def scheduling_groups(graph: Mapping[str, tuple[str, ...]]) -> list[tuple[str, ...]]:
    """Strongly connected components of ``graph``, topologically ordered so
    every group comes after all groups it depends on.

    Determinism: each group's members are sorted; among groups whose
    prerequisites are all placed, place the one with the smallest first member
    first (Kahn's algorithm with a min-heap keyed on the group's first member).
    Must be iterative (no recursion limit issues on large repos).
    """
    nodes = sorted(set(graph) | {d for ds in graph.values() for d in ds})
    succ = {n: tuple(sorted(graph.get(n, ()))) for n in nodes}  # n -> its prerequisites

    # Iterative Tarjan. Edge direction does not matter for SCC membership.
    index_of: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    comps: list[tuple[str, ...]] = []
    counter = 0
    for root in nodes:
        if root in index_of:
            continue
        work: list[tuple[str, int]] = [(root, 0)]
        while work:
            v, i = work.pop()
            if i == 0:
                index_of[v] = low[v] = counter
                counter += 1
                stack.append(v)
                on_stack.add(v)
            recurse = False
            nbrs = succ[v]
            while i < len(nbrs):
                w = nbrs[i]
                i += 1
                if w not in index_of:
                    work.append((v, i))
                    work.append((w, 0))
                    recurse = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index_of[w])
            if recurse:
                continue
            if low[v] == index_of[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                comps.append(tuple(sorted(comp)))
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])

    # Kahn over the condensation, min-heap keyed on each group's first member.
    comp_of = {n: ci for ci, comp in enumerate(comps) for n in comp}
    prereq_groups: list[set[int]] = [set() for _ in comps]
    dependents: list[set[int]] = [set() for _ in comps]
    for n in nodes:
        for d in succ[n]:
            a, b = comp_of[d], comp_of[n]
            if a != b:
                prereq_groups[b].add(a)
                dependents[a].add(b)
    indeg = [len(p) for p in prereq_groups]
    heap = [(comps[ci][0], ci) for ci in range(len(comps)) if indeg[ci] == 0]
    heapq.heapify(heap)
    ordered: list[tuple[str, ...]] = []
    while heap:
        _, ci = heapq.heappop(heap)
        ordered.append(comps[ci])
        for nxt in dependents[ci]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, (comps[nxt][0], nxt))
    return ordered


def build_plan(index: RepoIndex, config: OrchestratorConfig, counter: TokenCounter) -> Plan:
    """Build the task graph for ``config.mode``.

    madoc_d:
      * Worker per non-passthrough file. If ``counter.count(file.source)`` exceeds
        ``config.worker_source_budget``, chunk it with
        ``chunking.plan_chunks(file, index.components_in(fid), budget, counter)``:
        one worker task per chunk plus ``combine:{fid}`` depending on all of them.
      * Worker (or every chunk worker) of file f depends on
        ``artifact_task_for(d)`` for each prerequisite d of f in a DIFFERENT group.
        Files in the same group do not wait for each other.
      * Writer for eligible component c depends on ``artifact_task_for(g)`` for
        every file g in c's group (the whole cycle group, usually just c's file).
    baseline_1 / baseline_2:
      * Writer tasks only, no dependencies. Same target set as madoc_d.

    Priority (smaller first):
      worker/combine: (0, -descendants, group_index, task_id)
      writer:         (1, group_index, file_id, start_line, component_id)
    where ``descendants`` = number of tasks that transitively depend on the task.

    ``plan_hash`` = sha256 over (mode, index.content_hash(), config.config_hash(),
    and every task's id/kind/depends_on/chunk line ranges, sorted by task_id).
    """
    from madoc.orchestration.chunking import plan_chunks  # local: chunking is a leaf module

    agent_owned = config.context_owner == "agent"
    by_file = _components_by_file(index)
    # Agent-owned context: the agents decide what a file's artifact is worth (a
    # re-export __init__.py still gets a purpose), so nothing is contracted.
    passthrough = set() if agent_owned else _passthrough_ids(index, by_file)
    graph = _contract(index, passthrough)
    groups = scheduling_groups(graph)
    gi = {f: i for i, grp in enumerate(groups) for f in grp}

    tasks: dict[str, Task] = {}
    artifact_task: dict[str, str] = {}
    reads = {c.component_id: writer_reads(c, graph, groups, gi) for c in index.eligible_components()} \
        if agent_owned else {}
    if config.mode == "madoc_d":
        explained = _closure(graph, {f for r in reads.values() for f in r}) if agent_owned else set(graph)
        chunks_by_file: dict[str, list[ChunkSpec]] = {}
        for fid in graph:
            if fid not in explained:
                continue
            f = index.files[fid]
            if not agent_owned and counter.count(f.source) > config.worker_source_budget:
                chunks_by_file[fid] = plan_chunks(f, by_file[fid], config.worker_source_budget, counter)
                artifact_task[fid] = f"combine:{fid}"
            else:
                artifact_task[fid] = f"worker:{fid}"
        for fid in graph:
            if fid not in explained:
                continue
            deps = tuple(sorted(artifact_task[d] for d in graph[fid] if gi[d] != gi[fid]))
            if fid in chunks_by_file:
                chunk_ids = []
                for ch in chunks_by_file[fid]:
                    tid = f"worker:{fid}#chunk{ch.index}"
                    chunk_ids.append(tid)
                    tasks[tid] = Task(tid, TaskKind.WORKER, deps, file_id=fid, chunk=ch, group_index=gi[fid])
                tid = f"combine:{fid}"
                tasks[tid] = Task(tid, TaskKind.COMBINE, tuple(sorted(chunk_ids)), file_id=fid, group_index=gi[fid])
            else:
                tid = f"worker:{fid}"
                tasks[tid] = Task(tid, TaskKind.WORKER, deps, file_id=fid, group_index=gi[fid])

    for c in index.eligible_components():
        g = gi[c.file_id]
        if config.mode != "madoc_d":
            deps: tuple[str, ...] = ()
        elif agent_owned:
            deps = tuple(sorted(artifact_task[x] for x in reads[c.component_id] if x in artifact_task))
        else:
            deps = tuple(sorted(artifact_task[x] for x in groups[g] if x in artifact_task))
        tid = f"writer:{c.component_id}"
        tasks[tid] = Task(tid, TaskKind.WRITER, deps, file_id=c.file_id, component_id=c.component_id,
                          group_index=g, priority=(1, g, c.file_id, c.start_line, c.component_id))

    desc = _descendant_counts(tasks)
    for tid, t in tasks.items():
        if t.kind is not TaskKind.WRITER:
            tasks[tid] = dataclasses.replace(t, priority=(0, -desc[tid], t.group_index, tid))

    tasks = {tid: tasks[tid] for tid in sorted(tasks)}
    return Plan(mode=config.mode, repo_id=index.repo_id, groups=tuple(groups), file_graph=graph,
                tasks=tasks, plan_hash=_plan_hash(index, config, tasks))


def writer_reads(c: ComponentRecord, graph: Mapping[str, tuple[str, ...]], groups: list[tuple[str, ...]] |
                 tuple[tuple[str, ...], ...], gi: Mapping[str, int]) -> tuple[str, ...]:
    """Files whose artifacts a writer may read when the agent owns context
    (``context_owner="agent"``), sorted.

    ``c.metadata["reads_files"]`` when the index provides it (the teammates'
    writer reads exactly the files its target refers to; the team index converter
    records them). Otherwise every file of the component's own scheduling group,
    as in orchestrator mode. Files not in the index are ignored."""
    listed = c.metadata.get("reads_files") if isinstance(c.metadata, Mapping) else None
    if isinstance(listed, (list, tuple)):
        return tuple(sorted({f for f in listed if isinstance(f, str) and f in graph}))
    return tuple(sorted(groups[gi[c.file_id]]))


def _closure(graph: Mapping[str, tuple[str, ...]], start: set[str]) -> set[str]:
    """``start`` plus every file reachable along prerequisite edges."""
    seen: set[str] = set()
    stack = sorted(start)
    while stack:
        f = stack.pop()
        if f in seen or f not in graph:
            continue
        seen.add(f)
        stack.extend(graph[f])
    return seen


def _descendant_counts(tasks: Mapping[str, Task]) -> dict[str, int]:
    """Number of tasks that transitively depend on each task. Uses Python
    ints as bitsets over a reverse topological order: O(V + E) big-int ORs."""
    ids = sorted(tasks)
    bit = {tid: 1 << i for i, tid in enumerate(ids)}
    dependents: dict[str, list[str]] = {tid: [] for tid in ids}
    indeg = {tid: 0 for tid in ids}
    for tid in ids:
        for d in tasks[tid].depends_on:
            if d not in tasks:
                raise PlanError(f"{tid} depends on unknown task {d!r}")
            dependents[d].append(tid)
            indeg[tid] += 1
    order = [tid for tid in ids if indeg[tid] == 0]
    for tid in order:  # grows while iterating (Kahn)
        for n in dependents[tid]:
            indeg[n] -= 1
            if indeg[n] == 0:
                order.append(n)
    if len(order) != len(ids):
        raise PlanError("task graph has a cycle")
    reach: dict[str, int] = {}
    for tid in reversed(order):
        acc = 0
        for n in dependents[tid]:
            acc |= bit[n] | reach[n]
        reach[tid] = acc
    return {tid: reach[tid].bit_count() for tid in ids}


def _plan_hash(index: RepoIndex, config: OrchestratorConfig, tasks: Mapping[str, Task]) -> str:
    payload = {
        "mode": config.mode,
        "index": index.content_hash(),
        "config": config.config_hash(),
        "tasks": [
            [t.task_id, t.kind.value, list(t.depends_on),
             [list(r) for r in t.chunk.line_ranges] if t.chunk else None]
            for t in sorted(tasks.values(), key=lambda t: t.task_id)
        ],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()
