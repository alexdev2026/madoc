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

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from madoc.contracts.agents import ChunkSpec
from madoc.contracts.repo import FileRecord, RepoIndex
from madoc.contracts.tokens import TokenCounter
from madoc.orchestration.config import Mode, OrchestratorConfig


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

    def group_of(self, file_id: str) -> int:
        """Index into ``groups`` of the group containing ``file_id``."""
        raise NotImplementedError

    def artifact_task_for(self, file_id: str) -> str | None:
        """Task whose SUCCESS means the file's artifact is in the store:
        ``combine:{fid}`` for chunked files, else ``worker:{fid}``; None if the
        file has no worker (passthrough file, or a baseline mode)."""
        raise NotImplementedError

    def tasks_of_kind(self, kind: TaskKind) -> list[Task]:
        """Tasks of one kind sorted by priority."""
        raise NotImplementedError


def is_passthrough_file(file: FileRecord, index: RepoIndex) -> bool:
    """True if the file has no components AND every top-level statement is an
    import, an ``__all__`` assignment, ``pass``, a bare string/constant
    expression, or an ``if``/``try`` block containing only such statements.

    Passthrough files (re-export ``__init__.py``, empty files) get no worker
    and are contracted out of the file graph. A constants-only module is NOT
    passthrough: it gets a worker with zero targets so dependents can see it.
    Parse ``file.source`` with ``ast``; a file that fails to parse is not passthrough.
    """
    raise NotImplementedError


def contracted_file_graph(index: RepoIndex) -> dict[str, tuple[str, ...]]:
    """file_id -> sorted prerequisite file_ids, over NON-passthrough files only.

    Edges come from ``FileRecord.internal_dependencies``. An edge into a
    passthrough file is replaced by edges to that file's own prerequisites,
    transitively (so ``a -> pkg/__init__ -> b`` becomes ``a -> b``). This removes
    the false cycles created by package ``__init__`` re-exports. Self-edges are
    dropped. A dependency on an unknown file_id raises ``PlanError``.
    """
    raise NotImplementedError


def scheduling_groups(graph: Mapping[str, tuple[str, ...]]) -> list[tuple[str, ...]]:
    """Strongly connected components of ``graph``, topologically ordered so
    every group comes after all groups it depends on.

    Determinism: each group's members are sorted; among groups whose
    prerequisites are all placed, place the one with the smallest first member
    first (Kahn's algorithm with a min-heap keyed on the group's first member).
    Must be iterative (no recursion limit issues on large repos).
    """
    raise NotImplementedError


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
    raise NotImplementedError
