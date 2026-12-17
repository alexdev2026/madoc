"""The tasks of a MADoc run, and what each of them waits for.

There is one worker task for each group of the dependency graph (most groups
are one file; files in a cycle are explained together, one after another) and
one writer task for each component to document.

- A worker task can start when the groups it depends on are finished.
- A writer task can start when every file whose records it uses is finished. It
  does not wait for the rest of the repository.

Everything is read from the database here, once, because the scheduler's
threads cannot use the database connection.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache

from agents.context import referenced_components
from graph.dependency_graph import Group, build_graph
from llm.models import PROFILES, ModelProfile, Role, count_tokens
from preprocessing.metadata import ClassComponent, FileMetadata, FunctionComponent
from storage.database import Database

type AnyComponent = ClassComponent | FunctionComponent


@dataclass(frozen=True)
class WorkerTask:
    task_id: str  # Such as "W12", in the graph's order.
    group: Group
    components: int  # To explain, in all of its files.
    largest_file: int  # The most components to explain in one of its files.
    tokens: int  # Source tokens of all of its files, for the worker's model.


@dataclass(frozen=True)
class WriterTask:
    task_id: str  # Such as "D7", in the order of the components given.
    component: AnyComponent
    # The components of other files that it uses, by file ID. Their files must
    # be finished first.
    uses: Mapping[str, frozenset[str]]

    @property
    def needs(self) -> frozenset[str]:
        return frozenset(self.uses)


@dataclass(frozen=True)
class Plan:
    workers: dict[str, WorkerTask]
    writers: dict[str, WriterTask]
    task_of_file: dict[str, str]  # The worker task that explains each file.
    prerequisites: dict[str, frozenset[str]]  # Worker tasks, directly.
    # Worker tasks that wait for each one, directly or not.
    waiting_workers: dict[str, frozenset[str]]
    # Writer tasks that wait for each worker task, directly or not.
    waiting_writers: dict[str, frozenset[str]]
    # The most worker tasks that must run one after another once it is done.
    chain: dict[str, int]
    # Inputs, read once.
    sources: dict[str, str]
    metadata: dict[str, FileMetadata]
    component_sources: dict[str, str]


def needed_files(database: Database, components: Iterable[AnyComponent]) -> list[str]:
    """The files whose records the writers use, and all the files they depend on.

    The dependencies are needed so that each of those files is explained with
    the records of its own dependencies.
    """
    used: set[str] = set()
    for component in components:
        metadata = database.get_metadata(_file_of(component.component_id))
        used |= set(_uses(metadata, component.component_id))
    files = set(used)
    for file_id in used:
        files |= set(database.get_all_dependencies(file_id))
    return sorted(files)


def build_plan(
    database: Database,
    components: Iterable[AnyComponent],
    worker_profile: ModelProfile | None = None,
) -> Plan:
    """Plan the tasks for documenting these components."""
    components = list(components)
    files = needed_files(database, components)
    chosen = set(files)
    dependencies = {
        file_id: [item for item in database.get_dependencies(file_id) if item.file_id in chosen]
        for file_id in files
    }
    graph = build_graph(files, dependencies)
    own_files = {_file_of(item.component_id) for item in components}
    metadata = {file_id: database.get_metadata(file_id) for file_id in chosen | own_files}
    sources = {file_id: database.get_cleaned_source(file_id) for file_id in chosen | own_files}
    worker_profile = worker_profile or PROFILES[Role.WORKER]

    workers: dict[str, WorkerTask] = {}
    task_of_group: dict[str, str] = {}
    task_of_file: dict[str, str] = {}
    for number, group in enumerate(graph.groups, start=1):
        task_id = f"W{number}"
        counts = [_to_explain(metadata[file_id]) for file_id in group.file_ids]
        workers[task_id] = WorkerTask(
            task_id=task_id,
            group=group,
            components=sum(counts),
            largest_file=max(counts),
            tokens=sum(count_tokens(worker_profile, sources[f]) for f in group.file_ids),
        )
        task_of_group[group.group_id] = task_id
        for file_id in group.file_ids:
            task_of_file[file_id] = task_id
    prerequisites = {
        task_of_group[group.group_id]: frozenset(task_of_group[item] for item in group.depends_on)
        for group in graph.groups
    }

    writers: dict[str, WriterTask] = {}
    for number, component in enumerate(components, start=1):
        metadata_of_file = metadata[_file_of(component.component_id)]
        uses = _uses(metadata_of_file, component.component_id)
        writers[f"D{number}"] = WriterTask(
            task_id=f"D{number}",
            component=component,
            uses={file_id: frozenset(ids) for file_id, ids in uses.items()},
        )

    dependents: dict[str, set[str]] = defaultdict(set)
    for task_id, needed in prerequisites.items():
        for item in needed:
            dependents[item].add(task_id)

    @cache
    def below(task_id: str) -> frozenset[str]:
        found: set[str] = set()
        for item in dependents[task_id]:
            found.add(item)
            found |= below(item)
        return frozenset(found)

    @cache
    def chain(task_id: str) -> int:
        return max((1 + chain(item) for item in dependents[task_id]), default=0)

    # Graph order puts prerequisites first, so working backwards fills the
    # caches without deep recursion.
    for task_id in reversed(list(workers)):
        below(task_id)
        chain(task_id)

    # A writer waits for the tasks of the files it uses, and for everything
    # that those tasks wait for.
    above: dict[str, set[str]] = {}
    for task_id in workers:
        found = set(prerequisites[task_id])
        for item in prerequisites[task_id]:
            found |= above[item]
        above[task_id] = found
    waiting_writers: dict[str, set[str]] = defaultdict(set)
    for writer in writers.values():
        tasks: set[str] = set()
        for file_id in writer.needs:
            tasks.add(task_of_file[file_id])
            tasks |= above[task_of_file[file_id]]
        for task_id in tasks:
            waiting_writers[task_id].add(writer.task_id)

    return Plan(
        workers=workers,
        writers=writers,
        task_of_file=task_of_file,
        prerequisites=prerequisites,
        waiting_workers={task_id: below(task_id) for task_id in workers},
        waiting_writers={task_id: frozenset(waiting_writers[task_id]) for task_id in workers},
        chain={task_id: chain(task_id) for task_id in workers},
        sources=sources,
        metadata=metadata,
        component_sources={
            item.component_id: database.get_component_source(item.component_id)
            for item in components
        },
    )


def _file_of(component_id: str) -> str:
    return component_id.rpartition("::")[0]


def _uses(metadata: FileMetadata, component_id: str) -> dict[str, set[str]]:
    """What a component uses from other files, as the writer selects it."""
    own = [
        item.component_id
        for item in metadata.components
        if item.component_id == component_id or item.component_id.startswith(component_id + ".")
    ]
    return referenced_components(metadata, own, include_module=False)


def _to_explain(metadata: FileMetadata) -> int:
    """Typing stubs marked with @overload are not explained."""
    return sum(
        1
        for item in metadata.components
        if not (isinstance(item, FunctionComponent) and item.is_overload)
    )
