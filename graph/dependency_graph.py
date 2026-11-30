"""Build the graph that decides the order in which files are processed.

A file should be processed after the files it depends on. Files that need each
other as soon as they are loaded cannot be put in order, so they are grouped
and processed together. This makes the graph of groups a DAG.

The graph is always built from the stored dependencies instead of being stored
itself, so the two cannot disagree.
"""

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from graphlib import TopologicalSorter
from typing import Any

from preprocessing.discovery import FileRole
from preprocessing.metadata import Dependency
from storage.database import Database


class GraphError(Exception):
    """The graph could not be built."""


class DependencyKind(StrEnum):
    """When a dependency is needed, from most to least important."""

    MODULE_LEVEL = "module_level"  # As soon as the file is loaded.
    IN_FUNCTION = "in_function"  # Only imported inside functions.
    TYPE_CHECKING = "type_checking"  # Only imported under TYPE_CHECKING.


# These can be ignored if they would create a cycle. The most important kinds
# are added to the graph first, so they are the last to be ignored.
OPTIONAL_KINDS = (DependencyKind.IN_FUNCTION, DependencyKind.TYPE_CHECKING)


@dataclass(frozen=True)
class Group:
    """Files that are processed together. Most groups have only one file."""

    group_id: str  # The ID of the group's first file.
    file_ids: tuple[str, ...]
    # Groups that must be finished first. Indirect ones are only included if
    # this group also depends on them directly.
    depends_on: tuple[str, ...]
    # 0 if nothing has to be finished first. Groups with the same level do not
    # depend on each other, so they can be processed at the same time.
    level: int


@dataclass(frozen=True)
class IgnoredDependency:
    """A dependency that does not affect the order.

    Following it would create a cycle. `depends_on` is always processed after
    `file_id`, so its semantic artifact will not exist yet.
    """

    file_id: str
    depends_on: str
    kind: DependencyKind


@dataclass(frozen=True)
class DependencyGraph:
    # The files to document. Any others are only there as dependencies.
    target_ids: tuple[str, ...]
    groups: tuple[Group, ...]  # In an order that they can be processed in.
    ignored: tuple[IgnoredDependency, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the graph in a form that can be saved as JSON."""
        return asdict(self)


def load_repository_graph(
    database: Database, repository_id: str, *, all_roles: bool = False
) -> DependencyGraph:
    """Build the graph for documenting a whole repository.

    Tests, documentation and setup files are left out unless a source file
    depends on them. Use `all_roles` to document them too.
    """
    role = None if all_roles else FileRole.SOURCE
    with database.snapshot():
        if not database.get_repository(repository_id).is_complete:
            raise GraphError(
                f"only some files of {repository_id} have been saved, "
                "so preprocess it again without --file"
            )
        targets = database.get_file_ids(repository_id, role)
        dependencies = database.get_repository_dependencies(repository_id)
    return build_graph(targets, dependencies)


def load_file_graph(database: Database, file_id: str) -> DependencyGraph:
    """Build the graph for documenting one file."""
    with database.snapshot():
        file_ids = [file_id, *database.get_all_dependencies(file_id)]
        dependencies = {item: database.get_dependencies(item) for item in file_ids}
    return build_graph([file_id], dependencies)


def build_graph(
    target_ids: Iterable[str], dependencies: Mapping[str, Collection[Dependency]]
) -> DependencyGraph:
    """Build the graph for some files and everything they depend on.

    `dependencies` must have an entry for each of these files, even if the file
    has no dependencies. The result does not depend on the order of the input.
    """
    targets = sorted(set(target_ids))
    edges = _find_edges(targets, dependencies)

    required: dict[str, list[str]] = {file_id: [] for file_id in edges}
    optional: dict[DependencyKind, list[tuple[str, str]]] = {
        kind: [] for kind in OPTIONAL_KINDS
    }
    for file_id, kinds in edges.items():
        for depends_on, kind in kinds.items():
            if kind == DependencyKind.MODULE_LEVEL:
                required[file_id].append(depends_on)
            else:
                optional[kind].append((file_id, depends_on))

    members = {min(files): tuple(sorted(files)) for files in _find_cycles(required)}
    group_of = {file_id: key for key, files in members.items() for file_id in files}
    prerequisites: dict[str, set[str]] = {group_id: set() for group_id in members}
    for file_id, required_ids in required.items():
        group_id = group_of[file_id]
        prerequisites[group_id].update(group_of[item] for item in required_ids)
        prerequisites[group_id].discard(group_id)

    ignored = []
    for kind in OPTIONAL_KINDS:
        for file_id, depends_on in optional[kind]:
            group_id, needed_id = group_of[file_id], group_of[depends_on]
            if group_id == needed_id:
                continue  # These are processed together anyway.
            if _depends_on(needed_id, group_id, prerequisites):
                ignored.append(IgnoredDependency(file_id, depends_on, kind))
            else:
                prerequisites[group_id].add(needed_id)

    levels = _find_levels(prerequisites)
    groups = [
        Group(
            group_id=group_id,
            file_ids=file_ids,
            depends_on=tuple(sorted(prerequisites[group_id])),
            level=levels[group_id],
        )
        for group_id, file_ids in members.items()
    ]
    return DependencyGraph(
        target_ids=tuple(targets),
        groups=tuple(sorted(groups, key=lambda item: (item.level, item.group_id))),
        ignored=tuple(
            sorted(ignored, key=lambda item: (item.file_id, item.depends_on))
        ),
    )


def _find_edges(
    target_ids: list[str], dependencies: Mapping[str, Collection[Dependency]]
) -> dict[str, dict[str, DependencyKind]]:
    """Return the dependencies of the targets and all the files they rely on.

    Both levels are sorted by file ID.
    """
    edges: dict[str, dict[str, DependencyKind]] = {}
    pending = list(target_ids)
    while pending:
        file_id = pending.pop()
        if file_id in edges:
            continue
        if file_id not in dependencies:
            # Treating it as a file without dependencies would hide the problem.
            raise GraphError(f"the dependencies of {file_id} are missing")
        edges[file_id] = {
            item.file_id: _dependency_kind(item)
            for item in sorted(dependencies[file_id], key=lambda item: item.file_id)
            if item.file_id != file_id
        }
        pending.extend(edges[file_id])
    return dict(sorted(edges.items()))


def _dependency_kind(dependency: Dependency) -> DependencyKind:
    if dependency.type_checking_only:
        return DependencyKind.TYPE_CHECKING
    if dependency.in_function_only:
        return DependencyKind.IN_FUNCTION
    return DependencyKind.MODULE_LEVEL


def _find_cycles(edges: Mapping[str, Collection[str]]) -> list[list[str]]:
    """Split files into groups in which every file depends on all the others.

    A file that is not in a cycle gets its own group. This is Tarjan's algorithm
    for strongly connected components. It uses a list instead of recursion, so
    long chains of dependencies cannot reach Python's recursion limit.
    """
    groups: list[list[str]] = []
    order: dict[str, int] = {}  # The order in which files were reached.
    # The earliest file in `current` that each file is known to lead back to.
    earliest: dict[str, int] = {}
    current: list[str] = []  # Files that do not have a group yet.
    in_current: set[str] = set()
    path: list[tuple[str, Iterator[str]]] = []

    def enter(file_id: str) -> None:
        order[file_id] = earliest[file_id] = len(order)
        current.append(file_id)
        in_current.add(file_id)
        path.append((file_id, iter(edges[file_id])))

    for start in edges:
        if start in order:
            continue
        enter(start)
        while path:
            file_id, remaining = path[-1]
            for depends_on in remaining:
                if depends_on not in order:
                    enter(depends_on)
                    break
                if depends_on in in_current:
                    earliest[file_id] = min(earliest[file_id], order[depends_on])
            else:
                path.pop()
                if path:
                    parent = path[-1][0]
                    earliest[parent] = min(earliest[parent], earliest[file_id])
                if earliest[file_id] == order[file_id]:
                    # Everything reached since this file is in its group.
                    group: list[str] = []
                    while not group or group[-1] != file_id:
                        group.append(current.pop())
                    in_current.difference_update(group)
                    groups.append(group)
    return groups


def _depends_on(
    group_id: str, wanted_id: str, prerequisites: Mapping[str, Collection[str]]
) -> bool:
    """Check whether one group depends on another, directly or indirectly."""
    seen = {group_id}
    pending = [group_id]
    while pending:
        for item in prerequisites[pending.pop()]:
            if item == wanted_id:
                return True
            if item not in seen:
                seen.add(item)
                pending.append(item)
    return False


def _find_levels(prerequisites: Mapping[str, Collection[str]]) -> dict[str, int]:
    """Return 0 for groups without prerequisites, 1 for the next ones, and so on."""
    levels: dict[str, int] = {}
    # This raises CycleError if the groups are somehow not a DAG.
    for group_id in TopologicalSorter(prerequisites).static_order():
        levels[group_id] = max(
            (levels[item] + 1 for item in prerequisites[group_id]), default=0
        )
    return levels
