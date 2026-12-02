"""Split a file into parts that a worker can explain one at a time.

Small models stop following the schema, or leave components out, when they
have to explain many components in one reply. So a file with more components
than MAX_COMPONENTS is split. This is done without an LLM:

- Every part keeps the file's module-level code, such as imports and constants,
  so names used in it still make sense.
- Parts are cut at top-level classes and functions. A class that is too large
  for one part is cut between its direct members, and each part that has some
  of its members also keeps the class's own lines (its header and attributes).
- Left-out code is marked with a `# ...` comment, so the model knows that
  something is missing there.

A component and everything nested inside it are never split up, even if that
makes a part larger than the limit.
"""

from collections import defaultdict
from dataclasses import dataclass

from preprocessing.metadata import ClassComponent, FileMetadata, FunctionComponent

type AnyComponent = ClassComponent | FunctionComponent

MAX_COMPONENTS = 12
OMITTED = "# ... (other code in this file is not shown here)"


@dataclass(frozen=True)
class Chunk:
    text: str
    component_ids: tuple[str, ...]  # In source order.
    index: int  # 1 for the first part.
    total: int  # How many parts the file was split into.


@dataclass(frozen=True)
class _Unit:
    """Components that must stay in the same part, and their lines."""

    component_ids: tuple[str, ...]
    lines: frozenset[int]
    class_id: str | None  # The class whose member this is, if the class is split.


def split_file(
    source: str, metadata: FileMetadata, max_components: int = MAX_COMPONENTS
) -> list[Chunk]:
    """Return the parts of a cleaned file, or one part for the whole file."""
    components = metadata.components
    if len(components) <= max_components:
        return [Chunk(source, tuple(c.component_id for c in components), 1, 1)]

    # Only "\n" ends a line, as in the metadata. str.splitlines() also splits
    # on other characters, such as form feeds, which would move line numbers.
    lines = source.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    children = defaultdict(list)
    for component in components:
        children[component.parent_id].append(component)

    units, class_lines = [], {}
    for component in children[None]:
        if (
            isinstance(component, ClassComponent)
            and 1 + _count_descendants(component, children) > max_components
        ):
            members = children[component.component_id]
            own = _lines(component) - set().union(*(_lines(m) for m in members))
            class_lines[component.component_id] = frozenset(own)
            units.append(_Unit((component.component_id,), frozenset(own), None))
            units.extend(
                _Unit(
                    _with_descendants(member, children),
                    frozenset(_lines(member)),
                    component.component_id,
                )
                for member in members
            )
        else:
            units.append(
                _Unit(
                    _with_descendants(component, children),
                    frozenset(_lines(component)),
                    None,
                )
            )

    module_lines = set(range(1, len(lines) + 1)) - set().union(
        *(_lines(c) for c in children[None])
    )
    groups = _pack(units, max_components)
    chunks = []
    for index, group in enumerate(groups, start=1):
        shown = set(module_lines)
        for unit in group:
            shown |= unit.lines
            if unit.class_id is not None:
                shown |= class_lines[unit.class_id]
        ids = tuple(item for unit in group for item in unit.component_ids)
        chunks.append(Chunk(_render(lines, shown), ids, index, len(groups)))
    return chunks


def _pack(units: list[_Unit], max_components: int) -> list[list[_Unit]]:
    """Put units in order into as few parts as possible."""
    groups: list[list[_Unit]] = [[]]
    size = 0
    for unit in units:
        if groups[-1] and size + len(unit.component_ids) > max_components:
            groups.append([])
            size = 0
        groups[-1].append(unit)
        size += len(unit.component_ids)
    return groups


def _render(lines: list[str], shown: set[int]) -> str:
    """Show the chosen lines, with one marker for each run of hidden lines."""
    result = []
    hidden_before = False
    for number, line in enumerate(lines, start=1):
        if number in shown:
            result.append(line)
            hidden_before = False
        elif not hidden_before:
            indent = line[: len(line) - len(line.lstrip())]
            result.append(indent + OMITTED)
            hidden_before = True
    return "\n".join(result) + "\n"


def _lines(component: AnyComponent) -> set[int]:
    return set(range(component.lines.cleaned_start, component.lines.cleaned_end + 1))


def _count_descendants(component: AnyComponent, children) -> int:
    return len(_with_descendants(component, children)) - 1


def _with_descendants(component: AnyComponent, children) -> tuple[str, ...]:
    """The component's ID, then those of everything nested in it, in order."""
    result = [component.component_id]
    for child in children[component.component_id]:
        result.extend(_with_descendants(child, children))
    return tuple(result)
