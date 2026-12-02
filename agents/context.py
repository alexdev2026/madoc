"""Choose and write out the dependency knowledge that an agent is given.

Agents never read the static metadata. Code uses it here to decide which parts
of the dependencies' artifacts are relevant: the components that the code
refers to, plus the methods of any class it refers to (calls such as
`signer.sign()` cannot be traced to a method, but the class can). Every other
component of a dependency is only named, and each dependency's purpose is
always given.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping

from agents.schemas import StoredComponent, StoredFileArtifact
from preprocessing.metadata import FileMetadata, Target


def file_path(file_id: str) -> str:
    """The path in the repository, from an ID such as "repo::src/a.py"."""
    return file_id.split("::", 1)[1]


def component_name(component_id: str) -> str:
    """The name from a component ID, such as "Signer.sign" or "value@setter"."""
    return component_id.rsplit("::", 1)[1]


def referenced_components(
    metadata: FileMetadata,
    component_ids: Iterable[str] | None = None,
    *,
    include_module: bool = True,
) -> dict[str, set[str]]:
    """The components of other files that some code refers to, by file ID.

    Looks at the given components (all of them if None), and at module-level
    code unless `include_module` is False. A file is included, with an empty
    set, if only a variable or the module itself is used.
    """
    chosen = None if component_ids is None else set(component_ids)
    targets: list[Target] = []
    if include_module:
        for reference in metadata.references:
            targets.extend(reference.targets)
    for component in metadata.components:
        if chosen is None or component.component_id in chosen:
            for reference in component.references:
                targets.extend(reference.targets)
    for item in metadata.imports:
        if item.scope_id is None:
            in_scope = include_module
        else:
            in_scope = chosen is None or item.scope_id in chosen
        if in_scope and item.resolution is not None:
            targets.extend(item.resolution.targets)

    result: dict[str, set[str]] = defaultdict(set)
    for target in targets:
        if target.file_id is None or target.file_id == metadata.file_id:
            continue
        result[target.file_id]
        if target.component_id is not None:
            result[target.file_id].add(target.component_id)
    return dict(result)


def render_component(component: StoredComponent, indent: str = "") -> str:
    """One component's explanation as a few short lines of text."""
    name = component_name(component.component_id)
    lines = [f"{indent}- {name}: {component.behavior.strip()}"]
    details = indent + "  "
    if component.parameters:
        lines.append(
            details
            + "Parameters: "
            + "; ".join(f"{p.name}: {p.meaning}" for p in component.parameters)
        )
    if component.returns.strip():
        lines.append(f"{details}Returns: {component.returns.strip()}")
    if component.exceptions:
        lines.append(
            details
            + "Raises: "
            + "; ".join(f"{e.type} ({e.condition})" for e in component.exceptions)
        )
    if component.side_effects:
        lines.append(details + "Side effects: " + "; ".join(component.side_effects))
    if component.edge_cases:
        lines.append(details + "Edge cases: " + "; ".join(component.edge_cases))
    return "\n".join(lines)


def render_dependencies(
    dependency_ids: Iterable[str],
    artifacts: Mapping[str, StoredFileArtifact | None],
    referenced: Mapping[str, set[str]],
    *,
    complete: bool = True,
) -> str:
    """Describe each dependency, giving details only for what is used.

    A dependency without an artifact has not been analysed yet. This happens
    for files in a cycle, and for dependencies that are left out of the order
    to break a cycle.

    With `complete` False, only what is used is given: dependencies without an
    artifact and the names of unused components are left out. The writer gets
    this, as it must only see the records of what its target uses.
    """
    blocks = []
    for file_id in sorted(set(dependency_ids)):
        path = file_path(file_id)
        artifact = artifacts.get(file_id)
        if artifact is None:
            if complete:
                blocks.append(f'<dependency path="{path}">\nNot analysed yet.\n</dependency>')
            continue
        used = _with_methods(artifact, referenced.get(file_id, set()))
        lines = [f'<dependency path="{path}">', f"Purpose: {artifact.purpose.strip()}"]
        shown = [item for item in artifact.components if item.component_id in used]
        if shown:
            lines.append("Used here:")
            lines.extend(render_component(item) for item in shown)
        others = [
            component_name(item.component_id)
            for item in artifact.components
            if item.component_id not in used
        ]
        if others and complete:
            lines.append("Also defined: " + ", ".join(others))
        lines.append("</dependency>")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _with_methods(artifact: StoredFileArtifact, used: set[str]) -> set[str]:
    """Add everything defined in a used class. A member's ID starts with the
    class's ID and a dot."""
    return used | {
        item.component_id
        for item in artifact.components
        if any(item.component_id.startswith(parent + ".") for parent in used)
    }
