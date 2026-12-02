"""Match a worker's explanations to components, and combine a file's parts.

This is done without an LLM. The model names each component it explains, and
those names are matched to the component IDs that it was asked about:

1. The exact qualified name, such as "Signer.sign".
2. Otherwise the last part of the name, such as "sign", if only one of the
   components still unmatched has that name.

When a name appears more than once in a file (a property's getter and setter,
for example), explanations with that name are matched in source order.
"""

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from agents.schemas import ComponentArtifact, StoredComponent, StoredFileArtifact

# What models put around names: backticks, "def ", "class ", "()" and so on.
_DECORATION = re.compile(r"^(?:async\s+def|def|class)\s+|\(.*\)$|[`'\"]")


@dataclass(frozen=True)
class Expected:
    component_id: str
    qualified_name: str


@dataclass(frozen=True)
class MatchResult:
    matched: dict[str, ComponentArtifact]  # By component ID.
    missing: list[str]  # Component IDs, in source order.
    unexpected: list[str]  # Names that matched nothing that was asked for.


def normalize_name(name: str) -> str:
    return _DECORATION.sub("", name.strip()).strip()


def match_components(
    explained: Sequence[ComponentArtifact], expected: Sequence[Expected]
) -> MatchResult:
    remaining = list(expected)
    matched: dict[str, ComponentArtifact] = {}
    unmatched: list[ComponentArtifact] = []

    by_name = defaultdict(list)
    for item in remaining:
        by_name[item.qualified_name].append(item)
    for artifact in explained:
        candidates = by_name.get(normalize_name(artifact.name))
        if candidates:
            target = candidates.pop(0)
            matched[target.component_id] = artifact
            remaining.remove(target)
        else:
            unmatched.append(artifact)

    unexpected = []
    for artifact in unmatched:
        short = normalize_name(artifact.name).rsplit(".", 1)[-1]
        candidates = [
            item for item in remaining if item.qualified_name.rsplit(".", 1)[-1] == short
        ]
        if len(candidates) == 1:
            matched[candidates[0].component_id] = artifact
            remaining.remove(candidates[0])
        else:
            unexpected.append(artifact.name)

    return MatchResult(
        matched=matched,
        missing=[item.component_id for item in remaining],
        unexpected=unexpected,
    )


@dataclass(frozen=True)
class Part:
    """What a worker wrote for one part of a file, after matching."""

    purpose: str
    match: MatchResult


def combine(file_id: str, order: Sequence[str], parts: Sequence[Part]) -> StoredFileArtifact:
    """Combine the parts of a file into one artifact, in source order.

    `order` is every component ID of the file. A retry for missing components
    is just another part. If a component is explained twice, the first
    explanation is kept and the second is reported as a conflict.
    """
    explanations: dict[str, ComponentArtifact] = {}
    conflicts = []
    for number, part in enumerate(parts, start=1):
        for component_id, artifact in part.match.matched.items():
            if component_id in explanations:
                conflicts.append(f"{component_id} was explained again in part {number}")
            else:
                explanations[component_id] = artifact
        conflicts.extend(
            f"part {number} explained {name!r}, which it was not asked about"
            for name in part.match.unexpected
        )
    purpose = next((part.purpose.strip() for part in parts if part.purpose.strip()), "")
    return StoredFileArtifact(
        file_id=file_id,
        purpose=purpose,
        components=[
            StoredComponent(component_id=component_id, **explanations[component_id].model_dump())
            for component_id in order
            if component_id in explanations
        ],
        missing=[component_id for component_id in order if component_id not in explanations],
        conflicts=conflicts,
    )
