"""The worker agent: explain one file, so that later agents can reuse it.

The worker gets the cleaned file and the artifacts of the files it depends on.
It never sees the static metadata. Code uses the metadata to split large files,
to choose the relevant parts of the dependencies, to list the components to
explain, and to check the reply.

A file is explained in parts (see agents/chunker.py). Each reply must follow
the FileArtifact schema. Components that are still missing after every part
has been tried, because a reply left them out, did not follow the schema or was
cut off, are asked about once more. Whatever is still missing is recorded in
the artifact instead of being guessed.

Typing stubs marked with @overload are not explained. They are not documented
(the baselines leave them out too), and they share the name of the real
function, so their explanations could be matched to it.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from agents.calls import AgentCaller
from agents.chunker import MAX_COMPONENTS, Chunk, split_file
from agents.combiner import Expected, MatchResult, Part, combine, match_components
from agents.context import (
    component_name,
    file_path,
    referenced_components,
    render_dependencies,
)
from agents.schemas import (
    ComponentArtifact,
    FileArtifact,
    StoredFileArtifact,
    response_format,
)
from llm.client import ContextLimitError, ModelError
from llm.models import Role
from preprocessing.metadata import FileMetadata, FunctionComponent
from storage.database import AgentCall

# Room for the reply. Components took about 250 tokens on average with the
# chosen prompt, but long functions with many parameters need far more. Replies
# for two of them were cut off at 400 + 400 per component.
OUTPUT_TOKENS_PER_COMPONENT = 700
OUTPUT_TOKENS_PER_REPLY = 1000
MAX_OUTPUT_TOKENS = 8192

RESPONSE_FORMAT = response_format(FileArtifact, "file_artifact")
_ID_SUFFIX = re.compile(r"@[^.]*")


@dataclass(frozen=True)
class WorkerResult:
    artifact: StoredFileArtifact
    chunks: int
    errors: list[str]  # Problems that left components missing.


def task_id(file_id: str) -> str:
    return f"worker:{file_id}"


def create_messages(
    system_prompt: str,
    path: str,
    chunk: Chunk,
    names: Sequence[str],
    dependencies: str,
) -> list[dict[str, str]]:
    """The messages that ask for some components of one part of a file."""
    parts = []
    if dependencies:
        parts.append(f"<dependencies>\n{dependencies}\n</dependencies>")
    part = f' part="{chunk.index} of {chunk.total}"' if chunk.total > 1 else ""
    parts.append(f'<file path="{path}"{part}>\n{chunk.text.rstrip()}\n</file>')
    listed = ", ".join(f"`{name}`" for name in names)
    parts.append(f"Explain these components of the file: {listed}.")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def analyse_file(
    caller: AgentCaller,
    system_prompt: str,
    source: str,
    metadata: FileMetadata,
    artifacts: Mapping[str, StoredFileArtifact | None],
    log: list[AgentCall],
    *,
    max_components: int = MAX_COMPONENTS,
) -> WorkerResult:
    """Explain every component of a file.

    `artifacts` has the artifacts that already exist, by file ID. Dependencies
    without one are described as not analysed yet.
    """
    chunks = split_file(source, metadata, max_components)
    stubs = {
        component.component_id
        for component in metadata.components
        if isinstance(component, FunctionComponent) and component.is_overload
    }
    dependency_ids = [item.file_id for item in metadata.dependencies]
    path = file_path(metadata.file_id)
    parts: list[Part] = []
    errors: list[str] = []
    retry: list[tuple[Chunk, list[str], str]] = []

    for chunk in chunks:
        wanted = [item for item in chunk.component_ids if item not in stubs]
        if not wanted:
            continue
        dependencies = render_dependencies(
            dependency_ids,
            artifacts,
            referenced_components(metadata, chunk.component_ids),
        )
        part, error = _ask(
            caller, system_prompt, metadata, path, chunk, wanted, dependencies, log
        )
        parts.append(part)
        if error:
            errors.append(error)
        if part.match.missing and not (error or "").startswith("context limit"):
            retry.append((chunk, part.match.missing, dependencies))

    for chunk, missing, dependencies in retry:
        part, error = _ask(
            caller, system_prompt, metadata, path, chunk, missing, dependencies, log
        )
        parts.append(part)
        if error:
            errors.append(f"retry: {error}")

    order = [item.component_id for item in metadata.components if item.component_id not in stubs]
    artifact = combine(metadata.file_id, order, parts)
    return WorkerResult(artifact=artifact, chunks=len(chunks), errors=errors)


def explain_missing(
    caller: AgentCaller,
    system_prompt: str,
    source: str,
    metadata: FileMetadata,
    artifacts: Mapping[str, StoredFileArtifact | None],
    previous: StoredFileArtifact,
    log: list[AgentCall],
    *,
    max_components: int,
) -> WorkerResult:
    """Ask again for the components that a file's artifact is missing.

    The file is split into smaller parts than before, and only the missing
    components of each part are asked about. The new explanations are added
    to the earlier ones, which are kept as they are.
    """
    chunks = split_file(source, metadata, max_components)
    dependency_ids = [item.file_id for item in metadata.dependencies]
    path = file_path(metadata.file_id)
    missing = set(previous.missing)
    kept = Part(
        previous.purpose,
        MatchResult(
            {
                item.component_id: ComponentArtifact(
                    **item.model_dump(exclude={"component_id"})
                )
                for item in previous.components
            },
            [],
            [],
        ),
    )
    parts = [kept]
    errors: list[str] = []
    for chunk in chunks:
        wanted = [item for item in chunk.component_ids if item in missing]
        if not wanted:
            continue
        dependencies = render_dependencies(
            dependency_ids,
            artifacts,
            referenced_components(metadata, chunk.component_ids),
        )
        part, error = _ask(
            caller, system_prompt, metadata, path, chunk, wanted, dependencies, log
        )
        parts.append(part)
        if error:
            errors.append(f"second retry: {error}")
    # The same components as before: stubs are still left out.
    included = missing | {item.component_id for item in previous.components}
    order = [item.component_id for item in metadata.components if item.component_id in included]
    artifact = combine(metadata.file_id, order, parts)
    # Conflicts found before are kept with the new ones.
    artifact = artifact.model_copy(
        update={"conflicts": [*previous.conflicts, *artifact.conflicts]}
    )
    return WorkerResult(artifact=artifact, chunks=len(chunks), errors=errors)


def _ask(
    caller: AgentCaller,
    system_prompt: str,
    metadata: FileMetadata,
    path: str,
    chunk: Chunk,
    component_ids: Sequence[str],
    dependencies: str,
    log: list[AgentCall],
) -> tuple[Part, str | None]:
    """Ask about some components of one part. Never raises a model error,
    except when LM Studio cannot be reached."""
    expected = [Expected(item, display_name(item)) for item in component_ids]
    names = [item.qualified_name for item in expected]
    messages = create_messages(system_prompt, path, chunk, names, dependencies)
    max_tokens = min(
        MAX_OUTPUT_TOKENS,
        OUTPUT_TOKENS_PER_REPLY + OUTPUT_TOKENS_PER_COMPONENT * len(expected),
    )
    nothing = Part("", MatchResult({}, list(component_ids), []))
    try:
        response = caller.call(
            log, Role.WORKER, task_id(metadata.file_id), messages,
            max_tokens=max_tokens, response_format=RESPONSE_FORMAT,
        )
    except ContextLimitError as error:
        return nothing, f"context limit: {error}"
    except ModelError as error:
        return nothing, f"model error: {error}"
    if response.finish_reason == "length":
        return nothing, f"reply cut off after {response.output_tokens} tokens"
    try:
        reply = FileArtifact.model_validate_json(response.text)
    except ValidationError as error:
        return nothing, f"reply does not follow the schema: {str(error)[:300]}"
    return Part(reply.purpose, match_components(reply.components, expected)), None


def display_name(component_id: str) -> str:
    """The name as it is written in the code, such as "Signer.sign".

    IDs add "@setter", "@2" and so on to repeated names. Repeats are matched in
    source order instead.
    """
    return _ID_SUFFIX.sub("", component_name(component_id))
