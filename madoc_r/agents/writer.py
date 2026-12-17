"""The writer agent in MADoc: one docstring for one component.

It uses the fixed writer prompt (writer/prompt.py), the same messages and the
same settings as the baselines, so only the context differs:

- the full cleaned file that contains the target, and
- the worker records of the dependency components that the target uses.

Nothing else: not the static metadata, and not the worker's record of the
target's own file, because the writer already has that file's code. The
original docstring is never included, as the cleaned file has none.

If the input does not fit in the writer's context, the reducer shortens the
dependency records for this request only. If it still does not fit, the
result is a context-limit failure.

The agent orchestrator can ask again when a docstring is not usable: with less
context (see CONTEXTS), and with the earlier reply and what was wrong with it.
Requests use temperature 0, so asking again with the same input would give the
same reply.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from agents.calls import AgentCaller, hash_messages
from agents.context import file_path, referenced_components, render_dependencies
from agents.reducer import reduce_notes
from agents.schemas import StoredFileArtifact
from llm.client import ContextLimitError, ModelError
from llm.models import Role, count_message_tokens
from preprocessing.metadata import ClassComponent, FileMetadata, FunctionComponent
from storage.database import AgentCall, GeneratedDocstring
from writer.messages import create_messages
from writer.prompt import SYSTEM_PROMPT
from writer.response import read_response

# The same limit as in the baselines (ModelSettings.max_tokens).
OUTPUT_TOKENS = 1024

# What the writer is given, from the most to the least:
# - "full": the whole cleaned file and the records of the code the target uses.
# - "records": only the records. Writers sometimes copy code from the file
#   instead of writing a docstring, and this takes that away.
# - "target": nothing but the target, as in Baseline 1.
CONTEXTS = ("full", "records", "target")

type AnyComponent = ClassComponent | FunctionComponent


@dataclass(frozen=True)
class WriterResult:
    docstring: GeneratedDocstring
    dependency_files: int  # Dependency files whose records were given.
    dependency_tokens: int  # Tokens of those records, before any reduction.
    reduced_tokens: int | None  # After reduction, or None if not reduced.


def task_id(component_id: str) -> str:
    return f"writer:{component_id}"


def retry_message(component: AnyComponent, problem: str) -> str:
    """What the writer is told when its earlier reply could not be used."""
    return (
        f"That reply cannot be used: {problem}. Reply again with only the docstring "
        f"for the {component.kind} `{component.name}`: its text, without the code, "
        "without quotes and without a code block."
    )


def create_context(path: str, file_source: str, dependencies: str) -> str:
    parts = []
    if file_source.strip():
        parts.append(f'<file path="{path}">\n{file_source.rstrip()}\n</file>')
    if dependencies:
        parts.append(f"<dependencies>\n{dependencies}\n</dependencies>")
    return "\n\n".join(parts)


def select_dependencies(
    metadata: FileMetadata,
    component_id: str,
    artifacts: Mapping[str, StoredFileArtifact | None],
) -> tuple[str, int]:
    """The records of what the target uses, and how many files they are from.

    Code inside the target counts, including nested functions and methods.
    Module-level code does not, as the target may not use it.
    """
    own = [
        item.component_id
        for item in metadata.components
        if item.component_id == component_id
        or item.component_id.startswith(component_id + ".")
    ]
    referenced = referenced_components(metadata, own, include_module=False)
    text = render_dependencies(referenced, artifacts, referenced, complete=False)
    files = sum(1 for file_id in referenced if artifacts.get(file_id) is not None)
    return text, files


def write_docstring(
    caller: AgentCaller,
    component: AnyComponent,
    component_source: str,
    file_source: str,
    metadata: FileMetadata,
    artifacts: Mapping[str, StoredFileArtifact | None],
    log: list[AgentCall],
    *,
    context: str = "full",
    feedback: tuple[str, str] | None = None,
) -> WriterResult:
    """Write one docstring. Model errors become a result with an error."""
    if context not in CONTEXTS:
        raise ValueError(f"unknown writer context {context!r}")
    writer = caller.profiles[Role.WRITER]
    task = task_id(component.component_id)
    path = file_path(metadata.file_id)
    dependencies, files = select_dependencies(metadata, component.component_id, artifacts)
    if context == "target":
        dependencies, files = "", 0
    if context != "full":
        file_source = ""

    def messages_with(notes: str) -> list[dict[str, str]]:
        text = create_context(path, file_source, notes)
        messages = create_messages(SYSTEM_PROMPT, component, component_source, text)
        if feedback is not None:
            reply, problem = feedback
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": retry_message(component, problem)},
            ]
        return messages

    messages = messages_with(dependencies)
    dependency_tokens = count_message_tokens(writer, messages) - count_message_tokens(
        writer, messages_with("")
    )
    reduced_tokens = None

    def failure(error: str) -> WriterResult:
        result = GeneratedDocstring(
            component.component_id, hash_messages(messages), None, error=error
        )
        return WriterResult(result, files, dependency_tokens, reduced_tokens)

    if count_message_tokens(writer, messages) + OUTPUT_TOKENS > writer.context_length:
        without = count_message_tokens(writer, messages_with(""))
        budget = writer.context_length - without - OUTPUT_TOKENS
        if not dependencies or budget <= 0:
            return failure(
                f"context limit: the file alone needs about {without} of the "
                f"{writer.context_length} tokens"
            )
        try:
            notes = reduce_notes(caller, log, task, dependencies, component_source, budget)
        except ContextLimitError as error:
            return failure(f"context limit: {error}")
        except ModelError as error:
            return failure(f"reducer error: {error}")
        messages = messages_with(notes)
        reduced_tokens = count_message_tokens(writer, messages) - without

    try:
        response = caller.call(log, Role.WRITER, task, messages, max_tokens=OUTPUT_TOKENS)
    except ContextLimitError as error:
        return failure(f"context limit: {error}")
    except ModelError as error:
        return failure(str(error))
    docstring, error = read_response(response.text, response.finish_reason)
    result = GeneratedDocstring(
        component_id=component.component_id,
        input_hash=hash_messages(messages),
        docstring=docstring,
        error=error,
        response=response.text,
        finish_reason=response.finish_reason,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        reasoning_tokens=response.reasoning_tokens,
        seconds=response.seconds,
    )
    return WriterResult(result, files, dependency_tokens, reduced_tokens)
