import dataclasses

from agents.calls import AgentCaller
from agents.reducer import SYSTEM_PROMPT as REDUCER_PROMPT
from agents.schemas import StoredFileArtifact
from agents.writer import OUTPUT_TOKENS, select_dependencies, write_docstring
from llm.models import Role
from orchestrator.budget import MemoryBudget
from preprocessing.metadata import Reference, Target, TargetKind
from tests.test_worker import FakeClient, explain, parse
from writer.prompt import SYSTEM_PROMPT

UTILS = """\
class Cleaner:
    def clean(self, text):
        return text.strip()


def unused():
    pass
"""
OTHER = """\
def helper():
    return 1
"""
USER = """\
from pkg.other import helper
from pkg.utils import Cleaner


def process(text):
    \"\"\"Secret original docstring.\"\"\"
    def inner():
        return Cleaner()
    return inner().clean(text)


def unrelated():
    return helper()
"""


def artifact(metadata, purpose):
    return StoredFileArtifact(
        file_id=metadata.file_id,
        purpose=purpose,
        components=[
            {**explain(c.component_id.rsplit("::", 1)[1],
                       exceptions=[{"type": "ValueError", "condition": "bad"}]).model_dump(),
             "component_id": c.component_id}
            for c in metadata.components
        ],
        missing=[],
        conflicts=[],
    )


def target(metadata, kind, component_id, name):
    return Target(kind=kind, path=metadata.path, file_id=metadata.file_id,
                  component_id=component_id, name=name, reexported_by=[])


def setup():
    _, utils = parse(UTILS, "pkg/utils.py")
    _, other = parse(OTHER, "pkg/other.py")
    text, user = parse(USER, "pkg/user.py")
    # Resolving references needs the whole repository, so add targets here.
    by_id = {c.component_id: c for c in user.components}
    inner = by_id["demo::pkg/user.py::process.inner"]
    inner.references.append(Reference(
        name="Cleaner", scope_id=None, is_call=True, original_line=7, cleaned_line=6,
        targets=[target(utils, TargetKind.CLASS, "demo::pkg/utils.py::Cleaner", "Cleaner")]))
    by_id["demo::pkg/user.py::unrelated"].references.append(Reference(
        name="helper", scope_id=None, is_call=True, original_line=12, cleaned_line=10,
        targets=[target(other, TargetKind.FUNCTION, "demo::pkg/other.py::helper", "helper")]))
    artifacts = {
        utils.file_id: artifact(utils, "Cleans text."),
        other.file_id: artifact(other, "Helps."),
    }
    return text, user, by_id["demo::pkg/user.py::process"], artifacts


def test_writer_gets_only_what_its_target_uses():
    _, user, process, artifacts = setup()
    text, files = select_dependencies(user, process.component_id, artifacts)

    assert files == 1
    # Used inside a nested function, so it counts. Its method is included too.
    assert "- Cleaner: Does Cleaner." in text
    assert "- Cleaner.clean: Does Cleaner.clean." in text
    # Unused here: not even named.
    assert "unused" not in text
    assert "helper" not in text and "pkg/other.py" not in text


def test_writer_messages_use_the_fixed_prompt_and_full_file(profiles):
    text, user, process, artifacts = setup()
    client = FakeClient(["Process text.\n\nArgs:\n    text: Text."])
    caller = AgentCaller(client, MemoryBudget(), profiles)
    log = []
    source = "\n".join(text.split("\n")[process.lines.cleaned_start - 1 : process.lines.cleaned_end]) + "\n"

    result = write_docstring(caller, process, source, text, user, artifacts, log)

    assert result.docstring.docstring.startswith("Process text.")
    assert result.docstring.error is None
    assert result.reduced_tokens is None
    [(messages, settings)] = client.requests
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    content = messages[1]["content"]
    assert content.startswith('<context>\n<file path="pkg/user.py">')
    assert "def unrelated" in content  # The whole file.
    assert "Secret original docstring" not in content
    assert "<dependencies>" in content and "Cleans text." in content
    assert content.endswith(
        "Write the docstring for the function `process` in <target>. "
        "Reply with only the docstring text, not code."
    )
    assert (settings.model, settings.max_tokens, settings.temperature) == ("gemma-4-e2b", OUTPUT_TOKENS, 0)
    assert settings.response_format is None
    assert [(c.role, c.task_id) for c in log] == [("writer", f"writer:{process.component_id}")]


def test_dependencies_are_reduced_when_they_do_not_fit(profiles):
    text, user, process, artifacts = setup()
    source = "def process(text): ..."
    # Find how much the input needs, then make the writer's context too small
    # for the records, but large enough for the file.
    client = FakeClient(["Process."])
    caller = AgentCaller(client, MemoryBudget(), profiles)
    write_docstring(caller, process, source, text, user, artifacts, [])
    full = client.requests[0][0]
    from llm.models import count_message_tokens
    needed = count_message_tokens(profiles[Role.WRITER], full)
    small = {**profiles, Role.WRITER: dataclasses.replace(
        profiles[Role.WRITER], context_length=needed + OUTPUT_TOKENS - 5)}

    client = FakeClient(["Cleaner strips text.", "Process."])
    caller = AgentCaller(client, MemoryBudget(), small)
    log = []
    result = write_docstring(caller, process, source, text, user, artifacts, log)

    assert result.docstring.docstring == "Process."
    assert result.reduced_tokens is not None and result.reduced_tokens < result.dependency_tokens
    reducer_messages, reducer_settings = client.requests[0]
    assert reducer_messages[0]["content"] == REDUCER_PROMPT
    assert reducer_settings.model == "qwen3.5-4b"
    assert "<target>\ndef process(text): ...\n</target>" in reducer_messages[1]["content"]
    writer_input = client.requests[1][0][1]["content"]
    assert "Cleaner strips text." in writer_input and "Does Cleaner." not in writer_input
    assert [c.role for c in log] == ["reducer", "writer"]


def test_context_limit_failures_are_recorded_not_truncated(profiles):
    text, user, process, artifacts = setup()
    tiny = {**profiles, Role.WRITER: dataclasses.replace(profiles[Role.WRITER], context_length=50)}
    client = FakeClient([])
    result = write_docstring(AgentCaller(client, MemoryBudget(), tiny), process,
                             "def process(text): ...", text, user, artifacts, [])
    assert result.docstring.docstring is None
    assert result.docstring.error.startswith("context limit: the file alone needs")
    assert client.requests == []

    # Room for the file but not the records, and the reducer's reply is still
    # too long. The writer must not be asked.
    from llm.models import count_message_tokens
    client = FakeClient(["Process."])
    write_docstring(AgentCaller(client, MemoryBudget(), profiles), process,
                    "def process(text): ...", text, user, artifacts, [])
    needed = count_message_tokens(profiles[Role.WRITER], client.requests[0][0])
    small = {**profiles, Role.WRITER: dataclasses.replace(
        profiles[Role.WRITER], context_length=needed + OUTPUT_TOKENS - 5)}
    client = FakeClient(["word " * 500] * 3)
    log = []
    result = write_docstring(AgentCaller(client, MemoryBudget(), small), process,
                             "def process(text): ...", text, user, artifacts, log)
    assert result.docstring.docstring is None
    assert result.docstring.error.startswith("context limit: the reduced notes are longer")
    assert result.docstring.error.endswith("after 3 rounds")
    # Each round summarises the previous one.
    assert [c.role for c in log] == ["reducer"] * 3
    assert "word word" in client.requests[1][0][1]["content"]


def test_a_reply_that_is_still_too_long_is_reduced_again(profiles):
    text, user, process, artifacts = setup()
    from llm.models import count_message_tokens
    client = FakeClient(["Process."])
    write_docstring(AgentCaller(client, MemoryBudget(), profiles), process,
                    "def process(text): ...", text, user, artifacts, [])
    needed = count_message_tokens(profiles[Role.WRITER], client.requests[0][0])
    small = {**profiles, Role.WRITER: dataclasses.replace(
        profiles[Role.WRITER], context_length=needed + OUTPUT_TOKENS - 5)}
    client = FakeClient(["word " * 500, "Cleaner strips.", "Process."])
    log = []
    result = write_docstring(AgentCaller(client, MemoryBudget(), small), process,
                             "def process(text): ...", text, user, artifacts, log)
    assert result.docstring.docstring == "Process."
    assert [c.role for c in log] == ["reducer", "reducer", "writer"]


def test_writer_errors_and_unusable_replies_are_results(profiles):
    text, user, process, artifacts = setup()
    from llm.client import ModelError
    client = FakeClient([ModelError("crashed"), ("def process(text):\n    pass", "stop")])
    caller = AgentCaller(client, MemoryBudget(), profiles)

    first = write_docstring(caller, process, "src", text, user, artifacts, [])
    second = write_docstring(caller, process, "src", text, user, artifacts, [])

    assert (first.docstring.docstring, first.docstring.error) == (None, "crashed")
    assert second.docstring.docstring is None
    assert second.docstring.error == "the response contains code instead of a docstring"
    assert second.docstring.response.startswith("def process")
