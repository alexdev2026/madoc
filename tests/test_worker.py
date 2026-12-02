import json
import threading
from pathlib import Path, PurePosixPath
from textwrap import dedent

import pytest

from agents.calls import AgentCaller
from agents.chunker import OMITTED, split_file
from agents.combiner import Expected, Part, combine, match_components
from agents.context import referenced_components, render_dependencies
from agents.schemas import ComponentArtifact, FileArtifact, StoredFileArtifact
from agents.worker import analyse_file, create_messages, display_name
from llm.client import ContextLimitError, ModelError, ModelResponse
from llm.models import Role
from orchestrator.budget import MemoryBudget
from preprocessing.cleaner import clean_source
from preprocessing.discovery import FileRole, SourceFile
from preprocessing.parser import parse_file


def parse(source, path="pkg/mod.py"):
    file = SourceFile(
        file_id=f"demo::{path}",
        repository_id="demo",
        path=Path("/demo") / path,
        relative_path=PurePosixPath(path),
        role=FileRole.SOURCE,
        is_package=False,
        module_name=path.removesuffix(".py").replace("/", "."),
        source_root=PurePosixPath("."),
    )
    source = dedent(source)
    cleaned = clean_source(source)
    return cleaned.text, parse_file(file, source, cleaned)


def explain(name, **fields):
    values = dict(
        name=name, behavior=f"Does {name}.", parameters=[], returns="",
        exceptions=[], side_effects=[], dependency_usage=[], edge_cases=[],
        evidence=[], uncertainties=[],
    )
    return ComponentArtifact(**{**values, **fields})


BIG_CLASS = """\
import os

LIMIT = 3


def helper():
    return 1


class Big:
    size = 1

    def a(self):
        def inner():
            return 2
        return inner()

    def b(self):
        return os.sep

    def c(self):
        pass


def last():
    return Big()
"""


# Chunker


def test_small_file_is_one_part():
    text, metadata = parse(BIG_CLASS)
    [chunk] = split_file(text, metadata, max_components=10)
    assert chunk.text == text
    assert (chunk.index, chunk.total) == (1, 1)
    assert list(chunk.component_ids) == [c.component_id for c in metadata.components]


def test_large_class_is_split_between_members_and_keeps_its_header():
    text, metadata = parse(BIG_CLASS)
    chunks = split_file(text, metadata, max_components=3)

    ids = [display_name(i) for chunk in chunks for i in chunk.component_ids]
    assert ids == [display_name(c.component_id) for c in metadata.components]
    assert [list(map(display_name, c.component_ids)) for c in chunks] == [
        ["helper", "Big"],
        ["Big.a", "Big.a.inner", "Big.b"],
        ["Big.c", "last"],
    ]
    for chunk in chunks:
        assert "import os" in chunk.text and "LIMIT = 3" in chunk.text
        assert chunk.total == 3
    second = chunks[1].text
    # The class header is kept, so the methods still make sense.
    assert "class Big:" in second and "size = 1" in second
    assert "def a(self):" in second and "def inner():" in second
    assert "def helper" not in second and "def c(self)" not in second
    assert OMITTED in second


def test_a_component_and_its_nested_ones_are_never_split():
    text, metadata = parse(BIG_CLASS)
    chunks = split_file(text, metadata, max_components=1)
    assert any(
        list(map(display_name, c.component_ids)) == ["Big.a", "Big.a.inner"]
        for c in chunks
    )


# Combiner


def test_names_are_matched_exactly_then_by_their_last_part():
    expected = [
        Expected("f::A", "A"),
        Expected("f::A.run", "A.run"),
        Expected("f::B.run", "B.run"),
        Expected("f::helper", "helper"),
    ]
    result = match_components(
        [explain("`A`"), explain("helper()"), explain("run"), explain("def B.run"),
         explain("unknown")],
        expected,
    )
    # B.run matched exactly, so "run" can only be A.run.
    assert set(result.matched) == {"f::A", "f::helper", "f::A.run", "f::B.run"}
    assert result.missing == []
    assert result.unexpected == ["unknown"]

    # Here "run" fits two components, so it is not guessed.
    ambiguous = match_components([explain("run")], expected[1:3])
    assert ambiguous.matched == {}
    assert ambiguous.missing == ["f::A.run", "f::B.run"]
    assert ambiguous.unexpected == ["run"]


def test_repeated_names_are_matched_in_order():
    expected = [Expected("f::x", "x"), Expected("f::x@setter", "x")]
    result = match_components([explain("x", behavior="get"), explain("x", behavior="set")], expected)
    assert result.matched["f::x"].behavior == "get"
    assert result.matched["f::x@setter"].behavior == "set"


def test_combine_keeps_source_order_and_reports_problems():
    first = Part("Purpose.", match_components([explain("b")], [Expected("f::b", "b"), Expected("f::a", "a")]))
    retry = Part("", match_components([explain("a"), explain("b"), explain("zzz")], [Expected("f::a", "a"), Expected("f::b", "b")]))
    artifact = combine("f", ["f::a", "f::b", "f::c"], [first, retry])

    assert [c.component_id for c in artifact.components] == ["f::a", "f::b"]
    assert artifact.purpose == "Purpose."
    assert artifact.missing == ["f::c"]
    assert artifact.conflicts == [
        "f::b was explained again in part 2",
        "part 2 explained 'zzz', which it was not asked about",
    ]


# Dependency context

UTILS = """\
class Cleaner:
    def clean(self, text):
        return text.strip()


def unused():
    pass
"""
USER = """\
from pkg.utils import Cleaner


def process(text):
    return Cleaner().clean(text)
"""


def stored(text, metadata, purpose="Cleans text."):
    return StoredFileArtifact(
        file_id=metadata.file_id,
        purpose=purpose,
        components=[
            {**explain(display_name(c.component_id), returns="Clean text.",
                       exceptions=[{"type": "ValueError", "condition": "empty"}]).model_dump(),
             "component_id": c.component_id}
            for c in metadata.components
        ],
        missing=[],
        conflicts=[],
    )


def test_dependency_context_details_only_what_is_used():
    utils_text, utils = parse(UTILS, "pkg/utils.py")
    from preprocessing.metadata import Reference, Target, TargetKind

    _, user = parse(USER, "pkg/user.py")
    # Resolving imports needs the whole repository, so add the target here.
    target = Target(kind=TargetKind.CLASS, path="pkg/utils.py", file_id=utils.file_id,
                    component_id="demo::pkg/utils.py::Cleaner", name="Cleaner", reexported_by=[])
    user.components[0].references.append(
        Reference(name="Cleaner", scope_id=None, is_call=True, original_line=5,
                  cleaned_line=5, targets=[target])
    )
    referenced = referenced_components(user)
    assert referenced == {utils.file_id: {"demo::pkg/utils.py::Cleaner"}}

    text = render_dependencies(
        [utils.file_id, "demo::pkg/later.py"],
        {utils.file_id: stored(utils_text, utils)},
        referenced,
    )
    assert '<dependency path="pkg/utils.py">' in text
    assert "Purpose: Cleans text." in text
    # The class is used, so its methods are described too.
    assert "- Cleaner: Does Cleaner." in text
    assert "- Cleaner.clean: Does Cleaner.clean." in text
    assert "Raises: ValueError (empty)" in text
    assert "Also defined: unused" in text
    assert "- unused" not in text
    assert '<dependency path="pkg/later.py">\nNot analysed yet.' in text


# Worker


class FakeClient:
    """Replies with the next scripted reply, and remembers the requests."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.lock = threading.Lock()

    def generate(self, messages, settings):
        with self.lock:
            self.requests.append((messages, settings))
            reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text, finish = reply if isinstance(reply, tuple) else (reply, "stop")
        return ModelResponse(text, finish, 100, 50, 0, 0.5)


def reply(*names, purpose="A module."):
    return FileArtifact(purpose=purpose, components=[explain(n) for n in names]).model_dump_json()


@pytest.fixture
def caller(profiles):
    def make(replies):
        return AgentCaller(FakeClient(replies), MemoryBudget(), profiles)
    return make


def test_messages_list_the_components_and_the_part():
    text, metadata = parse(BIG_CLASS)
    [chunk] = split_file(text, metadata)
    messages = create_messages("SYSTEM", "pkg/mod.py", chunk, ["helper", "Big.a"], "DEPS")
    assert messages[0] == {"role": "system", "content": "SYSTEM"}
    user = messages[1]["content"]
    assert user.startswith("<dependencies>\nDEPS\n</dependencies>")
    assert '<file path="pkg/mod.py">' in user
    assert user.endswith("Explain these components of the file: `helper`, `Big.a`.")


def test_worker_explains_every_part_and_retries_what_is_missing(caller):
    text, metadata = parse(BIG_CLASS)
    replies = [
        reply("helper", "Big", purpose="Shows a big class."),
        reply("Big.a", "Big.b"),  # Leaves out Big.a.inner.
        ("{\"purpose\": \"cut", "length"),  # Cut off, so all of part 3 is missing.
        reply("inner"),  # The retry for part 2, matched by its last name.
        reply("Big.c", "last"),  # The retry for part 3.
    ]
    agent = caller(replies)
    log = []
    result = analyse_file(agent, "SYSTEM", text, metadata, {}, log, max_components=3)

    assert result.chunks == 3
    assert result.artifact.missing == []
    assert result.artifact.purpose == "Shows a big class."
    assert [c.component_id for c in result.artifact.components] == [
        c.component_id for c in metadata.components
    ]
    assert result.errors == ["reply cut off after 50 tokens"]
    assert [call.attempt for call in log] == [1, 2, 3, 4, 5]
    assert all(call.role == "worker" and call.task_id == "worker:demo::pkg/mod.py" for call in log)
    retry_messages = agent.client.requests[3][0][1]["content"]
    assert retry_messages.endswith("`Big.a.inner`.")
    assert 'part="2 of 3"' in retry_messages
    # The reply must follow the schema.
    settings = agent.client.requests[0][1]
    assert settings.response_format["json_schema"]["name"] == "file_artifact"
    assert settings.model == "gemma-4-e4b"


def test_what_is_still_missing_is_recorded_not_guessed(caller):
    text, metadata = parse(UTILS, "pkg/utils.py")
    agent = caller(["not json", ModelError("crashed")])
    result = analyse_file(agent, "SYSTEM", text, metadata, {}, [])

    assert result.artifact.components == []
    assert result.artifact.missing == [c.component_id for c in metadata.components]
    assert result.errors[0].startswith("reply does not follow the schema")
    assert result.errors[1] == "retry: model error: crashed"


def test_input_too_long_is_not_retried(caller, profiles):
    text, metadata = parse(UTILS, "pkg/utils.py")
    import dataclasses
    tiny = {**profiles, Role.WORKER: dataclasses.replace(profiles[Role.WORKER], context_length=10)}
    agent = AgentCaller(FakeClient([]), MemoryBudget(), tiny)
    log = []
    result = analyse_file(agent, "SYSTEM", text, metadata, {}, log)

    assert result.errors[0].startswith("context limit")
    assert len(log) == 1 and log[0].error and log[0].response is None
    assert agent.client.requests == []


# Calls


def test_calls_are_recorded_and_output_fits_the_context(profiles):
    import dataclasses
    small = {**profiles, Role.WRITER: dataclasses.replace(profiles[Role.WRITER], context_length=100)}
    client = FakeClient(["Hello.", ModelError("broken")])
    agent = AgentCaller(client, MemoryBudget(), small)
    log = []
    messages = [{"role": "user", "content": "one two three"}]

    response = agent.call(log, Role.WRITER, "writer:x", messages, max_tokens=500)
    assert response.text == "Hello."
    # About 27 input tokens, so only the rest of the 100 is left for output.
    assert client.requests[0][1].max_tokens < 100
    with pytest.raises(ModelError):
        agent.call(log, Role.WRITER, "writer:x", messages, max_tokens=5)

    assert [(c.attempt, c.model, c.error) for c in log] == [
        (1, "gemma-4-e2b", None),
        (2, "gemma-4-e2b", "broken"),
    ]
    assert log[0].response == "Hello." and log[0].input_tokens == 100
    assert log[0].input_hash == log[1].input_hash


OVERLOADS = """\
import typing as t


@t.overload
def load(value: str) -> str: ...
@t.overload
def load(value: bytes) -> bytes: ...
def load(value):
    return value
"""


def test_overload_stubs_are_not_explained(caller):
    text, metadata = parse(OVERLOADS)
    agent = caller([reply("load", purpose="Loads.")])
    result = analyse_file(agent, "SYSTEM", text, metadata, {}, [])

    [implementation] = [c for c in metadata.components if not c.is_overload]
    assert [c.component_id for c in result.artifact.components] == [implementation.component_id]
    assert result.artifact.missing == []
    assert agent.client.requests[0][0][1]["content"].endswith("`load`.")


def test_fixed_worker_prompt_is_the_chosen_candidate():
    from agents.worker_prompt import SYSTEM_PROMPT
    from experiments.worker_prompt_candidates import GUIDED
    from writer.prompt import SYSTEM_PROMPT as WRITER_PROMPT

    assert SYSTEM_PROMPT == GUIDED
    assert SYSTEM_PROMPT != WRITER_PROMPT
