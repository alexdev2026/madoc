import hashlib
import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from evaluation.report import score_docstring, summarize, summarize_by_repository
from evaluation.reference_metrics import ReferenceScores
from experiments import generation, results, targets
from writer import response
from experiments.baseline_1 import run_baseline_1, score_run
from experiments.baseline_2 import (
    create_context,
    group_by_dependencies,
    run_baseline_2,
)
from experiments.compare_baselines import (
    ALL,
    BOTH_USABLE,
    WITH_DEPENDENCIES,
    WITHOUT_DEPENDENCIES,
    compare,
)
from experiments.prompt_candidates import EXAMPLES, PROMPTS
from experiments.results import (
    format_comparison,
    format_tables,
    summarize_usage,
    write_results,
)
from experiments.targets import find_documented, get_evaluation, is_english
from llm.client import (
    ModelError,
    ModelResponse,
    ModelSettings,
    ModelUnavailableError,
)
from preprocessing.discovery import discover_repository
from preprocessing.pipeline import process_repository
from storage.database import Database, DatabaseError, GeneratedDocstring
from writer.messages import create_messages
from writer.prompt import SYSTEM_PROMPT

SETTINGS = ModelSettings("test-model")
SOURCE = '''\
def add(x, y):
    """Secret: add two numbers together and give back the final result."""
    if not x:
        raise ValueError
    return x + y


class Empty:
    """Secret class."""


def chinese():
    """返回值"""


def undocumented(): ...


def blank():
    """ """
'''
GOOD = """\
Add two numbers.

Args:
    x: The first number.
    y: The second number.

Returns:
    The total.

Raises:
    ValueError: If x is zero."""


class FakeClient:
    """Replies with `replies[name]`, which can be text, a response or an error."""

    def __init__(self, replies):
        self.replies = replies
        self.requests = []
        self.lock = threading.Lock()

    def get_model_details(self, model):
        return {"id": model, "quantization": "4bit"}

    def generate(self, messages, settings):
        with self.lock:
            self.requests.append(messages)
        content = messages[1]["content"]
        [reply] = [r for name, r in self.replies.items() if f"`{name}`" in content]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return ModelResponse(reply, "stop", 10, 5, 0, 0.1)
        return reply


@pytest.fixture
def database(tmp_path):
    root = tmp_path / "demo"
    (root / "tests").mkdir(parents=True)
    (root / "mod.py").write_text(SOURCE)
    (root / "tests/test_mod.py").write_text('def test():\n    """Test."""\n')
    with Database(tmp_path / "madoc.db") as database:
        database.save(process_repository(discover_repository(root)))
        yield database


@pytest.fixture
def components(database):
    return find_documented(database, "demo")


@pytest.fixture(autouse=True)
def no_wordnet(monkeypatch):
    """Use simple similarity scores, so that these tests do not need WordNet."""
    monkeypatch.setattr(
        "evaluation.report.compare_to_reference",
        lambda generated, reference: ReferenceScores(*[float(bool(generated))] * 3),
    )


def run(database, components, client, run_id="run", prompt="Prompt"):
    run_baseline_1(database, run_id, components, prompt, client, SETTINGS)
    return database.get_docstrings(run_id)


def replies(**changes):
    return {"add": GOOD, "Empty": "Do nothing.", "chinese": "Return.", **changes}


# Targets and messages


def test_only_documented_source_components_are_used(components):
    assert [item.name for item in components] == ["add", "Empty", "chinese"]
    assert [is_english(item) for item in components] == [True, True, False]


def test_evaluation_leaves_out_development_components(database, monkeypatch, tmp_path):
    path = tmp_path / "development.json"
    path.write_text('{"demo": ["demo::mod.py::add"]}')
    monkeypatch.setattr(targets, "DEVELOPMENT_FILE", path)
    monkeypatch.setattr(targets, "DATASET", ("demo",))

    evaluation = get_evaluation(database)
    development = targets.get_development(database)

    assert [item.name for item in evaluation["demo"]] == ["Empty", "chinese"]
    assert [item.name for item in development["demo"]] == ["add"]


def test_saved_development_components():
    saved = targets._load_development_ids()
    ids = [item for items in saved.values() for item in items]

    assert set(saved) == {*targets.DATASET, targets.DEVELOPMENT_REPOSITORY}
    assert len(ids) == len(set(ids)) == 98
    for repository_id, items in saved.items():
        assert all(item.startswith(f"{repository_id}::") for item in items)


def test_baseline_1_only_sends_the_component_itself(database, components):
    client = FakeClient(replies())
    run(database, components, client)
    sent = str(client.requests)

    assert len(client.requests) == 3
    assert "Secret" not in sent
    assert "返回值" not in sent
    assert "undocumented" not in sent
    assert "<context>" not in sent
    assert "demo" not in sent


def test_context_is_added_without_changing_the_rest(components):
    without = create_messages("Prompt", components[0], "code\n")
    with_context = create_messages("Prompt", components[0], "code\n", "More.\n")

    assert without[0] == with_context[0] == {"role": "system", "content": "Prompt"}
    assert without[1]["content"] == (
        "<target>\ncode\n</target>\n\n"
        "Write the docstring for the function `add` in <target>. "
        "Reply with only the docstring text, not code."
    )
    assert with_context[1]["content"] == (
        "<context>\nMore.\n</context>\n\n" + without[1]["content"]
    )


def test_prompts_are_different_and_have_the_same_output_rules():
    assert len(set(PROMPTS.values())) == 6
    for prompt in PROMPTS.values():
        assert "Reply with only the text of the docstring." in prompt


def test_writer_prompt_has_not_changed():
    """Results from different prompts cannot be compared.

    The prompt is "guided", chosen with Gemma 4 E2B on 2026-12-02. The Phase 1
    baselines used "minimal", which the tuning script keeps for comparison.
    """
    from experiments.writer_context_prompts import CANDIDATES, FIXED_SYSTEM
    from writer.prompt import REMINDER

    digest = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()

    assert SYSTEM_PROMPT == CANDIDATES["guided"].system
    assert REMINDER == CANDIDATES["guided"].reminder
    assert CANDIDATES["guided"].context_note is None
    assert digest == "27bbe14f64ec172d429a58cd7b4c1c6ada0f10f98a560a54458467d82ec38c44"
    old = hashlib.sha256(FIXED_SYSTEM.encode()).hexdigest()
    assert FIXED_SYSTEM == PROMPTS["minimal"]
    assert old == "73efc88f7b81fd800cea40343674039f0945b4c750935db8f61d8582120e8ca9"


def test_writer_messages_match_the_tuned_prompt(components):
    """The messages the agents and baselines send are the ones that were tuned."""
    from experiments.writer_context_prompts import CANDIDATES

    guided = CANDIDATES["guided"]
    for context in (None, "More.\n"):
        assert create_messages(SYSTEM_PROMPT, components[0], "code\n", context) == (
            guided.messages(components[0], "code\n", context)
        )


def test_prompt_examples_follow_our_own_rules():
    from evaluation.static_checks import check_docstring
    from preprocessing.cleaner import clean_source
    from preprocessing.discovery import FileRole, SourceFile
    from preprocessing.parser import parse_file

    file = SourceFile(
        "demo::a.py", "demo", Path("a.py"), Path("a.py"), FileRole.SOURCE,
        False, None, None,
    )  # fmt: skip
    parts = EXAMPLES.split("<target>\n")[1:]
    assert len(parts) == 3
    for part in parts:
        code, docstring = part.split("</target>\n\n")
        component = parse_file(file, code, clean_source(code)).components[0]
        result = check_docstring(docstring.strip(), component)

        assert result.problems == ()
        assert result.exceptions_found == result.exceptions_expected
        assert result.returns_correct in (True, None)
        if component.name == "load_scores":
            assert result.parameters.f1 == 1


# Generation


def test_results_are_saved(database, components):
    results = run(database, components, FakeClient(replies(Empty='"""Do nothing."""')))
    empty = results["demo::mod.py::Empty"]

    assert (empty.docstring, empty.response) == ("Do nothing.", '"""Do nothing."""')
    assert (empty.input_tokens, empty.output_tokens) == (10, 5)
    assert database.get_run_details("run")["system_prompt"] == "Prompt"
    assert database.get_run_details("run")["model"]["quantization"] == "4bit"


def test_finished_results_are_not_generated_again(database, components):
    run(database, components, FakeClient(replies()))
    client = FakeClient({})

    assert len(run(database, components, client)) == 3
    assert client.requests == []


def test_only_missing_replies_are_tried_again(database, components):
    unfinished = ModelResponse("Half of a", "length", 10, 1024, 0, 1)
    results = run(
        database,
        components,
        FakeClient(
            replies(add=ModelError("timed out"), Empty=unfinished, chinese="")
        ),
    )
    assert results["demo::mod.py::add"].error == "timed out"
    assert results["demo::mod.py::Empty"].docstring is None
    assert "length" in results["demo::mod.py::Empty"].error
    assert results["demo::mod.py::Empty"].response == "Half of a"
    assert "empty" in results["demo::mod.py::chinese"].error

    client = FakeClient(replies())
    results = run(database, components, client)

    assert len(client.requests) == 1
    assert results["demo::mod.py::add"].docstring == GOOD
    assert results["demo::mod.py::Empty"].docstring is None


def test_changed_input_is_generated_again(database, components, monkeypatch):
    run(database, components, FakeClient(replies()))
    monkeypatch.setattr(
        "experiments.baseline_1.create_messages",
        lambda *args: create_messages(*args, context="Different."),
    )
    client = FakeClient(replies())

    run(database, components, client)

    assert len(client.requests) == 3


def test_saved_responses_can_be_read_again(database, components, monkeypatch):
    before = run(database, components, FakeClient(replies(Empty="", add=ModelError("x"))))
    assert generation.read_saved_responses(database, "run") == 0
    assert database.get_docstrings("run") == before

    monkeypatch.setattr(response, "extract_docstring", lambda text: f"New: {text}")
    assert generation.read_saved_responses(database, "run") == 2
    after = database.get_docstrings("run")

    assert after["demo::mod.py::Empty"].docstring == "New: "
    assert after["demo::mod.py::Empty"].error is None
    assert after["demo::mod.py::chinese"].docstring == "New: Return."
    # There is no response to read, so the error is kept.
    assert after["demo::mod.py::add"] == before["demo::mod.py::add"]


def test_run_stops_if_lm_studio_stops(database, components, monkeypatch):
    monkeypatch.setattr(generation, "PARALLEL_REQUESTS", 1)
    client = FakeClient(replies(Empty=ModelUnavailableError("stopped")))

    with pytest.raises(ModelUnavailableError):
        run(database, components, client)

    # There is no error to save, so this is tried again when the run continues.
    assert "demo::mod.py::Empty" not in database.get_docstrings("run")
    assert len(run(database, components, FakeClient(replies()))) == 3


def test_a_run_cannot_use_two_prompts(database, components):
    run(database, components, FakeClient(replies()))

    with pytest.raises(DatabaseError, match="different details"):
        run(database, components, FakeClient(replies()), prompt="Another")


# Baseline 2


@pytest.fixture
def project(tmp_path):
    """Save files in which a needs b, b needs c, c needs b, and d needs nothing."""
    root = tmp_path / "project"
    root.mkdir()
    doc = '    """Secret."""\n'
    (root / "a.py").write_text(
        f"import b\n\nHIDDEN = 1\n\n\ndef a1():\n{doc}    b.b1()\n\n\n"
        f"def a2():\n{doc}    b.b1()\n"
    )
    (root / "b.py").write_text(f"import c\n\n\ndef b1():\n{doc}    c.c1()  # Call.\n")
    (root / "c.py").write_text(f"import b\n\n\ndef c1():\n{doc}    b.b1()\n")
    (root / "d.py").write_text(f"def d1():\n{doc}    return 1\n")
    with Database(tmp_path / "project.db") as database:
        database.save(process_repository(discover_repository(root)))
        yield database


NAMES = ("a1", "a2", "b1", "c1", "d1")


def run_2(database, client, prompt="Prompt", on_progress=lambda done, total: None):
    run_baseline_2(
        database,
        "run 2",
        find_documented(database, "project"),
        prompt,
        client,
        SETTINGS,
        on_progress,
    )
    return database.get_docstrings("run 2")


def test_components_are_grouped_by_all_their_dependencies(project):
    groups = group_by_dependencies(project, find_documented(project, "project"))
    names = {key: [item.name for item in items] for key, items in groups.items()}

    assert names == {
        ("project::b.py", "project::c.py"): ["a1", "a2"],
        ("project::c.py",): ["b1"],
        ("project::b.py",): ["c1"],
        (): ["d1"],
    }


def test_baseline_2_sends_the_component_and_full_dependencies(project):
    client = FakeClient(dict.fromkeys(NAMES, "Do it."))
    run_2(project, client)
    [sent] = [m[1]["content"] for m in client.requests if "`a1`" in m[1]["content"]]

    assert sent.startswith('<context>\n<file path="b.py">\nimport c\n')
    assert "c.c1()  # Call.\n</file>\n\n" in sent
    assert '<file path="c.py">\nimport b\n' in sent
    assert sent.count("<file ") == 2
    # The rest of the component's own file is left out.
    assert "HIDDEN" not in sent
    assert "a2" not in sent
    assert "Secret" not in str(client.requests)


def test_baselines_have_the_same_input_without_dependencies(project):
    components = find_documented(project, "project")
    first, second = (FakeClient(dict.fromkeys(NAMES, "Do it.")) for _ in range(2))
    run(project, components, first)
    run_2(project, second)

    one, two = project.get_docstrings("run"), project.get_docstrings("run 2")
    same = [name for name in one if one[name].input_hash == two[name].input_hash]
    assert same == ["project::d.py::d1"]
    assert create_context(project, []) is None


def test_baseline_2_runs_requests_with_the_same_context_together(project):
    client = FakeClient(dict.fromkeys(NAMES, "Do it."))
    progress = []
    run_2(project, client, on_progress=lambda *values: progress.append(values))
    contexts = [m[1]["content"].partition("<target>")[0] for m in client.requests]

    assert len(contexts) == 5
    assert sum(a != b for a, b in zip(contexts, contexts[1:])) == 3
    assert progress == [(done, 5) for done in range(1, 6)]
    assert project.get_run_details("run 2")["parallel_requests"] == 1


def test_baseline_2_can_be_continued(project):
    replies = dict.fromkeys(NAMES, "Do it.")
    results = run_2(project, FakeClient({**replies, "b1": ModelError("too long")}))
    assert results["project::b.py::b1"].docstring is None
    assert results["project::b.py::b1"].error == "too long"

    client = FakeClient(replies)
    results = run_2(project, client)

    assert len(client.requests) == 1
    assert results["project::b.py::b1"].docstring == "Do it."


def test_requests_can_run_one_at_a_time(database, components):
    running = []
    most = []

    class SlowClient(FakeClient):
        def generate(self, messages, settings):
            running.append(1)
            most.append(len(running))
            threading.Event().wait(0.01)
            running.pop()
            return super().generate(messages, settings)

    requests = [
        generation.Request(item.component_id, create_messages("P", item, "code"))
        for item in components
    ]
    database.create_run("one", "test", {})
    count = generation.generate_docstrings(
        database, "one", requests, SlowClient(replies()), SETTINGS, parallel=1
    )

    assert (count, most) == (3, [1, 1, 1])


def test_comparison_uses_the_same_components_for_both_runs(project):
    components = find_documented(project, "project")
    good = dict.fromkeys(NAMES, "Do it.")
    run(project, components, FakeClient({**good, "a1": "", "d1": ""}))
    run_2(project, FakeClient({**good, "b1": ModelError("too long")}))
    first, second = (
        score_run(project, name, {"project": components})["project"]
        for name in ("run", "run 2")
    )
    comparison = compare(first, second, {"project::d.py::d1"})
    results = {
        group: [
            (item["targets"], item["static"]["coverage"]) for item in summaries.values()
        ]
        for group, summaries in comparison.items()
    }

    assert results == {
        ALL: [(5, 0.6), (5, 0.8)],
        BOTH_USABLE: [(2, 1), (2, 1)],
        WITH_DEPENDENCIES: [(4, 0.75), (4, 0.75)],
        WITHOUT_DEPENDENCIES: [(1, 0), (1, 1)],
    }
    tables = format_comparison(comparison)
    assert "| Baseline 1 | 5 | 60.0% |" in tables
    assert "| Baseline 2 | 5 | 80.0% |" in tables
    assert f"## {BOTH_USABLE}" in tables
    with pytest.raises(ValueError, match="same components"):
        compare(first, second[1:], set())


# Scores


def test_scores(database, components):
    run(database, components, FakeClient(replies(Empty="**Bad**")))
    summary = summarize(score_run(database, "run", {"demo": components})["demo"])
    static = summary["static"]

    assert summary["targets"] == 3
    assert static["coverage"] == static["code_preserved"] == 1
    assert static["google_style"] == pytest.approx(2 / 3)
    assert static["format_problems"] == {
        "summary_without_punctuation": 1,
        "markdown": 1,
    }
    assert static["parameter_f1"] == static["exception_coverage"] == 1
    assert (static["parameters_expected"], static["exceptions_expected"]) == (2, 1)
    assert (static["returns_correct"], static["returns_checked"]) == (1, 2)
    assert static["returns_strict"] == 1
    # The Chinese docstring is not compared, and one of the others is short.
    assert summary["reference"]["compared"] == 2
    assert summary["reference_10_words_or_more"]["compared"] == 1


def test_missing_docstrings_count_as_failures(database, components):
    run(database, components[1:], FakeClient(replies()))
    summary = summarize(score_run(database, "run", {"demo": components})["demo"])
    static = summary["static"]

    assert static["coverage"] == pytest.approx(2 / 3)
    assert static["code_preserved"] == pytest.approx(2 / 3)
    assert static["google_style"] == pytest.approx(2 / 3)
    assert (static["parameter_recall"], static["exception_coverage"]) == (0, 0)
    assert static["returns_correct"] == static["returns_strict"] == 0.5
    assert summary["reference"]["rouge_l"] == 0.5
    # Only docstrings that exist have a length or a format.
    assert summary["average_words"] == 1.5
    assert static["format_problems"] == {}


def test_docstring_that_cannot_be_added_is_not_preserved(database, components):
    scored = score_docstring(components[0], "Do it.", "x = 1\n", compare=False)

    assert not scored.code_preserved
    assert scored.reference is None


def test_summary_of_nothing():
    summary = summarize([])

    assert summary["targets"] == 0
    assert summary["static"]["coverage"] is None
    assert summary["static"]["parameter_f1"] is None
    assert summary["reference"]["corpus_bleu_4"] is None


def test_all_repositories_are_combined_by_component(database, components):
    run(database, components, FakeClient(replies()))
    scored = score_run(database, "run", {"a": components[:1], "b": components[1:]})
    summaries = summarize_by_repository(scored)

    assert {name: item["targets"] for name, item in summaries.items()} == {
        "a": 1,
        "b": 2,
        "all": 3,
    }


# Result files


def test_results_can_be_written(database, components, tmp_path):
    run(database, components, FakeClient(replies(Empty="")))
    scored = score_run(database, "run", {"demo": components})
    summaries = summarize_by_repository(scored)
    write_results(tmp_path / "results", summaries, scored, {"model": "é"})

    saved = json.loads((tmp_path / "results/summary.json").read_text())
    lines = (tmp_path / "results/docstrings.jsonl").read_text().splitlines()
    rows = {item["component_id"]: item for item in map(json.loads, lines)}

    assert saved["details"] == {"model": "é"}
    assert saved["results"]["all"]["targets"] == 3
    assert rows["demo::mod.py::add"]["generated"] == GOOD
    assert rows["demo::mod.py::add"]["static"]["parameters"]["correct"] == 2
    assert rows["demo::mod.py::Empty"]["generated"] is None
    assert rows["demo::mod.py::chinese"]["reference"] is None


def test_tables_show_how_many_items_were_scored(database, components):
    run(database, components, FakeClient(replies()))
    scored = score_run(database, "run", {"demo": components})
    tables = format_tables(summarize_by_repository(scored))

    assert "| demo | 3 | 100.0% | 100.0% | 100.0% |" in tables
    assert "| 1.000 (2) | 100.0% (1) | 100.0% (2) | 100.0% |" in tables
    assert "Secret" not in tables


def test_tables_of_nothing():
    assert "| all | 0 | – | – | – |" in format_tables(summarize_by_repository({}))


def test_usage(database, components):
    error = ModelError("timed out")
    results = run(database, components, FakeClient(replies(add=error, Empty="")))
    usage = summarize_usage(results)

    assert (usage["requests"], usage["input_tokens"]) == (3, 20)
    assert (usage["largest_input_tokens"], usage["output_tokens"]) == (10, 10)
    assert usage["errors"] == {"timed out": 1, "the response is empty": 1}


def test_context_is_input_and_output_tokens():
    def result(name, *tokens, **values):
        values = {"docstring": None, **values}
        return GeneratedDocstring(
            name, "hash", input_tokens=tokens[0], output_tokens=tokens[1], **values
        )

    items = [
        result("a", 100, 20, docstring="Do it."),
        result("b", 10, 5, error="not usable"),  # It still used the context.
        result("c", None, None, error="timed out"),
    ]
    usage = summarize_usage({item.component_id: item for item in items})

    assert usage["context_tokens"] == {
        "requests": 2,
        "average": 67.5,
        "min": 15,
        "max": 120,
    }
    assert summarize_usage({})["context_tokens"]["average"] is None


def test_time_of_every_part_of_a_run_is_added_up(tmp_path):
    folder = tmp_path / "results"
    assert results.summarize_sessions(folder)["sessions"] == 0

    for minutes, count in ((90, 10), (1, 0), (30, 5)):
        started = datetime.now(UTC) - timedelta(minutes=minutes)
        results.record_session(folder, started, count)
    summary = results.summarize_sessions(folder)

    # The part without new results is left out.
    assert (summary["sessions"], summary["generated"]) == (2, 15)
    assert summary["seconds"] == pytest.approx(2 * 60 * 60, abs=5)


def test_usage_table():
    usage = {
        "requests": 15,
        "context_tokens": {
            "requests": 15,
            "average": 1234.56,
            "min": 90,
            "max": 12_596,
        },
    }
    sessions = {"sessions": 2, "generated": 15, "seconds": 7384.4}
    table = results.format_usage(usage, sessions)

    assert "| 2h 3m 4s |" in table
    assert "| 1,234.6 |" in table
    assert "| 90 |" in table
    assert "| 12,596 |" in table
    assert "incomplete" in results.format_usage(usage, {**sessions, "generated": 9})

    empty = summarize_usage({})
    table = results.format_usage(empty, results.summarize_sessions(Path("missing")))
    assert "not recorded" in table


def test_uncommitted_changes_are_an_error(monkeypatch):
    output = {"status": " M main.py", "rev-parse": "abc123"}
    monkeypatch.setattr(results, "_git", lambda command, *_: output[command])
    with pytest.raises(results.UncommittedChangesError, match="main.py"):
        results.get_code_version()

    output["status"] = ""
    assert results.get_code_version() == "abc123"


def test_sample_runs_have_their_own_names_and_components(monkeypatch):
    from experiments import sample

    whole = {"repo": ["a", "b", "c"]}
    monkeypatch.setattr(sample, "get_evaluation", lambda database: whole)
    monkeypatch.setattr(sample, "_load_sample_ids", lambda: {"repo": ["b"]})

    class Item:
        def __init__(self, component_id):
            self.component_id = component_id

    whole["repo"] = [Item("a"), Item("b"), Item("c")]

    components, suffix = sample.get_components(None, sample=True)
    assert suffix == "_sample"
    assert [item.component_id for item in components["repo"]] == ["b"]

    components, suffix = sample.get_components(None, sample=False)
    assert suffix == "" and components is whole
