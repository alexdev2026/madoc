import json
import random
from itertools import combinations
from textwrap import dedent

import pytest

from graph.dependency_graph import (
    DependencyGraph,
    DependencyKind,
    GraphError,
    build_graph,
    load_file_graph,
    load_repository_graph,
)
from preprocessing.discovery import discover_repository
from preprocessing.metadata import Dependency
from preprocessing.pipeline import process_repository
from storage.database import Database, RecordNotFoundError


def make(edges: dict[str, str]) -> dict[str, list[Dependency]]:
    """Create dependencies from text such as {"a": "b c? d*"}.

    "?" marks an import inside a function, and "*" one for type checking.
    """
    dependencies: dict[str, list[Dependency]] = {}
    for file_id, text in edges.items():
        dependencies[file_id] = [
            Dependency(
                file_id=item.rstrip("?*"),
                type_checking_only=item.endswith("*"),
                in_function_only=item.endswith("?"),
            )
            for item in text.split()
        ]
    return dependencies


def build(edges: dict[str, str], *targets: str) -> DependencyGraph:
    return build_graph(targets or edges, make(edges))


def order(graph: DependencyGraph) -> list[str]:
    """Return the groups in order, with files in the same group joined by "+"."""
    return ["+".join(group.file_ids) for group in graph.groups]


def ignored(graph: DependencyGraph) -> list[tuple[str, str]]:
    return [(item.file_id, item.depends_on) for item in graph.ignored]


# Order and groups


def test_example_from_the_project_overview():
    graph = build({"main": "processor", "processor": "utils", "utils": ""})

    assert order(graph) == ["utils", "processor", "main"]
    assert [group.level for group in graph.groups] == [0, 1, 2]
    assert [group.depends_on for group in graph.groups] == [
        (),
        ("utils",),
        ("processor",),
    ]


def test_independent_files_share_a_level():
    graph = build({"a": "c", "b": "c", "c": "", "d": "a b c", "e": ""})

    assert [(group.group_id, group.level) for group in graph.groups] == [
        ("c", 0),
        ("e", 0),
        ("a", 1),
        ("b", 1),
        ("d", 2),
    ]


def test_files_in_a_required_cycle_are_grouped():
    graph = build({"top": "b", "a": "b", "b": "c", "c": "a base", "base": ""})
    cycle = graph.groups[1]

    assert order(graph) == ["base", "a+b+c", "top"]
    assert cycle.group_id == "a"
    assert cycle.depends_on == ("base",)
    assert graph.groups[2].depends_on == ("a",)
    assert graph.ignored == ()


def test_separate_cycles_are_separate_groups():
    graph = build({"a": "b", "b": "a c", "c": "d", "d": "c"})

    assert order(graph) == ["c+d", "a+b"]


def test_file_that_depends_on_itself():
    graph = build({"a": "a"})

    assert order(graph) == ["a"]
    assert graph.groups[0].depends_on == ()


def test_empty_graph():
    assert build({}) == DependencyGraph(target_ids=(), groups=(), ignored=())


# Optional dependencies


@pytest.mark.parametrize("mark", ["?", "*"])
def test_optional_dependency_sets_the_order_without_a_cycle(mark):
    graph = build({"a": f"b{mark}", "b": ""})

    assert order(graph) == ["b", "a"]
    assert graph.ignored == ()


@pytest.mark.parametrize(
    ("mark", "kind"),
    [("?", DependencyKind.IN_FUNCTION), ("*", DependencyKind.TYPE_CHECKING)],
)
def test_optional_dependency_is_ignored_to_avoid_a_cycle(mark, kind):
    graph = build({"a": "b", "b": f"a{mark}"})

    assert order(graph) == ["b", "a"]
    assert ignored(graph) == [("b", "a")]
    assert graph.ignored[0].kind == kind


def test_type_checking_is_ignored_before_imports_in_functions():
    assert ignored(build({"a": "b?", "b": "a*"})) == [("b", "a")]
    assert ignored(build({"a": "b*", "b": "a?"})) == [("a", "b")]


def test_only_one_dependency_is_ignored_for_each_cycle():
    graph = build({"a": "b?", "b": "c?", "c": "a?"})

    assert ignored(graph) == [("c", "a")]
    assert order(graph) == ["c", "b", "a"]


def test_optional_dependencies_inside_a_group_are_not_ignored():
    graph = build({"a": "b c", "b": "a? c", "c": "a b*"})

    assert order(graph) == ["a+b+c"]
    assert graph.ignored == ()


def test_group_and_another_file_can_need_each_other():
    graph = build({"a": "b c?", "b": "a", "c": "b*"})

    assert order(graph) == ["c", "a+b"]
    assert ignored(graph) == [("c", "b")]


def test_optional_dependency_can_create_a_cycle_through_a_group():
    graph = build({"a": "b", "b": "a x", "x": "y", "y": "a?"})

    assert order(graph) == ["y", "x", "a+b"]
    assert ignored(graph) == [("y", "a")]


# Targets


def test_only_targets_and_their_dependencies_are_included():
    graph = build({"a": "b", "b": "c?", "c": "", "other": "a"}, "a")

    assert graph.target_ids == ("a",)
    assert order(graph) == ["c", "b", "a"]


def test_cycles_outside_the_targets_have_no_effect():
    edges = {"a": "b", "b": "", "x": "a y?", "y": "x?"}

    assert ignored(build(edges)) == [("y", "x")]
    assert ignored(build(edges, "a")) == []


def test_ignored_dependencies_are_still_included():
    graph = build({"a": "b", "b": "a* types*", "types": ""}, "a")

    assert order(graph) == ["types", "b", "a"]
    assert ignored(graph) == [("b", "a")]


def test_missing_dependencies_are_an_error():
    with pytest.raises(GraphError, match="missing"):
        build({"a": "missing"})


# Larger graphs


def test_long_chains_do_not_reach_the_recursion_limit():
    count = 5000
    chain = {f"{n:05}": f"{n + 1:05}" for n in range(count)}

    graph = build({**chain, f"{count:05}": ""})
    assert len(graph.groups) == count + 1
    assert graph.groups[-1].level == count

    cycle = build({**chain, f"{count:05}": "00000"})
    assert len(cycle.groups) == 1


def find_reachable(edges: dict[str, set[str]]) -> dict[str, set[str]]:
    """Find everything each file leads to, in a simple but slow way."""
    reachable = {file_id: set(items) for file_id, items in edges.items()}
    for middle in edges:
        for file_id in edges:
            if middle in reachable[file_id]:
                reachable[file_id] |= reachable[middle]
    return reachable


@pytest.mark.parametrize("seed", range(300))
def test_random_graphs_follow_every_rule(seed):
    generator = random.Random(seed)
    files = [f"f{n}" for n in range(generator.randint(1, 12))]
    chance = generator.choice([0.05, 0.1, 0.2, 0.4])
    edges = {
        file_id: " ".join(
            other + generator.choice(["", "?", "?", "*", "*"])
            for other in files
            if generator.random() < chance
        )
        for file_id in files
    }
    dependencies = make(edges)
    graph = build(edges)
    check_rules(graph, dependencies)

    # The result does not depend on the order of the input.
    shuffled = list(dependencies.items())
    generator.shuffle(shuffled)
    for _, items in shuffled:
        generator.shuffle(items)
    targets = generator.sample(files, len(files))
    assert build_graph(targets, dict(shuffled)) == graph


def check_rules(graph, dependencies):
    group_of = {file_id: g for g in graph.groups for file_id in g.file_ids}
    position = {group.group_id: n for n, group in enumerate(graph.groups)}

    # Every file is in exactly one group.
    assert sum(len(group.file_ids) for group in graph.groups) == len(group_of)
    assert set(group_of) == set(dependencies)

    # Files share a group only if they need each other when they are loaded.
    required = {
        file_id: {
            item.file_id
            for item in items
            if not item.type_checking_only and not item.in_function_only
        }
        for file_id, items in dependencies.items()
    }
    reachable = find_reachable(required)
    for first, second in combinations(dependencies, 2):
        assert (group_of[first] == group_of[second]) == (
            second in reachable[first] and first in reachable[second]
        )

    # Every dependency is in the same group, finished first, or ignored.
    ignored_edges = set(ignored(graph))
    expected: dict[str, set[str]] = {g.group_id: set() for g in graph.groups}
    for file_id, items in dependencies.items():
        for item in items:
            group, needed = group_of[file_id], group_of[item.file_id]
            if group == needed:
                assert (file_id, item.file_id) not in ignored_edges
            elif (file_id, item.file_id) in ignored_edges:
                assert item.type_checking_only or item.in_function_only
            else:
                assert position[needed.group_id] < position[group.group_id]
                expected[group.group_id].add(needed.group_id)
    assert {g.group_id: set(g.depends_on) for g in graph.groups} == expected

    # Adding back any ignored dependency would create a cycle.
    leads_to = find_reachable(expected)
    for file_id, depends_on in ignored_edges:
        group, needed = group_of[file_id], group_of[depends_on]
        assert group.group_id in leads_to[needed.group_id]
        assert position[needed.group_id] > position[group.group_id]

    # Each level is as low as possible.
    levels = {group.group_id: group.level for group in graph.groups}
    for group in graph.groups:
        assert group.level == max(
            (levels[item] + 1 for item in group.depends_on), default=0
        )


# Loading from the database


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "demo"
    for path, text in {
        "app.py": """\
            from typing import TYPE_CHECKING
            from models import User
            if TYPE_CHECKING:
                from types_only import Alias
            def main(): ...
            """,
        "models.py": """\
            from tests.factory import build
            class User:
                def save(self):
                    from app import main
            """,
        "types_only.py": "from app import main\nAlias = int\n",
        "unused.py": "",
        "bad.py": "print 'python 2'\n",
        "tests/factory.py": "def build(): ...\n",
        "tests/test_app.py": "import app\n",
    }.items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(dedent(text))
    return root


@pytest.fixture
def database(tmp_path):
    with Database(tmp_path / "madoc.db") as database:
        yield database


def save(database, root, only=None):
    repository = discover_repository(root)
    results = process_repository(repository)
    if only is not None:
        results = results.select(repository.get_file(only))
    database.save(results)


def paths(file_ids):
    return [file_id.partition("::")[2] for file_id in file_ids]


def test_repository_graph_documents_source_files(database, root):
    save(database, root)
    graph = load_repository_graph(database, "demo")

    assert paths(graph.target_ids) == [
        "app.py",
        "models.py",
        "types_only.py",
        "unused.py",
    ]
    # The factory is only needed as a dependency, and test_app.py is not needed.
    assert [paths(group.file_ids) for group in graph.groups] == [
        ["tests/factory.py"],
        ["unused.py"],
        ["models.py"],
        ["app.py"],
        ["types_only.py"],
    ]
    assert [(*paths(edge), i.kind) for edge, i in zip(ignored(graph), graph.ignored)] == [
        ("app.py", "types_only.py", DependencyKind.TYPE_CHECKING),
        ("models.py", "app.py", DependencyKind.IN_FUNCTION),
    ]


def test_repository_graph_can_include_every_role(database, root):
    save(database, root)
    graph = load_repository_graph(database, "demo", all_roles=True)

    assert "demo::tests/test_app.py" in graph.target_ids
    assert len(graph.target_ids) == 6


def test_file_graph_documents_one_file(database, root):
    save(database, root)
    graph = load_file_graph(database, "demo::tests/test_app.py")

    assert paths(graph.target_ids) == ["tests/test_app.py"]
    assert "demo::unused.py" not in {f for g in graph.groups for f in g.file_ids}
    [target] = [g for g in graph.groups if g.group_id == graph.target_ids[0]]
    assert target.depends_on == ("demo::app.py",)
    # This is only reached through an ignored dependency of app.py, so it does
    # not have to be finished before the target.
    assert "demo::types_only.py" in {g.group_id for g in graph.groups}


def test_file_graph_is_the_same_after_saving_only_that_file(database, root, tmp_path):
    save(database, root)
    with Database(tmp_path / "single.db") as single:
        save(single, root, only="app.py")

        assert load_file_graph(single, "demo::app.py") == load_file_graph(
            database, "demo::app.py"
        )
        # The rest of the repository is missing, so this would be incomplete.
        with pytest.raises(GraphError, match="without --file"):
            load_repository_graph(single, "demo")


def test_unknown_and_failed_files_are_errors(database, root):
    save(database, root)

    with pytest.raises(RecordNotFoundError):
        load_repository_graph(database, "missing")
    for path in ("missing.py", "bad.py"):
        with pytest.raises(RecordNotFoundError, match=path):
            load_file_graph(database, f"demo::{path}")


def test_database_lookups_agree(database, root):
    save(database, root)
    dependencies = database.get_repository_dependencies("demo")

    assert list(dependencies) == database.get_file_ids("demo")
    for file_id, items in dependencies.items():
        assert items == database.get_dependencies(file_id)


def test_graph_can_be_saved_as_json(database, root):
    save(database, root)
    data = load_repository_graph(database, "demo").to_dict()
    saved = json.loads(json.dumps(data))

    assert saved["groups"][0]["file_ids"] == ["demo::tests/factory.py"]
    assert saved["ignored"][0]["kind"] == "type_checking"
