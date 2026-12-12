from pathlib import Path
from textwrap import dedent

import pytest

from config.paths import REPOSITORIES_DIR
from preprocessing.discovery import discover_repository
from preprocessing.import_resolver import find_all_dependencies, resolve_imports
from preprocessing.libraries import find_libraries
from preprocessing.metadata import ResolutionStatus, TargetKind
from preprocessing.pipeline import process_file
from preprocessing.source import SourceError

FIXTURES = Path(__file__).parent / "fixtures" / "imports"
ITSDANGEROUS = REPOSITORIES_DIR / "itsdangerous"


class Resolved:
    """A repository after import resolution, with short ways to check it."""

    def __init__(self, root: Path) -> None:
        self.repository = discover_repository(root)
        self.metadata = {}
        for file in self.repository.files:
            try:
                self.metadata[file.file_id] = process_file(file).metadata
            except SourceError:
                pass  # Some tests include files that cannot be parsed.
        resolve_imports(
            self.repository, self.metadata, find_libraries(self.repository)
        )

    def file(self, path: str):
        return self.metadata[f"{self.repository.repository_id}::{path}"]

    def dependencies(self, path: str) -> list[str]:
        return [d.file_id.partition("::")[2] for d in self.file(path).dependencies]

    def resolution(self, path: str, name: str):
        """Return the result for the import of `name`, or of a whole module."""
        [found] = [
            imported.resolution
            for imported in self.file(path).imports
            if name == (imported.name or imported.module)
        ]
        return found

    def status(self, path: str, name: str) -> ResolutionStatus:
        return self.resolution(path, name).status

    def targets(self, path: str, name: str) -> list[tuple[TargetKind, str]]:
        return [(t.kind, t.path) for t in self.resolution(path, name).targets]


@pytest.fixture
def resolve(tmp_path):
    def create(files: dict[str, str]) -> Resolved:
        for name, text in files.items():
            path = tmp_path / "demo" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(dedent(text))
        return Resolved(tmp_path / "demo")

    return create


# The 11 cases, each with its own repository in tests/fixtures/imports.


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("case_01_package_directory", {"main.py": ["mypackage/__init__.py"]}),
        (
            "case_02_no_init_file",
            {"main.py": ["company/tools/numbers.py", "company/tools/text.py"]},
        ),
        (
            "case_03_relative_imports",
            {
                "main.py": ["pkg/sub/service.py"],
                "pkg/sub/service.py": ["pkg/sub/helpers.py", "pkg/utils.py"],
            },
        ),
        (
            "case_04_aliases",
            {"main.py": ["mypackage/models.py", "mypackage/utils.py"]},
        ),
        ("case_05_several_modules", {"main.py": ["mypackage/utils.py"]}),
        ("case_06_similar_names", {"main.py": ["utils.py"]}),
        (
            "case_07_name_clashes",
            {
                "main.py": ["calendar.py", "pkg/client.py"],
                "pkg/client.py": ["pkg/json.py"],
            },
        ),
        (
            "case_08_kinds_of_name",
            {"main.py": ["mypackage/__init__.py", "mypackage/utils.py"]},
        ),
        (
            "case_09_reexports",
            {
                "from_import.py": ["pkg/deep/core.py", "pkg/signer.py"],
                "attribute.py": ["pkg/encoding.py", "pkg/signer.py"],
                "renamed.py": ["pkg/signer.py"],
                "defined_in_init.py": ["pkg/__init__.py"],
                "pkg/__init__.py": [
                    "pkg/deep/core.py",
                    "pkg/encoding.py",
                    "pkg/signer.py",
                ],
                "pkg/deep/__init__.py": ["pkg/deep/core.py"],
            },
        ),
        ("case_10_other_languages", {"main.py": ["pkg/fallback.py"]}),
        (
            "case_11_duplicate_paths",
            {
                "only_in_one.py": ["one/shared/utils.py"],
                "one/main.py": ["one/shared/utils.py"],
                "two/main.py": ["two/shared/utils.py"],
            },
        ),
    ],
)
def test_dependencies_in_each_case(case, expected):
    resolved = Resolved(FIXTURES / case)

    # Files that are not listed must have no dependencies.
    assert {
        metadata.path: resolved.dependencies(metadata.path)
        for metadata in resolved.metadata.values()
        if metadata.dependencies
    } == expected


def test_case_5_each_module_is_resolved_separately():
    resolved = Resolved(FIXTURES / "case_05_several_modules")

    assert resolved.status("main.py", "hashlib") == ResolutionStatus.STANDARD_LIBRARY
    assert resolved.status("main.py", "hmac") == ResolutionStatus.STANDARD_LIBRARY
    assert resolved.status("main.py", "mypackage.utils") == ResolutionStatus.INTERNAL


def test_case_6_names_must_match_exactly():
    resolved = Resolved(FIXTURES / "case_06_similar_names")

    assert resolved.status("no_match.py", "my_utils") == ResolutionStatus.THIRD_PARTY


def test_case_7_libraries_are_told_apart_from_files():
    resolved = Resolved(FIXTURES / "case_07_name_clashes")
    requests = resolved.resolution("pkg/client.py", "requests")
    [standard, local] = [
        imported.resolution.status
        for imported in resolved.file("pkg/client.py").imports
        if "json" in (imported.module, imported.name)
    ]

    assert requests.status == ResolutionStatus.THIRD_PARTY
    assert requests.reason == "listed in requirements.txt"
    assert standard == ResolutionStatus.STANDARD_LIBRARY
    assert local == ResolutionStatus.INTERNAL


def test_case_8_kinds_of_imported_name():
    resolved = Resolved(FIXTURES / "case_08_kinds_of_name")

    package = "mypackage/__init__.py"
    assert resolved.targets("main.py", "LIMIT") == [(TargetKind.VARIABLE, package)]
    assert resolved.targets("main.py", "Runner") == [(TargetKind.CLASS, package)]
    assert resolved.targets("main.py", "run") == [(TargetKind.FUNCTION, package)]
    assert resolved.targets("main.py", "utils") == [
        (TargetKind.MODULE, "mypackage/utils.py")
    ]


def test_case_9_records_the_files_that_pass_a_name_on():
    resolved = Resolved(FIXTURES / "case_09_reexports")
    [target] = resolved.resolution("from_import.py", "Engine").targets

    assert target.component_id == "case_09_reexports::pkg/deep/core.py::Engine"
    assert target.reexported_by == [
        "case_09_reexports::pkg/__init__.py",
        "case_09_reexports::pkg/deep/__init__.py",
    ]


def test_case_10_native_modules():
    resolved = Resolved(FIXTURES / "case_10_other_languages")

    assert resolved.status("main.py", "fast") == ResolutionStatus.NATIVE
    assert resolved.status("main.py", "escape") == ResolutionStatus.NATIVE
    assert resolved.status("main.py", "zlib") == ResolutionStatus.STANDARD_LIBRARY
    assert [
        imported.resolution.status
        for imported in resolved.file("main.py").imports
        if imported.name == "parse"
    ] == [ResolutionStatus.NATIVE, ResolutionStatus.INTERNAL]


def test_case_11_equal_matches_are_ambiguous():
    resolved = Resolved(FIXTURES / "case_11_duplicate_paths")
    result = resolved.resolution("ambiguous.py", "shared.utils")

    assert result.status == ResolutionStatus.AMBIGUOUS
    assert result.targets == []
    assert result.candidates == [
        "case_11_duplicate_paths::one/shared/utils.py",
        "case_11_duplicate_paths::two/shared/utils.py",
    ]


# Finding modules


def test_src_layout_and_tests_that_import_each_other(resolve):
    resolved = resolve(
        {
            "pyproject.toml": "",
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": "def run(): ...",
            "tests/helpers.py": "def check(): ...",
            "tests/conftest.py": "",
            "tests/unit/test_a.py": "from pkg.core import run\nfrom helpers import check",
        }
    )

    assert resolved.dependencies("tests/unit/test_a.py") == [
        "src/pkg/core.py",
        "tests/helpers.py",
    ]


def test_tests_prefer_their_own_project(resolve):
    files = {
        f"{name}/{path}": text
        for name in ("one", "two")
        for path, text in {
            "pyproject.toml": "",
            "src/utils.py": "def clean(): ...",
            "tests/test_a.py": "from utils import clean",
        }.items()
    }

    resolved = resolve(files)

    assert resolved.dependencies("one/tests/test_a.py") == ["one/src/utils.py"]
    assert resolved.dependencies("two/tests/test_a.py") == ["two/src/utils.py"]


def test_another_project_listed_as_a_dependency_is_internal(resolve):
    resolved = resolve(
        {
            "core/pyproject.toml": "[project]\nname = 'demo-core'",
            "core/src/demo_core/__init__.py": "def run(): ...",
            "cli/pyproject.toml": (
                "[project]\nname = 'cli'\ndependencies = ['demo-core']"
            ),
            "cli/src/cli/main.py": "from demo_core import run",
        }
    )

    assert resolved.dependencies("cli/src/cli/main.py") == [
        "core/src/demo_core/__init__.py"
    ]


def test_preloaded_modules_always_win(resolve):
    resolved = resolve({"main.py": "import sys\nsys.path", "sys.py": "path = []"})

    assert resolved.status("main.py", "sys") == ResolutionStatus.STANDARD_LIBRARY
    assert resolved.dependencies("main.py") == []


def test_library_wins_if_the_file_lacks_the_name(resolve):
    resolved = resolve(
        {
            "main.py": "import calendar\nfrom random import choice\ncalendar.month()",
            "calendar.py": "def holiday(): ...",
            "random.py": "def unrelated(): ...",
        }
    )

    assert resolved.dependencies("main.py") == []


def test_standard_library_wins_over_installed_code(resolve):
    resolved = resolve(
        {
            "pyproject.toml": "",
            "src/calendar.py": "def month(): ...",
            "src/pkg/__init__.py": "",
            "src/pkg/main.py": "from calendar import month",
        }
    )

    assert resolved.status("src/pkg/main.py", "month") == (
        ResolutionStatus.STANDARD_LIBRARY
    )


def test_package_without_init_does_not_hide_a_library(resolve):
    resolved = resolve(
        {
            "requirements.txt": "docker",
            "main.py": "import docker\nfrom docker import build\ndocker.from_env()",
            "docker/build.py": "",
        }
    )

    assert resolved.status("main.py", "docker") == ResolutionStatus.THIRD_PARTY
    assert resolved.status("main.py", "build") == ResolutionStatus.THIRD_PARTY


def test_folder_does_not_match_an_undeclared_library(resolve):
    resolved = resolve(
        {"main.py": "import docker\ndocker.from_env()", "docker/build.py": ""}
    )

    assert resolved.status("main.py", "docker") == ResolutionStatus.THIRD_PARTY


def test_file_named_after_the_library_it_imports(resolve):
    resolved = resolve(
        {
            "app/__init__.py": "",
            "app/celery.py": "from celery import Celery\napp = Celery()",
            "app/tasks.py": "from celery import shared_task",
        }
    )

    assert resolved.status("app/celery.py", "Celery") == ResolutionStatus.THIRD_PARTY
    assert resolved.status("app/tasks.py", "shared_task") == (
        ResolutionStatus.THIRD_PARTY
    )


def test_scripts_inside_a_package_need_evidence(resolve):
    resolved = resolve(
        {
            "app/__init__.py": "",
            "app/utils.py": "def clean(): ...",
            "app/settings.py": "DEBUG = True",
            "app/script.py": "from utils import clean\nfrom settings import *",
        }
    )
    star = resolved.resolution("app/script.py", "*")

    assert resolved.dependencies("app/script.py") == ["app/utils.py"]
    assert star.status == ResolutionStatus.UNRESOLVED
    assert star.candidates == ["demo::app/settings.py"]


@pytest.mark.parametrize("root", ["", "src/"])
def test_folder_inside_a_package_does_not_hide_a_library(resolve, root):
    # AutoGen has this layout: agents/ and tools/ have no __init__.py, and they
    # contain packages named after the library that they use.
    resolved = resolve(
        {
            f"{root}pkg/__init__.py": "",
            f"{root}pkg/agents/azure/__init__.py": "from ._agent import Agent",
            f"{root}pkg/agents/azure/_agent.py": (
                "import azure.identity\nfrom azure.ai.models import Agent"
            ),
            f"{root}pkg/tools/azure/__init__.py": "",
            f"{root}pkg/tools/azure/search.py": "from azure.search.models import Query",
        }
    )
    agents = f"{root}pkg/agents/azure"

    for path, name in [
        (f"{agents}/__init__.py", "Agent"),
        (f"{agents}/_agent.py", "azure.identity"),
        (f"{agents}/_agent.py", "Agent"),
        (f"{root}pkg/tools/azure/search.py", "Query"),
    ]:
        assert resolved.status(path, name) == ResolutionStatus.THIRD_PARTY
        assert resolved.dependencies(path) == []


@pytest.mark.parametrize("root", ["", "src/"])
def test_folder_inside_a_package_needs_the_imported_name(resolve, root):
    azure = f"{root}pkg/agents/azure"
    resolved = resolve(
        {
            f"{root}pkg/__init__.py": "",
            f"{azure}/__init__.py": "",
            f"{azure}/core.py": "def local(): ...",
            f"{azure}/library.py": "from azure.core import PipelineClient",
            f"{azure}/script.py": "from azure.core import local",
        }
    )

    # core.py does not define PipelineClient, so this must be the library.
    assert resolved.status(f"{azure}/library.py", "PipelineClient") == (
        ResolutionStatus.THIRD_PARTY
    )
    assert resolved.dependencies(f"{azure}/library.py") == []
    # It does define local, which works when run from the agents folder.
    assert resolved.dependencies(f"{azure}/script.py") == [f"{azure}/core.py"]


def test_missing_module_in_an_undeclared_root_is_unresolved(resolve):
    resolved = resolve(
        {
            "python/pkg/__init__.py": "",
            "python/pkg/a.py": "import pkg.generated\nfrom pkg.b import created_later",
            "python/pkg/b.py": "",
        }
    )

    # python/ is not inside a package, so imports can start from it.
    assert resolved.status("python/pkg/a.py", "pkg.generated") == (
        ResolutionStatus.UNRESOLVED
    )
    assert resolved.dependencies("python/pkg/a.py") == ["python/pkg/b.py"]


def test_package_can_import_from_itself(resolve):
    resolved = resolve(
        {
            "pkg/__init__.py": "from pkg import utils\nfrom pkg.core import run",
            "pkg/core.py": "def run(): ...",
            "pkg/utils.py": "",
        }
    )

    assert resolved.dependencies("pkg/__init__.py") == ["pkg/core.py", "pkg/utils.py"]


def test_missing_modules_in_the_repository_are_unresolved(resolve):
    resolved = resolve(
        {
            "pkg/__init__.py": "from . import generated",
            "pkg/a.py": (
                "import pkg.missing\nfrom .also_missing import x\nfrom ....far import y"
            ),
        }
    )

    for path, name in [
        ("pkg/__init__.py", "generated"),
        ("pkg/a.py", "pkg.missing"),
        ("pkg/a.py", "x"),
        ("pkg/a.py", "y"),
    ]:
        assert resolved.status(path, name) == ResolutionStatus.UNRESOLVED
    assert resolved.dependencies("pkg/a.py") == []


def test_relative_import_uses_the_folder_and_not_a_file_beside_it(resolve):
    resolved = resolve(
        {
            "pkg/tools.py": "def x(): ...",
            "pkg/tools/a.py": "from . import x",
            "pkg/tools/x.py": "",
        }
    )

    assert resolved.dependencies("pkg/tools/a.py") == ["pkg/tools/x.py"]


def test_unparsed_files_are_not_dependencies(resolve):
    resolved = resolve(
        {
            "main.py": "from broken import run\nfrom pkg import core",
            "broken.py": "print 'python 2'",
            "pkg/__init__.py": "print 'python 2'",
            "pkg/core.py": "",
        }
    )
    result = resolved.resolution("main.py", "run")

    assert result.status == ResolutionStatus.UNRESOLVED
    assert result.candidates == ["demo::broken.py"]
    assert resolved.dependencies("main.py") == ["pkg/core.py"]


def test_importing_a_whole_unparsed_file_is_unresolved(resolve):
    resolved = resolve(
        {"main.py": "import broken\nbroken.run()", "broken.py": "print 'python 2'"}
    )
    result = resolved.resolution("main.py", "broken")

    assert result.status == ResolutionStatus.UNRESOLVED
    assert result.candidates == ["demo::broken.py"]
    assert resolved.dependencies("main.py") == []


# Following names


def test_all_possible_definitions_are_kept(resolve):
    resolved = resolve(
        {
            "main.py": "from compat import cached, load",
            "compat.py": """\
                try:
                    from functools import cached
                except ImportError:
                    def cached(): ...
                if flag:
                    from windows import load
                else:
                    from linux import load
                """,
            "windows.py": "def load(): ...",
            "linux.py": "def load(): ...",
        }
    )

    assert resolved.dependencies("main.py") == ["compat.py", "linux.py", "windows.py"]


def test_library_passed_on_by_a_file_is_not_a_dependency(resolve):
    resolved = resolve(
        {
            "main.py": "from compat import json",
            "compat.py": """\
                try:
                    import simplejson as json
                except ImportError:
                    json = None
                """,
        }
    )

    assert resolved.status("main.py", "json") == ResolutionStatus.THIRD_PARTY
    assert resolved.dependencies("main.py") == []


def test_files_that_import_a_name_from_each_other(resolve):
    resolved = resolve(
        {
            "main.py": "from a import name",
            "a.py": "from b import name",
            "b.py": "from a import name",
        }
    )

    assert resolved.status("main.py", "name") == ResolutionStatus.UNRESOLVED


def test_star_imports(resolve):
    resolved = resolve(
        {
            "main.py": "from tools import *\nfrom listed import *\nrun()\n_private()",
            "tools.py": "from inner import *\ndef _private(): ...",
            "inner.py": "def run(): ...",
            "listed.py": "__all__ = ['other']\ndef run(): ...\ndef other(): ...",
        }
    )
    references = {r.name: r.targets for r in resolved.file("main.py").references}

    assert [target.path for target in references["run"]] == ["inner.py"]
    assert references["_private"] == []
    assert resolved.dependencies("main.py") == ["inner.py", "listed.py", "tools.py"]


def test_star_imports_that_include_each_other(resolve):
    resolved = resolve(
        {
            "main.py": "from a import *\nmissing()",
            "a.py": "from b import *",
            "b.py": "from a import *\nx = 1",
        }
    )

    assert resolved.dependencies("main.py") == ["a.py"]
    assert resolved.dependencies("a.py") == ["b.py"]


def test_names_created_at_runtime_belong_to_their_file(resolve):
    resolved = resolve(
        {
            "main.py": "from settings import DEBUG\nimport lazy\nlazy.anything()",
            "settings.py": "globals().update(DEBUG=True)",
            "lazy/__init__.py": "def __getattr__(name): ...",
        }
    )

    assert resolved.targets("main.py", "DEBUG") == [
        (TargetKind.UNKNOWN, "settings.py")
    ]
    assert resolved.dependencies("main.py") == ["lazy/__init__.py", "settings.py"]


def test_package_is_a_dependency_only_if_its_own_code_is_used(resolve):
    resolved = resolve(
        {
            "unused.py": "import pkg",
            "dunder.py": "import pkg\nprint(pkg.__name__, pkg.__path__)",
            "variable.py": "import pkg\nprint(pkg.__version__)",
            "pkg/__init__.py": "__version__ = '1'",
        }
    )

    assert resolved.dependencies("unused.py") == []
    assert resolved.dependencies("dunder.py") == []
    assert resolved.dependencies("variable.py") == ["pkg/__init__.py"]


def test_imports_that_share_a_first_name(resolve):
    resolved = resolve(
        {
            "main.py": """\
                import pkg.a
                import pkg.b as other
                import pkg.c
                def f():
                    pkg.a.run()
                def g():
                    other.run()
                """,
            "pkg/__init__.py": "",
            "pkg/a.py": "def run(): ...",
            "pkg/b.py": "def run(): ...",
            "pkg/c.py": "def run(): ...",
        }
    )
    f, g = resolved.file("main.py").components

    assert [t.path for r in f.references for t in r.targets] == ["pkg/a.py"]
    assert [t.path for r in g.references for t in r.targets] == ["pkg/b.py"]


def test_references_to_local_code_and_methods(resolve):
    resolved = resolve(
        {
            "main.py": """\
                from models import User
                LIMIT = 1
                def helper(): ...
                def f(json):
                    def nested(): ...
                    nested(), helper(), LIMIT, User.create(), User.create.name
                    User.unknown.create(), json.loads()
                """,
            "models.py": "class User:\n    def create(): ...",
        }
    )
    [f] = [c for c in resolved.file("main.py").components if c.name == "f"]

    assert {r.name: [(t.kind, t.name) for t in r.targets] for r in f.references} == {
        "nested": [(TargetKind.FUNCTION, "f.nested")],
        "helper": [(TargetKind.FUNCTION, "helper")],
        "LIMIT": [(TargetKind.VARIABLE, "LIMIT")],
        "User.create": [(TargetKind.METHOD, "User.create")],
        "User.create.name": [(TargetKind.METHOD, "User.create")],
        "User.unknown.create": [(TargetKind.CLASS, "User")],
    }


def test_overloads_refer_to_the_implementation(resolve):
    resolved = resolve(
        {
            "main.py": "from typed import f",
            "typed.py": """\
                @overload
                def f(x: int): ...
                @overload
                def f(x: str): ...
                def f(x): ...
                """,
        }
    )
    [target] = resolved.resolution("main.py", "f").targets

    assert target.component_id == "demo::typed.py::f"


# Dependencies


def test_dependencies_record_how_they_are_imported(resolve):
    resolved = resolve(
        {
            "main.py": """\
                from typing import TYPE_CHECKING
                if TYPE_CHECKING:
                    from types_only import A
                    from both import B
                from both import C
                class Holder:
                    from in_class import D
                    def method(self):
                        from lazy import E
                        from mixed import F
                if TYPE_CHECKING:
                    from mixed import G
                """,
            "mixed.py": "class F: ...\nclass G: ...",
            "types_only.py": "class A: ...",
            "both.py": "class B: ...\nclass C: ...",
            "in_class.py": "class D: ...",
            "lazy.py": "class E: ...",
        }
    )

    assert [
        (d.file_id, d.type_checking_only, d.in_function_only)
        for d in resolved.file("main.py").dependencies
    ] == [
        ("demo::both.py", False, False),
        ("demo::in_class.py", False, False),
        ("demo::lazy.py", False, True),
        # Nothing is imported from this file when main.py is loaded.
        ("demo::mixed.py", False, True),
        ("demo::types_only.py", True, False),
    ]


def test_all_dependencies_includes_indirect_ones_and_cycles(resolve):
    resolved = resolve(
        {
            "a.py": "import b",
            "b.py": "import c",
            "c.py": "import a",
            "unrelated.py": "import a",
        }
    )

    assert find_all_dependencies("demo::a.py", resolved.metadata) == [
        "demo::b.py",
        "demo::c.py",
    ]


# data/ is not in Git, so this repository may be missing.
@pytest.mark.skipif(not ITSDANGEROUS.is_dir(), reason="itsdangerous is not available")
def test_itsdangerous_matches_dependencies_checked_by_hand():
    resolved = Resolved(ITSDANGEROUS)
    package = {
        "__init__": ["encoding", "exc", "serializer", "signer", "timed", "url_safe"],
        "_json": [],
        "encoding": ["exc"],
        "exc": [],
        "serializer": ["encoding", "exc", "signer"],
        "signer": ["encoding", "exc"],
        "timed": ["encoding", "exc", "serializer", "signer"],
        "url_safe": ["_json", "encoding", "exc", "serializer", "timed"],
    }
    tests = {
        "__init__": ([], []),
        "test_encoding": (["encoding", "exc"], []),
        "test_serializer": (["exc", "serializer", "signer"], []),
        "test_signer": (["exc", "signer"], []),
        "test_timed": (
            ["exc", "signer", "timed"],
            ["test_serializer", "test_signer"],
        ),
        "test_url_safe": (["url_safe"], ["test_serializer", "test_timed"]),
    }
    source_folder = "src/itsdangerous"
    test_folder = "tests/test_itsdangerous"
    expected = {
        f"{source_folder}/{name}.py": [f"{source_folder}/{n}.py" for n in names]
        for name, names in package.items()
    }
    for name, (source_names, test_names) in tests.items():
        expected[f"{test_folder}/{name}.py"] = [
            *(f"{source_folder}/{n}.py" for n in source_names),
            *(f"{test_folder}/{n}.py" for n in test_names),
        ]
    expected["docs/conf.py"] = []

    assert {
        metadata.path: resolved.dependencies(metadata.path)
        for metadata in resolved.metadata.values()
    } == expected
