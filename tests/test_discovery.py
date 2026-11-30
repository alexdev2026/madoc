from pathlib import Path, PurePosixPath

import pytest

from preprocessing.discovery import FileRole, RootKind, discover_repository


@pytest.fixture
def make_repository(tmp_path):
    def make(*paths: str):
        root = tmp_path / "demo"
        for path in paths:
            file = root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        return discover_repository(root)

    return make


def names(repository):
    return {str(file.relative_path): file.module_name for file in repository.files}


def kinds(repository):
    return {str(root.path): root.kinds for root in repository.source_roots}


def test_only_python_files_are_found_in_a_stable_order(make_repository):
    repository = make_repository("b.py", "a.py", "README.md", "pkg/native.pyx")

    assert [file.file_id for file in repository.files] == ["demo::a.py", "demo::b.py"]


def test_generated_and_environment_folders_are_skipped(make_repository):
    repository = make_repository(
        "pyproject.toml",
        "app.py",
        ".hidden/a.py",
        "__pycache__/a.py",
        "node_modules/a.py",
        "demo.egg-info/a.py",
        "my_env/pyvenv.cfg",
        "my_env/lib/a.py",
        "build/lib/a.py",
        "dist/a.py",
    )

    assert list(names(repository)) == ["app.py"]


def test_packages_named_like_generated_folders_are_kept(make_repository):
    repository = make_repository("pkg/env/a.py", "pkg/build/a.py", "build/__init__.py")

    assert set(names(repository)) == {
        "pkg/env/a.py",
        "pkg/build/a.py",
        "build/__init__.py",
    }


def test_symlinks_are_skipped(make_repository, tmp_path):
    make_repository("pkg/a.py")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").touch()
    (tmp_path / "demo/linked").symlink_to(outside, target_is_directory=True)
    (tmp_path / "demo/linked.py").symlink_to(outside / "secret.py")

    assert list(names(discover_repository(tmp_path / "demo"))) == ["pkg/a.py"]


def test_src_layout(make_repository):
    repository = make_repository(
        "pyproject.toml", "src/pkg/__init__.py", "src/pkg/sub/mod.py"
    )

    assert names(repository) == {
        "src/pkg/__init__.py": "pkg",
        "src/pkg/sub/mod.py": "pkg.sub.mod",
    }
    assert kinds(repository)["src"] == {RootKind.SRC, RootKind.PACKAGE_PARENT}


def test_src_is_not_a_declared_root_when_it_is_a_package(make_repository):
    repository = make_repository("src/__init__.py", "src/mod.py")

    assert names(repository)["src/mod.py"] == "src.mod"
    assert "src" not in kinds(repository)


def test_namespace_package_keeps_its_full_name(make_repository):
    repository = make_repository("company/pkg/__init__.py", "company/pkg/mod.py")
    roots = {str(root.path): root for root in repository.source_roots}

    assert names(repository)["company/pkg/mod.py"] == "company.pkg.mod"
    assert roots["."].is_declared
    assert not roots["company"].is_declared


def test_monorepo_projects_are_separate_roots(make_repository):
    repository = make_repository(
        "packages/core/pyproject.toml",
        "packages/core/src/core/utils.py",
        "packages/cli/setup.py",
        "packages/cli/cli/utils.py",
    )

    assert names(repository)["packages/core/src/core/utils.py"] == "core.utils"
    assert names(repository)["packages/cli/cli/utils.py"] == "cli.utils"


def test_test_files_use_the_root_pytest_would_add(make_repository):
    repository = make_repository(
        "tests/suite/__init__.py", "tests/suite/test_a.py", "tests/helpers.py"
    )

    assert names(repository)["tests/suite/test_a.py"] == "suite.test_a"
    assert names(repository)["tests/helpers.py"] == "helpers"
    assert RootKind.TEST in kinds(repository)["tests"]


def test_names_that_cannot_be_imported(make_repository):
    repository = make_repository(
        "__init__.py", "my-script.py", "my-demo/pkg/__init__.py", "my-demo/pkg/a.py"
    )

    assert names(repository) == {
        "__init__.py": None,
        "my-script.py": None,
        # Not importable from the repository, but is from my-demo/.
        "my-demo/pkg/__init__.py": "pkg",
        "my-demo/pkg/a.py": "pkg.a",
    }


@pytest.mark.parametrize(
    ("path", "role"),
    [
        ("pkg/core.py", FileRole.SOURCE),
        ("pkg/docs/render.py", FileRole.SOURCE),
        ("pkg/setup.py.py", FileRole.SOURCE),
        ("tests/helpers.py", FileRole.TEST),
        ("pkg/test_core.py", FileRole.TEST),
        ("pkg/core_test.py", FileRole.TEST),
        ("conftest.py", FileRole.TEST),
        ("docs/conf.py", FileRole.DOCS),
        ("docs/extensions/links.py", FileRole.DOCS),
        ("setup.py", FileRole.SETUP),
    ],
)
def test_roles(make_repository, path, role):
    assert make_repository(path).get_file(path).role == role


def test_get_file_accepts_relative_and_absolute_paths(make_repository):
    repository = make_repository("pkg/a.py")
    file = repository.files[0]

    assert repository.get_file("pkg/a.py") is file
    assert repository.get_file(Path("pkg/../pkg/a.py")) is file
    assert repository.get_file(file.path) is file
    assert file.relative_path == PurePosixPath("pkg/a.py")
    with pytest.raises(FileNotFoundError, match="missing.py"):
        repository.get_file("missing.py")


def test_finds_dependency_files_and_native_code(make_repository):
    repository = make_repository(
        "pyproject.toml",
        "requirements.txt",
        "docs/requirements-docs.txt",
        "requirements/dev.txt",
        "notes.txt",
        "pkg/fast.pyx",
        "pkg/slow.cpython-314-darwin.so",
        "pkg/data.json",
        "node_modules/a.c",
    )

    assert [str(path) for path in repository.dependency_files] == [
        "docs/requirements-docs.txt",
        "pyproject.toml",
        "requirements/dev.txt",
        "requirements.txt",
    ]
    assert [str(path) for path in repository.native_files] == [
        "pkg/fast.pyx",
        "pkg/slow.cpython-314-darwin.so",
    ]


def test_missing_repository_is_an_error(tmp_path):
    with pytest.raises(NotADirectoryError):
        discover_repository(tmp_path / "missing")
