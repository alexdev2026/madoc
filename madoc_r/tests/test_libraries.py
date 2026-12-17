from textwrap import dedent

import pytest

from preprocessing.discovery import discover_repository
from preprocessing.libraries import find_libraries


@pytest.fixture
def libraries_in(tmp_path):
    def find(files: dict[str, str]):
        for name, text in files.items():
            path = tmp_path / "demo" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(dedent(text))
        return find_libraries(discover_repository(tmp_path / "demo"))

    return find


def test_requirements(libraries_in):
    libraries = libraries_in(
        {
            "requirements.txt": """\
                # comment
                requests>=2.0  # why
                Flask[async]==3.0; python_version > "3.8"
                my.dotted-name
                git+https://example.com/repo.git#egg=from_git
                git+https://example.com/no-name.git
                named @ https://example.com/named.zip
                -r other.txt
                --index-url https://example.com
                ./local/path
                local/path

                plain
                """
        }
    )

    assert set(libraries.declared) == {
        "requests",
        "flask",
        "my_dotted_name",
        "from_git",
        "named",
        "plain",
    }
    assert str(libraries.declared_in("Flask.views")) == "requirements.txt"
    assert libraries.declared_in("other") is None


def test_import_names_that_differ_from_install_names(libraries_in):
    libraries = libraries_in(
        {"requirements.txt": "PyYAML\npython-dotenv\nPillow\nscikit-learn\n"}
    )

    for module in ("yaml", "dotenv", "PIL.Image", "sklearn"):
        assert libraries.declared_in(module)


def test_pyproject(libraries_in):
    libraries = libraries_in(
        {
            "pyproject.toml": """\
                [project]
                name = "My-Project"
                dependencies = ["a>1", "my_project[extra]"]
                [project.optional-dependencies]
                extra = ["b"]
                [dependency-groups]
                dev = ["c", {include-group = "docs"}]
                docs = ["d"]
                [build-system]
                requires = ["e"]
                [tool.poetry.dependencies]
                python = "^3.10"
                f = "^1"
                [tool.poetry.group.dev.dependencies]
                g = "^1"
                [tool.uv]
                dev-dependencies = ["h"]
                [tool.maturin]
                module-name = "my_project._rust"
                [[tool.setuptools.ext-modules]]
                name = "my_project._c"
                """
        }
    )

    assert set(libraries.declared) == set("abcdefgh")
    assert libraries.extension_modules == {"my_project._rust", "my_project._c"}


def test_setup_files(libraries_in):
    libraries = libraries_in(
        {
            "setup.cfg": """\
                [metadata]
                name = own-project
                [options]
                install_requires =
                    a>=1
                    b
                [options.extras_require]
                dev = c; d
                """,
            "setup.py": """\
                raise RuntimeError("setup.py must not be run")
                REQUIRED = ["e", "own-project"]
                LOOP = [LOOP]
                setuptools.setup(
                    install_requires=REQUIRED + ["f"],
                    tests_require=LOOP,
                    extras_require={"dev": ["g"]},
                    ext_modules=[
                        Extension("pkg._one", ["one.c"]),
                        Pybind11Extension(name="pkg._two"),
                    ],
                )
                """,
        }
    )

    assert set(libraries.declared) == {"a", "b", "c", "d", "e", "f", "g"}
    assert libraries.extension_modules == {"pkg._one", "pkg._two"}


def test_pipfile_and_conda(libraries_in):
    libraries = libraries_in(
        {
            "Pipfile": """\
                [packages]
                a = "*"
                [dev-packages]
                b = "*"
                """,
            "environment.yml": """\
                name: demo
                dependencies:
                  - python=3.11
                  - c=1.0
                  - pip:
                    - d>=2
                """,
        }
    )

    assert set(libraries.declared) == {"a", "b", "c", "d"}


def test_projects_in_the_same_repository_are_not_libraries(libraries_in):
    libraries = libraries_in(
        {
            "core/pyproject.toml": '[project]\nname = "demo-core"\n',
            "cli/pyproject.toml": (
                '[project]\nname = "cli"\ndependencies = ["demo-core", "click"]\n'
            ),
        }
    )

    assert set(libraries.declared) == {"click"}


def test_unreadable_files_are_reported(libraries_in):
    libraries = libraries_in(
        {
            "pyproject.toml": "not valid",
            "setup.py": "print 'python 2'",
            "setup.cfg": "no section = 1",
            "requirements.txt": "requests",
        }
    )

    assert set(libraries.declared) == {"requests"}
    assert [warning.split(":")[0] for warning in libraries.warnings] == [
        "cannot read pyproject.toml",
        "cannot read setup.cfg",
        "cannot read setup.py",
    ]
