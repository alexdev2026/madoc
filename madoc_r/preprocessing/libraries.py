"""Find the libraries and native modules a repository says it uses.

Only the repository's own files are read, such as requirements.txt. Library
code is never opened, and setup.py is parsed but never run.
"""

import ast
import configparser
import re
import sys
import tomllib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from preprocessing.discovery import Repository
from preprocessing.scopes import dotted_name
from preprocessing.source import SourceError, parse_source, read_source

# Python loads these before any repository code, so a repository file with the
# same name is never imported instead. This is a fixed list because
# sys.builtin_module_names differs between computers.
PRELOADED_MODULES = frozenset(
    """
    abc atexit builtins codecs encodings errno faulthandler gc genericpath io
    itertools marshal ntpath os posixpath site stat sys time zipimport
    """.split()
)
# Older repositories can still import modules that Python has since removed.
REMOVED_MODULES = frozenset(
    """
    aifc asynchat asyncore audioop binhex cgi cgitb chunk crypt distutils
    formatter imghdr imp lib2to3 mailcap msilib nis nntplib ossaudiodev parser
    pipes smtpd sndhdr spwd sunau symbol telnetlib uu xdrlib
    """.split()
)
STANDARD_LIBRARY = sys.stdlib_module_names | PRELOADED_MODULES | REMOVED_MODULES

# Libraries whose import name is different from the name used to install them.
IMPORT_NAMES = {
    "attrs": ("attr", "attrs"),
    "beautifulsoup4": ("bs4",),
    "discord_py": ("discord",),
    "dnspython": ("dns",),
    "faiss_cpu": ("faiss",),
    "faiss_gpu": ("faiss",),
    "gitpython": ("git",),
    "matplotlib": ("matplotlib", "mpl_toolkits"),
    "opencv_contrib_python": ("cv2",),
    "opencv_python": ("cv2",),
    "opencv_python_headless": ("cv2",),
    "pillow": ("pil",),
    "protobuf": ("google",),
    "psycopg2_binary": ("psycopg2",),
    "pycryptodome": ("crypto",),
    "pygithub": ("github",),
    "pyjwt": ("jwt",),
    "pymupdf": ("fitz", "pymupdf"),
    "pyopenssl": ("openssl",),
    "pyserial": ("serial",),
    "python_docx": ("docx",),
    "python_pptx": ("pptx",),
    "python_telegram_bot": ("telegram",),
    "pyyaml": ("yaml",),
    "pyzmq": ("zmq",),
    "scikit_image": ("skimage",),
    "scikit_learn": ("sklearn",),
    "setuptools": ("setuptools", "pkg_resources"),
    "websocket_client": ("websocket",),
}

# A requirement starts with a name, followed by a version, extra or marker.
REQUIREMENT = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?=$|[\s\[<>=!~;@,(#])")
EGG_NAME = re.compile(r"#egg=([A-Za-z0-9._-]+)")
CONDA_DEPENDENCY = re.compile(r"\s*-\s+([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?=$|[<>=!~#\s])")
SETUP_REQUIREMENTS = ("install_requires", "setup_requires", "tests_require")


@dataclass
class Libraries:
    # The file that lists each library, by lowercase import name.
    declared: dict[str, PurePosixPath] = field(default_factory=dict)
    # Full names of modules built from other languages, such as "pkg._speedups".
    extension_modules: set[str] = field(default_factory=set)
    # Files that could not be read. Libraries listed in them are not known.
    warnings: list[str] = field(default_factory=list)

    def declared_in(self, module: str) -> PurePosixPath | None:
        """Return the file that lists the library `module` belongs to."""
        return self.declared.get(module.partition(".")[0].lower())


@dataclass
class _Declarations:
    projects: set[str] = field(default_factory=set)
    requirements: list[str] = field(default_factory=list)
    extension_modules: set[str] = field(default_factory=set)


def find_libraries(repository: Repository) -> Libraries:
    """Read every file in the repository that declares dependencies."""
    libraries = Libraries()
    projects: set[str] = set()
    requirements: list[tuple[str, PurePosixPath]] = []

    for path in repository.dependency_files:
        try:
            found = _read_declarations(repository.root / path)
        except (SourceError, OSError, ValueError, configparser.Error) as error:
            libraries.warnings.append(f"cannot read {path}: {error}")
            continue
        projects.update(found.projects)
        requirements.extend((name, path) for name in found.requirements)
        libraries.extension_modules.update(found.extension_modules)

    for name, path in requirements:
        # In a repository with several projects, one can depend on another.
        # That does not make it a third-party library.
        if name not in projects:
            for module in _import_names(name):
                libraries.declared.setdefault(module, path)
    return libraries


def _import_names(name: str) -> Iterable[str]:
    if name in IMPORT_NAMES:
        return IMPORT_NAMES[name]
    # For example, python-dotenv is imported as dotenv.
    return (name, name.removeprefix("python_"))


def _normalize(name: str) -> str:
    """Return the same name for "My.Package" and "my-package"."""
    return re.sub(r"[-_.]+", "_", name).lower()


def _read_declarations(path: Path) -> _Declarations:
    match path.name:
        case "pyproject.toml":
            return _read_pyproject(_read_toml(path))
        case "Pipfile":
            data = _read_toml(path)
            names = [*_table(data, "packages"), *_table(data, "dev-packages")]
            return _Declarations(requirements=[_normalize(name) for name in names])
        case "setup.cfg":
            return _read_setup_cfg(path)
        case "setup.py":
            return _read_setup_py(path)
        case "environment.yml" | "environment.yaml":
            lines = _read_text(path).splitlines()
            matches = [CONDA_DEPENDENCY.match(line) for line in lines]
            names = [match[1] for match in matches if match]
            return _Declarations(
                requirements=[
                    _normalize(name) for name in names if name not in ("pip", "python")
                ]
            )
        case _:
            return _Declarations(
                requirements=list(_requirement_names(_read_text(path).splitlines()))
            )


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def _read_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(_read_text(path))


def _requirement_names(lines: Iterable[Any]) -> Iterator[str]:
    """Return the library name in each requirement, such as "requests>=2"."""
    for line in lines:
        # Dependency groups can also contain tables that include other groups.
        if not isinstance(line, str) or line.lstrip().startswith("#"):
            continue
        if match := EGG_NAME.search(line):
            yield _normalize(match[1])
        elif match := REQUIREMENT.match(line):
            yield _normalize(match[1])


def _table(data: Any, *keys: str) -> dict[str, Any]:
    """Return a nested table, or an empty one if it is missing."""
    for key in keys:
        data = data.get(key) if isinstance(data, dict) else None
    return data if isinstance(data, dict) else {}


def _list(data: Any) -> list[Any]:
    return data if isinstance(data, list) else []


def _read_pyproject(data: dict[str, Any]) -> _Declarations:
    project = _table(data, "project")
    poetry = _table(data, "tool", "poetry")

    lines = [
        *_list(project.get("dependencies")),
        *_list(_table(data, "build-system").get("requires")),
        *_list(_table(data, "tool", "uv").get("dev-dependencies")),
    ]
    for groups in (
        _table(project, "optional-dependencies"),
        _table(data, "dependency-groups"),
        _table(data, "tool", "pdm", "dev-dependencies"),
    ):
        for group in groups.values():
            lines.extend(_list(group))

    # Poetry uses tables, with the library names as keys.
    poetry_names = [
        *_table(poetry, "dependencies"),
        *_table(poetry, "dev-dependencies"),
    ]
    for group in _table(poetry, "group"):
        poetry_names.extend(_table(poetry, "group", group, "dependencies"))

    extensions = [
        item.get("name")
        for item in _list(_table(data, "tool", "setuptools").get("ext-modules"))
        if isinstance(item, dict)
    ]
    extensions.append(_table(data, "tool", "maturin").get("module-name"))

    return _Declarations(
        projects={
            _normalize(name)
            for name in (project.get("name"), poetry.get("name"))
            if isinstance(name, str)
        },
        requirements=[
            *_requirement_names(lines),
            *(_normalize(name) for name in poetry_names if name != "python"),
        ],
        extension_modules={name for name in extensions if isinstance(name, str)},
    )


def _read_setup_cfg(path: Path) -> _Declarations:
    config = configparser.ConfigParser(interpolation=None)
    config.read_string(_read_text(path))

    values = [
        config.get("options", option, fallback="") for option in SETUP_REQUIREMENTS
    ]
    if config.has_section("options.extras_require"):
        values.extend(value for _, value in config.items("options.extras_require"))
    lines = [line for value in values for line in re.split(r"[\n;]", value)]

    name = config.get("metadata", "name", fallback=None)
    return _Declarations(
        projects={_normalize(name)} if name else set(),
        requirements=list(_requirement_names(lines)),
    )


def _read_setup_py(path: Path) -> _Declarations:
    tree = parse_source(read_source(path).text)
    found = _Declarations()
    variables = {
        target.id: node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = (dotted_name(node.func) or "").rpartition(".")[2]
        arguments = {keyword.arg: keyword.value for keyword in node.keywords}
        if function == "setup":
            found.projects.update(
                _normalize(name) for name in _strings(arguments.get("name"), variables)
            )
            for option in (*SETUP_REQUIREMENTS, "extras_require"):
                lines = _strings(arguments.get(option), variables)
                found.requirements.extend(_requirement_names(lines))
        elif function.endswith("Extension"):  # Extension, Pybind11Extension, ...
            name = arguments.get("name", node.args[0] if node.args else None)
            found.extension_modules.update(_strings(name, variables))
    return found


def _strings(node: ast.expr | None, variables: dict[str, ast.expr]) -> list[str]:
    """Return the strings in a value, including one stored in a variable."""
    if isinstance(node, ast.Name):
        name, node = node.id, variables.get(node.id)
        # Use each variable only once, in case it refers to itself.
        variables = {key: value for key, value in variables.items() if key != name}
    match node:
        case ast.Constant(value=str(text)):
            return [text]
        case ast.List(elts=items) | ast.Tuple(elts=items):
            pass
        case ast.Dict(values=items):  # extras_require={"dev": [...]}
            pass
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            items = [left, right]
        case _:
            return []
    return [text for item in items for text in _strings(item, variables)]
