"""Find the Python files in a repository and describe where they sit in it.

Nothing here reads file contents. Everything is derived from the folder
structure, which import resolution relies on. That step also needs the paths
of files that list libraries, and of code that may be a native module.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath

PROJECT_FILES = ("pyproject.toml", "setup.py", "setup.cfg")
SKIPPED_DIRECTORIES = {"__pycache__", "node_modules", "site-packages"}
BUILD_DIRECTORIES = {"build", "dist"}
TEST_DIRECTORIES = {"test", "tests"}
DOCS_DIRECTORIES = {"doc", "docs"}
SETUP_FILES = {"setup.py", "noxfile.py"}
DEPENDENCY_FILES = {*PROJECT_FILES, "Pipfile", "environment.yml", "environment.yaml"}
# Compiled modules, and the source code they are usually built from.
NATIVE_SUFFIXES = {".so", ".pyd", ".pyx", ".c", ".cc", ".cpp", ".cxx"}


class FileRole(StrEnum):
    SOURCE = "source"
    TEST = "test"
    DOCS = "docs"
    SETUP = "setup"


class RootKind(StrEnum):
    """Why a folder is treated as a place absolute imports can start from."""

    REPOSITORY = "repository"  # The repository folder itself.
    PROJECT = "project"  # Contains pyproject.toml, setup.py or setup.cfg.
    SRC = "src"  # The src/ folder of a project.
    TEST = "test"  # Added to the import path by pytest for a test file.
    PACKAGE_PARENT = "package_parent"  # Only inferred: holds a top-level package.


# Roots backed by the project layout. The other kinds are weaker evidence.
DECLARED_ROOTS = {RootKind.REPOSITORY, RootKind.PROJECT, RootKind.SRC}


@dataclass(frozen=True)
class SourceRoot:
    path: PurePosixPath  # Relative to the repository, "." for the repository.
    kinds: frozenset[RootKind]

    @property
    def is_declared(self) -> bool:
        return not DECLARED_ROOTS.isdisjoint(self.kinds)


@dataclass(frozen=True)
class SourceFile:
    file_id: str  # "<repository_id>::<relative path>"
    repository_id: str
    path: Path
    relative_path: PurePosixPath
    role: FileRole
    is_package: bool  # True for __init__.py.
    # The most likely import name and the root it starts from. A file can be
    # importable under other names too, which the resolver works out from the
    # repository's source roots. Both are None if no valid name exists, as for
    # "my-script.py".
    module_name: str | None
    source_root: PurePosixPath | None


@dataclass(frozen=True)
class Repository:
    repository_id: str
    root: Path
    files: tuple[SourceFile, ...]
    source_roots: tuple[SourceRoot, ...]
    # These paths are relative to the repository.
    dependency_files: tuple[PurePosixPath, ...]
    native_files: tuple[PurePosixPath, ...]

    def get_file(self, path: str | Path) -> SourceFile:
        """Look up a file by its absolute path or its path in the repository."""
        # An absolute path replaces self.root when joined to it.
        wanted = (self.root / path).resolve()
        for file in self.files:
            if file.path == wanted:
                return file
        raise FileNotFoundError(
            f"{path} is not a discovered Python file in {self.repository_id}"
        )


def discover_repository(root: str | Path) -> Repository:
    """Find every Python file and source root in a repository."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository folder not found: {root}")

    found = _walk(root)
    paths, projects = found.python_files, found.projects
    packages = {path.parent for path in paths if path.name == "__init__.py"}
    roles = {path: _role(path, projects) for path in paths}
    roots = _source_roots(paths, projects, packages, roles)

    files = []
    for path in paths:
        module_name, source_root = _module_name(path, roles[path], roots, packages)
        files.append(
            SourceFile(
                file_id=f"{root.name}::{path.as_posix()}",
                repository_id=root.name,
                path=root / path,
                relative_path=path,
                role=roles[path],
                is_package=path.name == "__init__.py",
                module_name=module_name,
                source_root=source_root,
            )
        )

    return Repository(
        repository_id=root.name,
        root=root,
        files=tuple(files),
        source_roots=tuple(
            SourceRoot(path, frozenset(kinds)) for path, kinds in sorted(roots.items())
        ),
        dependency_files=tuple(found.dependency_files),
        native_files=tuple(found.native_files),
    )


def module_name_from_root(
    path: PurePosixPath, root: PurePosixPath
) -> str | None:
    """Return the name that imports `path` from `root`, or None if there is none."""
    if not path.is_relative_to(root):
        return None
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


@dataclass(frozen=True)
class _FoundPaths:
    python_files: list[PurePosixPath]
    dependency_files: list[PurePosixPath]
    native_files: list[PurePosixPath]
    projects: set[PurePosixPath]  # Folders.


def _walk(root: Path) -> _FoundPaths:
    """Return the relevant paths, relative to the repository."""
    paths = []
    projects = set()
    for folder, folder_names, file_names in root.walk():
        relative = PurePosixPath(folder.relative_to(root).as_posix())
        is_project = any(name in file_names for name in PROJECT_FILES)
        if is_project:
            projects.add(relative)

        # Editing the list in place stops walk() from entering skipped folders.
        # Symlinks are left out so that no file is found twice or outside root.
        folder_names[:] = [
            name
            for name in folder_names
            if not (folder / name).is_symlink()
            and not _is_skipped(folder / name, is_project or folder == root)
        ]
        paths.extend(
            relative / name
            for name in file_names
            if not (folder / name).is_symlink()
        )

    paths.sort()
    return _FoundPaths(
        python_files=[path for path in paths if path.name.endswith(".py")],
        dependency_files=[path for path in paths if _lists_dependencies(path)],
        native_files=[path for path in paths if path.suffix in NATIVE_SUFFIXES],
        projects=projects,
    )


def _lists_dependencies(path: PurePosixPath) -> bool:
    if path.name in DEPENDENCY_FILES:
        return True
    # Such as requirements-dev.txt or requirements/dev.txt.
    return path.suffix == ".txt" and (
        "requirements" in path.name or path.parent.name == "requirements"
    )


def _is_skipped(folder: Path, in_project_folder: bool) -> bool:
    if folder.name.startswith(".") or folder.name.endswith(".egg-info"):
        return True
    if folder.name in SKIPPED_DIRECTORIES:
        return True
    # Detected by content because "env" is also a common package name.
    if (folder / "pyvenv.cfg").is_file():
        return True
    # "build" and "dist" can be real packages, so only skip build output.
    return (
        folder.name in BUILD_DIRECTORIES
        and in_project_folder
        and not (folder / "__init__.py").is_file()
    )


def _role(path: PurePosixPath, projects: set[PurePosixPath]) -> FileRole:
    folders = path.parts[:-1]
    if (
        not TEST_DIRECTORIES.isdisjoint(folders)
        or path.name == "conftest.py"
        or path.name.startswith("test_")
        or path.name.endswith("_test.py")
    ):
        return FileRole.TEST

    # Below the top of a project, a "docs" folder may be a normal package.
    for folder in path.parents:
        if folder.name in DOCS_DIRECTORIES and (
            folder.parent in projects or folder.parent == PurePosixPath(".")
        ):
            return FileRole.DOCS

    if path.name in SETUP_FILES and (
        path.parent in projects or path.parent == PurePosixPath(".")
    ):
        return FileRole.SETUP
    return FileRole.SOURCE


def _source_roots(
    paths: list[PurePosixPath],
    projects: set[PurePosixPath],
    packages: set[PurePosixPath],
    roles: dict[PurePosixPath, FileRole],
) -> dict[PurePosixPath, set[RootKind]]:
    repository = PurePosixPath(".")
    roots = {repository: {RootKind.REPOSITORY}}

    for project in projects:
        roots.setdefault(project, set()).add(RootKind.PROJECT)

    folders = {folder for path in paths for folder in path.parents}
    for project in projects | {repository}:
        src = project / "src"
        # With an __init__.py, src is itself a package rather than a root.
        if src in folders and src not in packages:
            roots.setdefault(src, set()).add(RootKind.SRC)

    for path in paths:
        parent = _package_parent(path, packages)
        if roles[path] == FileRole.TEST:
            roots.setdefault(parent, set()).add(RootKind.TEST)
        elif parent != path.parent:
            roots.setdefault(parent, set()).add(RootKind.PACKAGE_PARENT)
    return roots


def _package_parent(
    path: PurePosixPath, packages: set[PurePosixPath]
) -> PurePosixPath:
    """Return the closest folder above `path` without an __init__.py.

    This is also the folder pytest adds to the import path for a test file.
    """
    folder = path.parent
    while folder in packages and folder != PurePosixPath("."):
        folder = folder.parent
    return folder


def _module_name(
    path: PurePosixPath,
    role: FileRole,
    roots: dict[PurePosixPath, set[RootKind]],
    packages: set[PurePosixPath],
) -> tuple[str | None, PurePosixPath | None]:
    # path.parents runs from the closest folder up to the repository.
    candidates = [
        folder
        for folder in path.parents
        if not DECLARED_ROOTS.isdisjoint(roots.get(folder, set()))
    ]
    package_parent = _package_parent(path, packages)
    if role == FileRole.TEST:
        candidates.insert(0, package_parent)
    else:
        candidates.append(package_parent)

    for root in candidates:
        name = module_name_from_root(path, root)
        if name is not None:
            return name, root
    return None, None
