"""Work out which files in the repository each import refers to.

Modules are found by their full path from a folder that imports can start from,
never by matching the end of a path. Names are then followed to the file that
defines them, through any files that only pass them on.

No code is run, and only files in the repository are used.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import PurePosixPath

from preprocessing.discovery import (
    FileRole,
    Repository,
    RootKind,
    SourceFile,
    module_name_from_root,
)
from preprocessing.libraries import (
    PRELOADED_MODULES,
    STANDARD_LIBRARY,
    Libraries,
)
from preprocessing.metadata import (
    ClassComponent,
    Component,
    Dependency,
    FileMetadata,
    FunctionComponent,
    Import,
    Reference,
    Resolution,
    ResolutionStatus,
    Target,
    TargetKind,
)

REPOSITORY_FOLDER = PurePosixPath(".")

# If a name could refer to several things, use the first of these that applies.
STATUS_ORDER = [
    ResolutionStatus.INTERNAL,
    ResolutionStatus.AMBIGUOUS,
    ResolutionStatus.NATIVE,
    ResolutionStatus.UNRESOLVED,
    ResolutionStatus.THIRD_PARTY,
    ResolutionStatus.STANDARD_LIBRARY,
]


def resolve_imports(
    repository: Repository,
    metadata: Mapping[str, FileMetadata],
    libraries: Libraries,
) -> None:
    """Add resolutions, reference targets and dependencies to the metadata.

    `metadata` must hold every file in the repository that could be parsed, by
    file ID, because an import can lead to any of them.
    """
    resolver = _ImportResolver(repository, metadata, libraries)
    for file in repository.files:
        if file.file_id in metadata:
            resolver.resolve_file(file)


def find_all_dependencies(
    file_id: str, metadata: Mapping[str, FileMetadata]
) -> list[str]:
    """Return the IDs of a file's direct and indirect dependencies."""
    found: set[str] = set()
    pending = [file_id]
    while pending:
        for dependency in metadata[pending.pop()].dependencies:
            if dependency.file_id not in found:
                found.add(dependency.file_id)
                pending.append(dependency.file_id)
    return sorted(found - {file_id})


@dataclass(frozen=True)
class _Module:
    # The path without ".py" or "__init__.py", such as "src/pkg/utils".
    location: PurePosixPath
    file: SourceFile | None  # None for a folder without an __init__.py.
    is_package: bool

    @property
    def path(self) -> PurePosixPath:
        return self.file.relative_path if self.file else self.location

    @property
    def label(self) -> str:
        return self.file.file_id if self.file else str(self.location)


@dataclass(frozen=True)
class _Found:
    """One thing an import or name could refer to.

    If it is in the repository, either `module` or `target` is set.
    """

    status: ResolutionStatus
    reason: str
    module: _Module | None = None
    target: Target | None = None
    candidates: tuple[str, ...] = ()
    reexported_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class _SearchStep:
    """Folders to look in. If more than one has a match, it is ambiguous."""

    folders: tuple[PurePosixPath, ...]
    reason: str
    # Whether Python would look here before looking for installed libraries.
    before_libraries: bool = False
    # Weak evidence, so a match must also define every name that is used.
    is_weak: bool = False


class _ImportResolver:
    def __init__(
        self,
        repository: Repository,
        metadata: Mapping[str, FileMetadata],
        libraries: Libraries,
    ) -> None:
        self.repository = repository
        self.metadata = metadata
        self.libraries = libraries
        self.files = {file.relative_path: file for file in repository.files}
        self.folders = {folder for path in self.files for folder in path.parents}
        self.roots = {root.path: root for root in repository.source_roots}
        self.package_folders = self._find_package_folders()
        # "pkg/fast.cpython-314-darwin.so" is the module "pkg/fast".
        self.native_locations = {
            path.with_name(path.name.partition(".")[0])
            for path in repository.native_files
            if path.name.partition(".")[0]
        }

        # The contents of each file by scope and name, for quick lookups.
        self.imports: dict[tuple[str, str | None, str], list[Import]] = defaultdict(
            list
        )
        self.components: dict[tuple[str, str | None, str], list[Component]] = (
            defaultdict(list)
        )
        for file_id, item in metadata.items():
            for imported in item.imports:
                if imported.local_name is not None:
                    key = (file_id, imported.scope_id, imported.local_name)
                    self.imports[key].append(imported)
            for component in item.components:
                key = (file_id, component.parent_id, component.name)
                self.components[key].append(component)
        self.variables = {
            (file_id, variable.name)
            for file_id, item in metadata.items()
            for variable in item.variables
        }
        self.star_imports = {
            file_id: [i for i in item.imports if i.name == "*"]
            for file_id, item in metadata.items()
        }

        self.search_steps: dict[str, list[_SearchStep]] = {}
        # Modules already found, by the id() of the import. This is safe
        # because the metadata keeps every import alive.
        self.located: dict[int, _Found] = {}

    def resolve_file(self, file: SourceFile) -> None:
        metadata = self.metadata[file.file_id]
        used_by: dict[str, list[Import]] = defaultdict(list)

        for imported in metadata.imports:
            found = self._resolve_import(file, imported)
            imported.resolution = _combine(found)
            if imported.name == "*":
                found = self._star_contents(found)
            for file_id in _files_used(found):
                used_by[file_id].append(imported)

        for reference in metadata.all_references():
            targets = []
            for found, imported in self._resolve_reference(file, reference):
                targets.extend(_targets([found]))
                if imported is not None:
                    for file_id in _files_used([found]):
                        used_by[file_id].append(imported)
            reference.targets = _unique(targets)

        used_by.pop(file.file_id, None)
        metadata.dependencies = [
            self._create_dependency(file, file_id, imports)
            for file_id, imports in sorted(used_by.items())
        ]

    def _create_dependency(
        self, file: SourceFile, dependency_id: str, imports: list[Import]
    ) -> Dependency:
        runtime = [item for item in imports if not item.type_checking_only]
        return Dependency(
            file_id=dependency_id,
            type_checking_only=not runtime,
            in_function_only=bool(runtime)
            and all(self._is_in_function(file.file_id, item) for item in runtime),
        )

    # Imports and references

    def _resolve_import(
        self,
        file: SourceFile,
        imported: Import,
        visited: frozenset[tuple[PurePosixPath, str]] = frozenset(),
    ) -> list[_Found]:
        """Return what an import refers to: a module, or the name from it."""
        located = self._locate(file, imported)
        if located.module is None or imported.name in (None, "*"):
            return [located]
        return [
            replace(found, reason=located.reason)
            if found.status == ResolutionStatus.INTERNAL
            else found
            for found in self._look_up(located.module, imported.name, visited)
        ]

    def _resolve_local_name(
        self,
        file: SourceFile,
        imported: Import,
        visited: frozenset[tuple[PurePosixPath, str]] = frozenset(),
    ) -> list[_Found]:
        """Return what the name defined by an import refers to.

        This only differs from the import for `import a.b`, which defines `a`.
        """
        found = self._resolve_import(file, imported, visited)
        if imported.name is None and imported.alias is None:
            parents_above = imported.module.count(".")
            module = found[0].module
            if parents_above and module is not None:
                top = self._module_at(module.location.parents[parents_above - 1])
                return [replace(found[0], module=top)]
        return found

    def _resolve_reference(
        self, file: SourceFile, reference: Reference
    ) -> list[tuple[_Found, Import | None]]:
        """Return what a reference refers to, with the import it relies on."""
        first, *rest = reference.name.split(".")
        results: list[tuple[_Found, Import | None]] = []

        imports = self.imports.get((file.file_id, reference.scope_id, first), [])
        for imported, module_length in _closest_imports(imports, reference.name):
            if module_length:
                found = self._resolve_import(file, imported)
                names = reference.name.split(".")[module_length:]
            else:
                found = self._resolve_local_name(file, imported)
                names = rest
            results.extend((item, imported) for item in self._follow(found, names))

        defined = [
            self._component_found(file, component)
            for component in self._definitions(
                file.file_id, reference.scope_id, first
            )
        ]
        if not results and not defined and reference.scope_id is None:
            if (file.file_id, first) in self.variables:
                defined = [_internal_name(file, first, TargetKind.VARIABLE)]
            else:
                for star, found in self._look_up_star(file, first, frozenset()):
                    results.extend((item, star) for item in self._follow(found, rest))
        results.extend((item, None) for item in self._follow(defined, rest))
        return results

    def _follow(self, found: Iterable[_Found], names: list[str]) -> list[_Found]:
        """Follow attributes, such as "utils.clean" from the package "pkg"."""
        if not names:
            return list(found)
        results = []
        for item in found:
            if item.module is not None:
                # Every module has names such as __name__ and __file__.
                if _is_dunder(names[0]) and not self._defines(item.module, names[0]):
                    results.append(item)
                    continue
                members = [
                    replace(
                        member,
                        reexported_by=(*item.reexported_by, *member.reexported_by),
                    )
                    for member in self._look_up(item.module, names[0], frozenset())
                ]
                results.extend(self._follow(members, names[1:]))
                continue

            methods = []
            if item.target is not None and item.target.kind == TargetKind.CLASS:
                file = self.files[PurePosixPath(item.target.path)]
                methods = [
                    replace(
                        self._component_found(file, component),
                        reexported_by=item.reexported_by,
                    )
                    for component in self._definitions(
                        file.file_id, item.target.component_id, names[0]
                    )
                ]
            # Otherwise the attribute is not known, but its owner still is.
            results.extend(self._follow(methods, names[1:]) if methods else [item])
        return results

    # Names inside modules

    def _look_up(
        self,
        module: _Module,
        name: str,
        visited: frozenset[tuple[PurePosixPath, str]],
    ) -> list[_Found]:
        """Return what `name` refers to in a module, following its imports.

        Like Python, look for a name in the module and then for a submodule.
        `visited` stops files that import a name from each other from looping.
        """
        key = (module.path, name)
        metadata = self._metadata_of(module)
        if metadata is not None and key not in visited:
            found = self._look_up_definition(module.file, name, visited | {key})
            if found:
                return found

        if module.is_package:
            location = module.location / name
            submodule = self._module_at(location)
            if submodule is not None:
                return [self._module_found(submodule, "submodule")]
            if self._is_native(location):
                return [_native(location)]

        if key in visited:
            return []
        if module.file is None:
            return [_unresolved(f"{name} was not found in {module.location}/")]
        if metadata is None:
            return [
                _unresolved(f"{module.path} could not be parsed", module.file.file_id)
            ]
        if (module.file.file_id, None, name) in self.imports:
            return [_unresolved(f"{name} was not found where {module.path} imports it")]
        return [_internal_name(module.file, name, TargetKind.UNKNOWN)]

    def _look_up_definition(
        self,
        file: SourceFile,
        name: str,
        visited: frozenset[tuple[PurePosixPath, str]],
    ) -> list[_Found]:
        """Return what `name` refers to in a file, leaving out submodules."""
        found = [
            _reexport(item, file)
            for imported in self.imports.get((file.file_id, None, name), [])
            for item in self._resolve_local_name(file, imported, visited)
        ]
        # There can be both, such as an import with a fallback definition.
        found.extend(
            self._component_found(file, component)
            for component in self._definitions(file.file_id, None, name)
        )
        if found:
            return found
        if (file.file_id, name) in self.variables:
            return [_internal_name(file, name, TargetKind.VARIABLE)]
        return [
            _reexport(item, file)
            for _, items in self._look_up_star(file, name, visited)
            for item in items
        ]

    def _look_up_star(
        self,
        file: SourceFile,
        name: str,
        visited: frozenset[tuple[PurePosixPath, str]],
    ) -> list[tuple[Import, list[_Found]]]:
        """Return the star import that provides `name`, and what it refers to."""
        # Later imports replace names from earlier ones.
        for star in reversed(self.star_imports[file.file_id]):
            module = self._locate(file, star).module
            if module is not None and name in self._exports(module):
                found = self._look_up(module, name, visited)
                if found:
                    return [(star, found)]
        return []

    def _exports(
        self, module: _Module, visited: frozenset[PurePosixPath] = frozenset()
    ) -> set[str]:
        """Return the names `from module import *` provides."""
        metadata = self._metadata_of(module)
        if metadata is None or module.path in visited:
            return set()
        listed = set(metadata.exports or [])
        if metadata.exports is not None and metadata.exports_complete:
            return listed

        # Without __all__, every name without a leading underscore is included.
        names = {i.local_name for i in metadata.imports if i.scope_id is None}
        names.update(c.name for c in metadata.components if c.parent_id is None)
        names.update(variable.name for variable in metadata.variables)
        for star in self.star_imports[metadata.file_id]:
            source = self._locate(module.file, star).module
            if source is not None:
                names.update(self._exports(source, visited | {module.path}))
        return listed | {n for n in names if n is not None and not n.startswith("_")}

    def _star_contents(self, found: list[_Found]) -> list[_Found]:
        """Replace packages with the things a star import takes from them."""
        results = []
        for item in found:
            if item.module is not None and item.module.is_package:
                for name in sorted(self._exports(item.module)):
                    results.extend(self._look_up(item.module, name, frozenset()))
            else:
                results.append(item)
        return results

    def _defines(
        self,
        module: _Module,
        name: str,
        visited: frozenset[PurePosixPath] = frozenset(),
    ) -> bool:
        """Check whether a module has, or could have, a name."""
        if module.is_package:
            location = module.location / name
            if self._module_at(location) is not None or self._is_native(location):
                return True
        if module.file is None:
            return False
        if self._metadata_of(module) is None:
            return True  # It could not be parsed, so it may define anything.

        file_id = module.file.file_id
        if (
            (file_id, None, name) in self.imports
            or (file_id, None, name) in self.components
            or (file_id, name) in self.variables
            or (file_id, None, "__getattr__") in self.components
        ):
            return True
        for star in self.star_imports[file_id]:
            source = self._locate(module.file, star).module
            if source is None:
                return True  # The name may come from a library.
            if source.path not in visited and self._defines(
                source, name, visited | {module.path}
            ):
                return True
        return False

    def _definitions(
        self, file_id: str, scope_id: str | None, name: str
    ) -> list[Component]:
        """Return the components with a name, without stubs if possible."""
        components = self.components.get((file_id, scope_id, name), [])
        implementations = [
            component
            for component in components
            if not (isinstance(component, FunctionComponent) and component.is_overload)
        ]
        return implementations or components

    def _component_found(self, file: SourceFile, component: Component) -> _Found:
        target = Target(
            kind=TargetKind(component.kind.value),
            path=file.relative_path.as_posix(),
            file_id=file.file_id,
            component_id=component.component_id,
            name=component.qualified_name,
            reexported_by=[],
        )
        return _Found(ResolutionStatus.INTERNAL, "defined in the file", target=target)

    # Finding modules

    def _locate(self, file: SourceFile, imported: Import) -> _Found:
        """Find the module in `import module` or `from module import name`."""
        key = id(imported)
        if key not in self.located:
            if imported.level:
                self.located[key] = self._locate_relative(file, imported)
            else:
                self.located[key] = self._locate_absolute(file, imported)
        return self.located[key]

    def _locate_relative(self, file: SourceFile, imported: Import) -> _Found:
        folder = file.relative_path.parent
        for _ in range(imported.level - 1):
            if folder == REPOSITORY_FOLDER:
                return _unresolved("the import goes above the repository folder")
            folder = folder.parent

        if not imported.module:
            return self._module_found(self._package_at(folder), "relative import")
        location = folder.joinpath(*imported.module.split("."))
        module = self._module_at(location)
        if module is not None:
            return self._module_found(module, "relative import")
        if self._is_native(location):
            return _native(location)
        return _unresolved(f"{location} was not found")

    def _locate_absolute(self, file: SourceFile, imported: Import) -> _Found:
        parts = imported.module.split(".")
        if parts[0] in PRELOADED_MODULES:
            return _standard_library("always loaded before repository files")

        library = self._find_library(parts[0])
        steps = [
            step
            for step in self._search_steps(file)
            if library is None or step.before_libraries
        ]
        matches = [
            (step, self._find_modules(file, step, parts, library is not None))
            for step in steps
        ]

        # Prefer a module that has the names this file uses from it. Like
        # Python, only use a folder without an __init__.py as a last resort.
        wanted = self._wanted_names(file, imported)
        for has_file in (True, False):
            for step, modules in matches:
                fitting = [
                    module
                    for module in modules
                    if (module.file is not None) == has_file
                    and (wanted or not step.is_weak)
                    and all(self._defines(module, name) for name in wanted)
                ]
                if fitting:
                    return self._choose(fitting, step)

        # The names may be created at runtime. That is not enough evidence to
        # choose a file over a library, or to use a weak match.
        if library is None:
            for step, modules in matches:
                modules = [module for module in modules if module.file is not None]
                if modules and not step.is_weak:
                    return self._choose(modules, step)

        if library is not None and library.status == ResolutionStatus.STANDARD_LIBRARY:
            return library
        if imported.module in self.libraries.extension_modules or any(
            self._is_native(folder.joinpath(*parts))
            for step in self._search_steps(file)
            if not step.is_weak
            for folder in step.folders
        ):
            return _native(imported.module)
        if library is not None:
            return library
        if len(parts) > 1 and any(
            module.file is not None
            for step in steps
            if not step.is_weak
            for module in self._find_modules(file, step, parts[:1], False)
        ):
            return _unresolved(
                f"{parts[0]} is in the repository, but {imported.module} is not"
            )
        if not wanted:
            weak = {module.label for _, modules in matches for module in modules}
            if weak:
                return _unresolved("the evidence is too weak", *sorted(weak))
        return _Found(
            ResolutionStatus.THIRD_PARTY, "not in the repository or standard library"
        )

    def _find_library(self, name: str) -> _Found | None:
        if name in STANDARD_LIBRARY:
            return _standard_library("standard library module")
        declared_in = self.libraries.declared_in(name)
        if declared_in is not None:
            return _Found(ResolutionStatus.THIRD_PARTY, f"listed in {declared_in}")
        return None

    def _find_modules(
        self,
        file: SourceFile,
        step: _SearchStep,
        parts: list[str],
        is_library: bool,
    ) -> list[_Module]:
        modules: dict[PurePosixPath, _Module] = {}
        for folder in step.folders:
            module = self._module_at(folder.joinpath(*parts))
            if module is None:
                continue
            # A file such as celery.py that imports celery means the library.
            # A package can import from itself, though.
            if module.file == file and not module.is_package:
                continue
            # Python prefers a library to a folder without an __init__.py.
            top = self._module_at(folder / parts[0])
            if is_library and (top is None or top.file is None):
                continue
            modules[module.path] = module
        return list(modules.values())

    def _search_steps(self, file: SourceFile) -> list[_SearchStep]:
        """Return where to look for a file's absolute imports, in order."""
        if file.file_id not in self.search_steps:
            self.search_steps[file.file_id] = self._create_search_steps(file)
        return self.search_steps[file.file_id]

    def _create_search_steps(self, file: SourceFile) -> list[_SearchStep]:
        steps: list[_SearchStep] = []
        used: set[PurePosixPath] = set()

        def add(folders: Iterable[PurePosixPath], reason: str, **options: bool) -> None:
            new = tuple(folder for folder in folders if folder not in used)
            used.update(new)
            if new:
                steps.append(_SearchStep(new, reason, **options))

        folder = file.relative_path.parent
        is_script = folder not in self.package_folders
        is_test = file.role == FileRole.TEST
        if is_script:
            # Python looks in the folder of the script it runs first.
            add([folder], "in the same folder", before_libraries=True)

        ancestors = list(file.relative_path.parents)  # Closest first.
        for ancestor in ancestors:
            root = self.roots.get(ancestor)
            kinds = root.kinds if root else frozenset()
            if RootKind.TEST in kinds and is_test:
                reason = f"from the test folder {ancestor}"
                add([ancestor], reason, before_libraries=True)
            elif root and root.is_declared:
                # Code in src/ is normally installed, so libraries come first.
                add(
                    [ancestor],
                    f"from the source root {ancestor}",
                    before_libraries=not kinds.isdisjoint(
                        {RootKind.REPOSITORY, RootKind.PROJECT}
                    ),
                )
            src = self.roots.get(ancestor / "src")
            if src and RootKind.SRC in src.kinds:
                add([src.path], f"from the source root {src.path}")

        for ancestor in ancestors:
            root = self.roots.get(ancestor)
            if root and RootKind.PACKAGE_PARENT in root.kinds:
                add(
                    [ancestor],
                    f"from {ancestor}, which contains a package",
                    is_weak=self._is_inside_package(ancestor),
                )

        add(
            (root.path for root in self.roots.values() if root.is_declared),
            "from another source root in the repository",
        )
        add(
            (
                root.path
                for root in self.roots.values()
                if RootKind.PACKAGE_PARENT in root.kinds
                or (is_test and RootKind.TEST in root.kinds)
            ),
            "from another folder that contains a package or tests",
            is_weak=True,
        )
        if not is_script:
            # This only works if the file is run as a script.
            add([folder], "in the same folder, if run as a script", is_weak=True)
        return steps

    def _is_inside_package(self, folder: PurePosixPath) -> bool:
        """Check whether a folder is part of a package above it.

        If so, it is usually a package without an __init__.py, and not a place
        that imports start from. Everything below src/ is part of a package.
        """
        for parent in folder.parents:
            root = self.roots.get(parent)
            if root and root.is_declared:
                return RootKind.SRC in root.kinds
            if parent / "__init__.py" in self.files:
                return True
        return False

    def _find_package_folders(self) -> set[PurePosixPath]:
        """Return the folders whose files are imported, rather than run."""
        folders = {
            path.parent for path in self.files if path.name == "__init__.py"
        }
        for path, file in self.files.items():
            metadata = self.metadata.get(file.file_id)
            # Relative imports do not work in scripts.
            if metadata and any(imported.level for imported in metadata.imports):
                folders.add(path.parent)
            if any(
                RootKind.SRC in self.roots[folder].kinds
                for folder in path.parent.parents
                if folder in self.roots
            ):
                folders.add(path.parent)
        return folders

    def _wanted_names(self, file: SourceFile, imported: Import) -> set[str]:
        """Return the names a file uses directly from an imported module."""
        if imported.name == "*":
            return set()
        if imported.name is not None:
            return {imported.name}
        prefix = f"{imported.alias or imported.module}."
        names = {
            reference.name.removeprefix(prefix).partition(".")[0]
            for reference in self.metadata[file.file_id].all_references()
            if reference.scope_id == imported.scope_id
            and reference.name.startswith(prefix)
        }
        return {name for name in names if not _is_dunder(name)}

    def _module_at(self, location: PurePosixPath) -> _Module | None:
        """Return the module at a path, choosing the same one Python would."""
        package = self._package_at(location)
        if package is not None and package.file is not None:
            return package
        if location.name:
            file = self.files.get(location.with_name(f"{location.name}.py"))
            if file is not None:
                return _Module(location, file, is_package=False)
        return package

    def _package_at(self, folder: PurePosixPath) -> _Module | None:
        file = self.files.get(folder / "__init__.py")
        if file is None and folder not in self.folders:
            return None
        return _Module(folder, file, is_package=True)

    def _choose(self, modules: list[_Module], step: _SearchStep) -> _Found:
        if len(modules) == 1:
            return self._module_found(modules[0], step.reason)
        return _Found(
            ResolutionStatus.AMBIGUOUS,
            "several files match equally well",
            candidates=tuple(sorted(module.label for module in modules)),
        )

    def _module_found(self, module: _Module, reason: str) -> _Found:
        # A package is still useful without its __init__.py, because it can
        # contain other modules.
        if not module.is_package and self._metadata_of(module) is None:
            return _unresolved(f"{module.path} could not be parsed", module.label)
        return _Found(ResolutionStatus.INTERNAL, reason, module=module)

    def _metadata_of(self, module: _Module) -> FileMetadata | None:
        return self.metadata.get(module.file.file_id) if module.file else None

    def _is_native(self, location: PurePosixPath) -> bool:
        """Check for compiled code, its source, or a declared extension."""
        return location in self.native_locations or any(
            module_name_from_root(location, root) in self.libraries.extension_modules
            for root in self.roots
        )

    def _is_in_function(self, file_id: str, imported: Import) -> bool:
        scope_id = imported.scope_id
        parents = {
            component.component_id: component
            for component in self.metadata[file_id].components
        }
        while scope_id is not None:
            component = parents[scope_id]
            if not isinstance(component, ClassComponent):
                return True
            scope_id = component.parent_id
        return False


def _closest_imports(imports: list[Import], name: str) -> list[tuple[Import, int]]:
    """Choose the imports that a name such as "a.b.c" relies on.

    `import a.b` and `import a.x` both define `a`, but "a.b.c" only relies on
    the first. Return each import with the number of parts of the name its
    module covers, or 0 to start from the name that the import defines.
    """
    others = []
    covering = []
    partial = []
    for imported in imports:
        if imported.name is not None or imported.alias is not None:
            others.append((imported, 0))
        elif f"{name}.".startswith(f"{imported.module}."):
            covering.append((imported, imported.module.count(".") + 1))
        else:
            partial.append((imported, 0))
    longest = max((length for _, length in covering), default=0)
    closest = [item for item in covering if item[1] == longest]
    return others + (closest or partial)


def _internal_name(file: SourceFile, name: str, kind: TargetKind) -> _Found:
    target = Target(
        kind=kind,
        path=file.relative_path.as_posix(),
        file_id=file.file_id,
        component_id=None,
        name=name,
        reexported_by=[],
    )
    return _Found(ResolutionStatus.INTERNAL, "defined in the file", target=target)


def _standard_library(reason: str) -> _Found:
    return _Found(ResolutionStatus.STANDARD_LIBRARY, reason)


def _native(module: PurePosixPath | str) -> _Found:
    return _Found(
        ResolutionStatus.NATIVE, f"{module} is written in another language"
    )


def _unresolved(reason: str, *candidates: str) -> _Found:
    return _Found(ResolutionStatus.UNRESOLVED, reason, candidates=candidates)


def _reexport(found: _Found, file: SourceFile) -> _Found:
    return replace(found, reexported_by=(file.file_id, *found.reexported_by))


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _targets(found: Iterable[_Found]) -> list[Target]:
    targets = []
    for item in found:
        if item.target is not None:
            targets.append(
                replace(item.target, reexported_by=list(item.reexported_by))
            )
        elif item.module is not None:
            module = item.module
            kind = TargetKind.PACKAGE if module.is_package else TargetKind.MODULE
            targets.append(
                Target(
                    kind=kind,
                    path=str(module.path),
                    file_id=module.file.file_id if module.file else None,
                    component_id=None,
                    name=None,
                    reexported_by=list(item.reexported_by),
                )
            )
    return _unique(targets)


def _unique(targets: Iterable[Target]) -> list[Target]:
    unique: list[Target] = []
    for target in targets:
        if target not in unique:
            unique.append(target)
    return unique


def _files_used(found: Iterable[_Found]) -> set[str]:
    """Return the files that these make the importing file depend on.

    Importing a package does not count as using its __init__.py. Only using
    something defined there does.
    """
    return {
        target.file_id
        for target in _targets(found)
        if target.file_id is not None and target.kind != TargetKind.PACKAGE
    }


def _combine(found: list[_Found]) -> Resolution:
    """Combine everything an import could refer to into one result."""
    if not found:
        found = [_unresolved("the files only import this name from each other")]
    best = min(found, key=lambda item: STATUS_ORDER.index(item.status))
    candidates = {candidate for item in found for candidate in item.candidates}
    return Resolution(
        status=best.status,
        reason=best.reason,
        targets=_targets(found),
        candidates=sorted(candidates),
    )
