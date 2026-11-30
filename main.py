import argparse
import json
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

from config.paths import DATABASE_PATH, PROCESSED_DIR, REPOSITORIES_DIR
from graph.dependency_graph import (
    DependencyGraph,
    GraphError,
    load_file_graph,
    load_repository_graph,
)
from preprocessing.discovery import discover_repository
from preprocessing.metadata import ResolutionStatus
from preprocessing.pipeline import (
    ProcessedRepository,
    export_results,
    process_repository,
)
from storage.database import Database, DatabaseError, RecordNotFoundError


def main() -> int:
    parser = argparse.ArgumentParser(prog="madoc")
    commands = parser.add_subparsers(dest="command", required=True)

    preprocess = commands.add_parser(
        "preprocess",
        help="clean Python files, extract their metadata and resolve their imports",
    )
    preprocess.add_argument("repository", help="name of a folder in data/repositories")
    preprocess.add_argument(
        "--file",
        help=(
            "save only this file and the files it depends on, "
            "given by its path in the repository"
        ),
    )

    dag = commands.add_parser(
        "dag", help="show the order to process files in, after preprocessing"
    )
    dag.add_argument("repository", help="name of a preprocessed repository")
    scope = dag.add_mutually_exclusive_group()
    scope.add_argument(
        "--file", help="document only this file, given by its path in the repository"
    )
    scope.add_argument(
        "--all-roles",
        action="store_true",
        help="also document tests, documentation and setup files",
    )

    args = parser.parse_args()
    if args.command == "preprocess":
        return _preprocess(parser, args)
    return _dag(args)


def _preprocess(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    try:
        repository = discover_repository(REPOSITORIES_DIR / args.repository)
        target = repository.get_file(args.file) if args.file else None
    except (FileNotFoundError, NotADirectoryError) as error:
        parser.error(str(error))

    results = process_repository(repository)
    if target is not None:
        results = results.select(target)
    try:
        with Database(DATABASE_PATH) as database:
            database.save(results)
    except DatabaseError as error:
        print(f"Nothing was saved: {error}", file=sys.stderr)
        return 1
    output_dir = PROCESSED_DIR / repository.repository_id
    export_results(results, output_dir)

    print(f"Saved {len(results.files)} files to {DATABASE_PATH}")
    print(f"Wrote copies to {output_dir}")
    if target is not None:
        for file_id in results.files:
            print(f"  {file_id}")
    _print_results(results)
    return 1 if results.failures else 0


def _print_results(results: ProcessedRepository) -> None:
    files = [file.metadata for file in results.files.values()]
    components = [component for file in files for component in file.components]
    documented = sum(component.docstring is not None for component in components)
    dependencies = sum(len(file.dependencies) for file in files)
    print(f"Found {len(components)} components ({documented} with docstrings)")
    print(f"Found {dependencies} dependencies between files")

    statuses: Counter[ResolutionStatus] = Counter()
    problems = []
    for file in files:
        for imported in file.imports:
            resolution = imported.resolution
            if resolution is None:
                continue
            statuses[resolution.status] += 1
            if resolution.status in (
                ResolutionStatus.AMBIGUOUS,
                ResolutionStatus.UNRESOLVED,
            ):
                line = imported.lines.original_start
                problems.append(
                    f"{resolution.status.capitalize()} import: "
                    f"{file.file_id}:{line}: {resolution.reason}"
                )

    counts = [f"{statuses[s]} {s.replace('_', ' ')}" for s in ResolutionStatus]
    print(f"Found {statuses.total()} imports: {', '.join(counts)}")
    for problem in problems:
        print(problem)
    for warning in results.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    for file_id, reason in results.failures.items():
        print(f"Failed: {file_id}: {reason}", file=sys.stderr)


def _dag(args: argparse.Namespace) -> int:
    output_dir = PROCESSED_DIR / args.repository / "dag"
    try:
        with Database(DATABASE_PATH) as database:
            if args.file:
                # This also removes a "./" at the start of the path.
                path = PurePosixPath(args.file)
                graph = load_file_graph(database, f"{args.repository}::{path}")
                output_path = output_dir / "files" / f"{path}.json"
            else:
                graph = load_repository_graph(
                    database, args.repository, all_roles=args.all_roles
                )
                name = "all_roles.json" if args.all_roles else "repository.json"
                output_path = output_dir / name
    except (DatabaseError, GraphError) as error:
        print(f"Cannot build the graph: {error}", file=sys.stderr)
        return 1
    except RecordNotFoundError as error:
        print(
            f"Cannot build the graph: {error}. Preprocess the repository first, "
            "and check that this file did not fail.",
            file=sys.stderr,
        )
        return 1

    _write_graph(graph, output_path)
    _print_graph(graph)
    print(f"Wrote a copy to {output_path}")
    return 0


def _write_graph(graph: DependencyGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph.to_dict(), indent=2) + "\n", encoding="utf-8")


def _print_graph(graph: DependencyGraph) -> None:
    files = sum(len(group.file_ids) for group in graph.groups)
    levels = Counter(group.level for group in graph.groups)
    print(
        f"{files} files: {len(graph.target_ids)} to document, "
        f"{files - len(graph.target_ids)} only needed as dependencies"
    )
    print(
        f"{len(graph.groups)} groups in {len(levels)} levels, "
        f"with up to {max(levels.values(), default=0)} groups in one level"
    )
    for group in graph.groups:
        if len(group.file_ids) > 1:
            print(f"Processed together because of a cycle: {', '.join(group.file_ids)}")
    print(f"{len(graph.ignored)} dependencies ignored to avoid cycles")
    for item in graph.ignored:
        kind = item.kind.replace("_", " ")
        print(f"  {item.file_id} -> {item.depends_on} ({kind})")


if __name__ == "__main__":
    sys.exit(main())
