import argparse
import sys
from collections import Counter

from config.paths import DATABASE_PATH, PROCESSED_DIR, REPOSITORIES_DIR
from preprocessing.discovery import discover_repository
from preprocessing.metadata import ResolutionStatus
from preprocessing.pipeline import (
    ProcessedRepository,
    export_results,
    process_repository,
)
from storage.database import Database, DatabaseError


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
    args = parser.parse_args()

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
    _print_summary(results)
    return 1 if results.failures else 0


def _print_summary(results: ProcessedRepository) -> None:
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


if __name__ == "__main__":
    sys.exit(main())
