import argparse
import sys

from config.paths import PROCESSED_DIR, REPOSITORIES_DIR
from preprocessing.discovery import discover_repository
from preprocessing.pipeline import process_files


def main() -> int:
    parser = argparse.ArgumentParser(prog="madoc")
    commands = parser.add_subparsers(dest="command", required=True)
    preprocess = commands.add_parser(
        "preprocess", help="clean Python files and extract their metadata"
    )
    preprocess.add_argument("repository", help="name of a folder in data/repositories")
    preprocess.add_argument(
        "--file", help="process only this file, given by its path in the repository"
    )
    args = parser.parse_args()

    try:
        repository = discover_repository(REPOSITORIES_DIR / args.repository)
        files = [repository.get_file(args.file)] if args.file else repository.files
    except (FileNotFoundError, NotADirectoryError) as error:
        parser.error(str(error))

    output_dir = PROCESSED_DIR / repository.repository_id
    report = process_files(files, output_dir)

    processed = report.processed.values()
    components = [item for file in processed for item in file.components]
    documented = sum(item.docstring is not None for item in components)
    imports = sum(len(file.imports) for file in processed)
    print(f"Processed {len(processed)} of {len(files)} files into {output_dir}")
    print(f"Found {len(components)} components ({documented} with docstrings)")
    print(f"Found {imports} imports")
    for file_id, reason in report.failures.items():
        print(f"Failed: {file_id}: {reason}", file=sys.stderr)
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
