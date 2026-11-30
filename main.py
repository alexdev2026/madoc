import argparse
import sys

from config.paths import REPOSITORIES_DIR, cleaned_dir
from preprocessing.discovery import discover_repository
from preprocessing.pipeline import clean_files


def main() -> int:
    parser = argparse.ArgumentParser(prog="madoc")
    commands = parser.add_subparsers(dest="command", required=True)
    clean = commands.add_parser(
        "clean", help="remove docstrings and blank lines from Python files"
    )
    clean.add_argument("repository", help="name of a folder in data/repositories")
    clean.add_argument(
        "--file", help="clean only this file, given by its path in the repository"
    )
    args = parser.parse_args()

    try:
        repository = discover_repository(REPOSITORIES_DIR / args.repository)
        files = [repository.get_file(args.file)] if args.file else repository.files
    except (FileNotFoundError, NotADirectoryError) as error:
        parser.error(str(error))

    output_dir = cleaned_dir(repository.repository_id)
    report = clean_files(files, output_dir)

    docstrings = sum(len(result.docstrings) for result in report.cleaned.values())
    print(f"Cleaned {len(report.cleaned)} of {len(files)} files into {output_dir}")
    print(f"Removed {docstrings} docstrings")
    for file_id, reason in report.failures.items():
        print(f"Failed: {file_id}: {reason}", file=sys.stderr)
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
