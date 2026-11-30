"""Run the preprocessing steps on a whole repository or on a single file.

Only cleaning is included so far. Parsing, import resolution and storage will
be added here as they are built.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from preprocessing.cleaner import CleanedSource, clean_source, encode_cleaned
from preprocessing.discovery import SourceFile
from preprocessing.source import SourceError, read_source


@dataclass(frozen=True)
class CleaningReport:
    cleaned: dict[str, CleanedSource]  # By file ID.
    failures: dict[str, str]  # Reason for each failure, by file ID.


def clean_files(files: Iterable[SourceFile], output_dir: Path) -> CleaningReport:
    """Clean files into `output_dir`, keeping the repository's folder structure.

    One bad file does not stop the others. Pass `repository.files` to clean a
    whole repository, or only the files you need.
    """
    cleaned = {}
    failures = {}
    for file in files:
        output_path = output_dir / file.relative_path
        try:
            source = read_source(file.path)
            result = clean_source(source.text)
            data = encode_cleaned(result, source)
        except SourceError as error:
            failures[file.file_id] = str(error)
            # Do not leave an older cleaned copy that looks up to date.
            output_path.unlink(missing_ok=True)
            continue
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(data)
        cleaned[file.file_id] = result
    return CleaningReport(cleaned, failures)
