"""Run the preprocessing steps on a whole repository or on a single file.

Cleaning and parsing are included so far. Import resolution and storage will be
added here as they are built.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from preprocessing.cleaner import clean_source, encode_cleaned
from preprocessing.discovery import SourceFile
from preprocessing.metadata import FileMetadata
from preprocessing.parser import parse_file
from preprocessing.source import SourceError, read_source


@dataclass(frozen=True)
class ProcessedFile:
    cleaned: bytes  # In the encoding of the original file.
    metadata: FileMetadata


@dataclass(frozen=True)
class ProcessingReport:
    processed: dict[str, FileMetadata]  # By file ID.
    failures: dict[str, str]  # Reason for each failure, by file ID.


def process_file(file: SourceFile) -> ProcessedFile:
    """Clean and parse one file without saving anything."""
    source = read_source(file.path)
    cleaned = clean_source(source.text)
    return ProcessedFile(
        cleaned=encode_cleaned(cleaned, source),
        metadata=parse_file(file, source.text, cleaned),
    )


def process_files(files: Iterable[SourceFile], output_dir: Path) -> ProcessingReport:
    """Process files and save the results, keeping their folder structure.

    Cleaned files go in `output_dir/cleaned` and metadata in
    `output_dir/metadata`. One bad file does not stop the others. Pass
    `repository.files` for a whole repository, or only the files you need.
    """
    processed = {}
    failures = {}
    for file in files:
        cleaned_path = output_dir / "cleaned" / file.relative_path
        metadata_path = output_dir / "metadata" / f"{file.relative_path}.json"
        try:
            result = process_file(file)
        except SourceError as error:
            failures[file.file_id] = str(error)
            # Do not leave older results that look up to date.
            cleaned_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            continue

        metadata = json.dumps(result.metadata.to_dict(), indent=2, ensure_ascii=False)
        for path, data in [
            (cleaned_path, result.cleaned),
            # Strings in source code can contain characters UTF-8 cannot store.
            (metadata_path, metadata.encode("utf-8", errors="backslashreplace")),
        ]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        processed[file.file_id] = result.metadata
    return ProcessingReport(processed, failures)
