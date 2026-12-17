"""Run the preprocessing steps on a whole repository or on a single file.

Files are cleaned and parsed, then their imports are resolved. The database in
storage/database.py holds the main copy of the results.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from preprocessing.cleaner import clean_source, encode_cleaned
from preprocessing.discovery import Repository, SourceFile
from preprocessing.import_resolver import find_all_dependencies, resolve_imports
from preprocessing.libraries import find_libraries
from preprocessing.metadata import FileMetadata
from preprocessing.parser import parse_file
from preprocessing.source import SourceError, read_source


@dataclass(frozen=True)
class ProcessedFile:
    cleaned: bytes
    encoding: str  # The encoding of both the original and cleaned files.
    metadata: FileMetadata

    @property
    def cleaned_text(self) -> str:
        return self.cleaned.decode(self.encoding)


@dataclass(frozen=True)
class ProcessedRepository:
    repository: Repository
    files: dict[str, ProcessedFile]  # By file ID.
    failures: dict[str, str]  # Reason for each failure, by file ID.
    warnings: list[str]  # Problems that can make import resolution less accurate.
    is_complete: bool = True  # False if this only has some of the files.

    def select(self, target: SourceFile) -> "ProcessedRepository":
        """Keep only a file and its direct and indirect dependencies.

        Failures are kept if they affect these files. That includes files that
        they import but that could not be processed.
        """
        if target.file_id not in self.files:
            file_ids = []
            related = {target.file_id}
        else:
            metadata = {key: file.metadata for key, file in self.files.items()}
            dependencies = find_all_dependencies(target.file_id, metadata)
            file_ids = [target.file_id, *dependencies]
            related = {
                candidate
                for file_id in file_ids
                for imported in metadata[file_id].imports
                if imported.resolution is not None
                for candidate in imported.resolution.candidates
            }
        return ProcessedRepository(
            repository=self.repository,
            files={file_id: self.files[file_id] for file_id in file_ids},
            failures={k: v for k, v in self.failures.items() if k in related},
            warnings=self.warnings,
            is_complete=False,
        )


def process_file(file: SourceFile) -> ProcessedFile:
    """Clean and parse one file, without resolving its imports."""
    source = read_source(file.path)
    cleaned = clean_source(source.text)
    return ProcessedFile(
        cleaned=encode_cleaned(cleaned, source),
        encoding=source.encoding,
        metadata=parse_file(file, source.text, cleaned),
    )


def process_repository(repository: Repository) -> ProcessedRepository:
    """Clean, parse and resolve every file, without saving anything.

    This is also the first step for a single file, because its imports can lead
    anywhere in the repository. Use `select` on the result to choose a file.
    One bad file does not stop the others.
    """
    files = {}
    failures = {}
    for file in repository.files:
        try:
            files[file.file_id] = process_file(file)
        except SourceError as error:
            failures[file.file_id] = str(error)

    libraries = find_libraries(repository)
    metadata = {file_id: file.metadata for file_id, file in files.items()}
    resolve_imports(repository, metadata, libraries)
    return ProcessedRepository(repository, files, failures, libraries.warnings)


def export_results(results: ProcessedRepository, output_dir: Path) -> None:
    """Write copies of the results that are easy for people to read.

    Cleaned files go in `output_dir/cleaned` and metadata in
    `output_dir/metadata`, with the same folders as the repository. Other code
    should use the database instead, because older copies can be left here.
    """
    for file in _files_with_ids(results.repository, results.failures):
        # Do not leave older results that look up to date.
        for path in _output_paths(file, output_dir):
            path.unlink(missing_ok=True)

    for file in _files_with_ids(results.repository, results.files):
        result = results.files[file.file_id]
        metadata = json.dumps(result.metadata.to_dict(), indent=2, ensure_ascii=False)
        # Strings in source code can contain characters UTF-8 cannot store.
        metadata_bytes = metadata.encode("utf-8", errors="backslashreplace")

        cleaned_path, metadata_path = _output_paths(file, output_dir)
        for path, data in [
            (cleaned_path, result.cleaned),
            (metadata_path, metadata_bytes),
        ]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def _files_with_ids(
    repository: Repository, file_ids: Iterable[str]
) -> list[SourceFile]:
    wanted = set(file_ids)
    return [file for file in repository.files if file.file_id in wanted]


def _output_paths(file: SourceFile, output_dir: Path) -> tuple[Path, Path]:
    return (
        output_dir / "cleaned" / file.relative_path,
        output_dir / "metadata" / f"{file.relative_path}.json",
    )
