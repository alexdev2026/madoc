"""Versioned JSON files for preprocessor output.

The preprocessor writes two files; the orchestrator only ever reads the first:

    index.json       {"format": "madoc.repo_index", "version": 1, "repo_id": ...,
                      "files": [FileRecord...], "components": [ComponentRecord...]}
    references.json  {"format": "madoc.references", "version": 1, "repo_id": ...,
                      "references": {component_id: original docstring}}

Records are written with every ``FileRecord`` / ``ComponentRecord`` field, sorted
by id, so the files diff cleanly. ``metadata`` must be JSON-serialisable (writing
fails loudly otherwise). Loading is strict: an unknown record field is an error,
because anything extra belongs in ``metadata``. ``load(save(x))`` reproduces the
same records and the same ``content_hash()``.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from madoc.contracts.repo import ComponentRecord, FileRecord, PreprocessResult, RepoIndex

INDEX_FORMAT = "madoc.repo_index"
REFERENCES_FORMAT = "madoc.references"
VERSION = 1

_FILE_FIELDS = {f.name for f in dataclasses.fields(FileRecord)}
_COMPONENT_FIELDS = {f.name for f in dataclasses.fields(ComponentRecord)}
_TUPLE_FIELDS = {"internal_dependencies", "unresolved_imports", "bases", "calls"}


class IndexFormatError(ValueError):
    """An index or references file is not in the expected format."""


# --------------------------------------------------------------------------- write


def _record(obj: FileRecord | ComponentRecord) -> dict[str, Any]:
    d = dataclasses.asdict(obj)
    for k in _TUPLE_FIELDS & d.keys():
        d[k] = list(d[k])
    d["metadata"] = dict(obj.metadata)
    return d


def index_to_json(index: RepoIndex) -> str:
    payload = {
        "format": INDEX_FORMAT,
        "version": VERSION,
        "repo_id": index.repo_id,
        "files": [_record(index.files[k]) for k in sorted(index.files)],
        "components": [_record(index.components[k]) for k in sorted(index.components)],
    }
    return json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def references_to_json(repo_id: str, references: Mapping[str, str]) -> str:
    payload = {"format": REFERENCES_FORMAT, "version": VERSION, "repo_id": repo_id,
               "references": dict(sorted(references.items()))}
    return json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def save_index(index: RepoIndex, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(index_to_json(index), encoding="utf-8")
    return path


def save_references(repo_id: str, references: Mapping[str, str], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(references_to_json(repo_id, references), encoding="utf-8")
    return path


def save_preprocess_result(result: PreprocessResult, out_dir: str | Path) -> dict[str, Path]:
    """Write ``index.json`` and ``references.json`` into ``out_dir``."""
    out = Path(out_dir)
    return {
        "index": save_index(result.index, out / "index.json"),
        "references": save_references(result.index.repo_id, result.references, out / "references.json"),
    }


# --------------------------------------------------------------------------- read


def _header(data: Any, fmt: str, where: str) -> None:
    if not isinstance(data, dict):
        raise IndexFormatError(f"{where}: top level must be a JSON object")
    if data.get("format") != fmt:
        raise IndexFormatError(f"{where}: format is {data.get('format')!r}, expected {fmt!r}")
    if data.get("version") != VERSION:
        raise IndexFormatError(f"{where}: version {data.get('version')!r} is not supported (expected {VERSION})")
    if not isinstance(data.get("repo_id"), str):
        raise IndexFormatError(f"{where}: repo_id must be a string")


def _build(cls: type, fields: set[str], raw: Any, where: str) -> Any:
    if not isinstance(raw, dict):
        raise IndexFormatError(f"{where}: record must be an object")
    unknown = sorted(raw.keys() - fields)
    if unknown:
        raise IndexFormatError(f"{where}: unknown field(s) {unknown}; extra data belongs in 'metadata'")
    kw = {k: tuple(v) if k in _TUPLE_FIELDS and isinstance(v, list) else v for k, v in raw.items()}
    try:
        return cls(**kw)
    except TypeError as e:  # missing required field
        raise IndexFormatError(f"{where}: {e}") from e


def index_from_json(text: str, where: str = "index") -> RepoIndex:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise IndexFormatError(f"{where}: not valid JSON ({e})") from e
    _header(data, INDEX_FORMAT, where)
    files: dict[str, FileRecord] = {}
    for i, raw in enumerate(data.get("files", [])):
        rec = _build(FileRecord, _FILE_FIELDS, raw, f"{where}: files[{i}]")
        if rec.file_id in files:
            raise IndexFormatError(f"{where}: duplicate file_id {rec.file_id!r}")
        files[rec.file_id] = rec
    comps: dict[str, ComponentRecord] = {}
    for i, raw in enumerate(data.get("components", [])):
        rec = _build(ComponentRecord, _COMPONENT_FIELDS, raw, f"{where}: components[{i}]")
        if rec.component_id in comps:
            raise IndexFormatError(f"{where}: duplicate component_id {rec.component_id!r}")
        comps[rec.component_id] = rec
    return RepoIndex(repo_id=data["repo_id"], files=files, components=comps)


def references_from_json(text: str, where: str = "references") -> tuple[str, dict[str, str]]:
    """Returns (repo_id, {component_id: reference docstring})."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise IndexFormatError(f"{where}: not valid JSON ({e})") from e
    _header(data, REFERENCES_FORMAT, where)
    refs = data.get("references")
    if not isinstance(refs, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in refs.items()):
        raise IndexFormatError(f"{where}: 'references' must map component_id strings to strings")
    return data["repo_id"], dict(refs)


def load_index(path: str | Path) -> RepoIndex:
    return index_from_json(Path(path).read_text(encoding="utf-8"), where=str(path))


def load_references(path: str | Path) -> tuple[str, dict[str, str]]:
    return references_from_json(Path(path).read_text(encoding="utf-8"), where=str(path))
