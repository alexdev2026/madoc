"""Build orchestrator indexes (index.json + references.json) from the teammates'
database, so a run uses exactly their files, IDs, cleaned source and lines.

    python -m madoc_agents.team_index --team-repo MADoc --database work/team.db \\
        --out work/data/itsdangerous --repository itsdangerous --include 'src/*'
    python -m madoc_agents.team_index --team-repo MADoc --database work/team.db \\
        --out work/data/sample --sample          # their 300-component sample, one index per repository

Targets (``eligible``): every component of the included files (``--include`` /
``--files``), or the sample's components (``--sample``). The index holds the
target files plus everything they depend on, directly or indirectly.

Per target, ``metadata["reads_files"]`` lists the files whose worker records
their writer reads: the files the component (and anything nested in it) refers
to, computed with their own ``agents.context.referenced_components``. With
``context_owner = "agent"`` the orchestrator then explains exactly those files
and their dependencies, as their fixed-order run does (``needed_files``).

``@overload`` stubs are left out (their worker skips them; they are not
documented). Original docstrings go to references.json only.
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from madoc.contracts.repo import ComponentRecord, FileRecord, PreprocessResult, RepoIndex
from madoc.interop.index_check import check_index
from madoc.interop.index_files import save_preprocess_result


def build_index(db: Any, repository: str, targets: Iterable[str]) -> PreprocessResult:
    """Index of ``repository`` for the given target component IDs (all in that repository)."""
    from agents.context import referenced_components  # theirs; needs their repo on sys.path

    targets = sorted(set(targets))
    target_files = sorted({t.rpartition("::")[0] for t in targets})
    known = set(db.get_file_ids(repository)) if hasattr(db, "get_file_ids") else None

    reads: dict[str, tuple[str, ...]] = {}
    metadata_cache: dict[str, Any] = {}

    def meta(file_id: str) -> Any:
        if file_id not in metadata_cache:
            metadata_cache[file_id] = db.get_metadata(file_id)
        return metadata_cache[file_id]

    for cid in targets:
        m = meta(cid.rpartition("::")[0])
        own = [c.component_id for c in m.components
               if c.component_id == cid or c.component_id.startswith(cid + ".")]
        if cid not in own:
            raise KeyError(f"{cid} is not a component of {m.file_id}")
        refs = referenced_components(m, own, include_module=False)
        reads[cid] = tuple(sorted(f for f in refs if known is None or f in known))

    files: set[str] = set()
    stack = sorted(set(target_files) | {f for r in reads.values() for f in r})
    while stack:
        f = stack.pop()
        if f in files:
            continue
        files.add(f)
        stack.extend(d.file_id for d in db.get_dependencies(f) if known is None or d.file_id in known)

    file_records: dict[str, FileRecord] = {}
    comps: dict[str, ComponentRecord] = {}
    references: dict[str, str] = {}
    for fid in sorted(files):
        m = meta(fid)
        deps = sorted({d.file_id for d in m.dependencies if d.file_id in files and d.file_id != fid})
        file_records[fid] = FileRecord(file_id=fid, path=m.path, module=m.module_name or _module(m.path),
                                       source=db.get_cleaned_source(fid), internal_dependencies=tuple(deps))
        for c in m.components:
            if getattr(c, "is_overload", False):
                continue
            comps[c.component_id] = _component(c, fid, c.component_id in reads, reads.get(c.component_id))
            if c.docstring is not None and c.component_id in reads:
                references[c.component_id] = c.docstring
    # Resolve bases/calls only to components that ended up in the index.
    for cid, rec in list(comps.items()):
        comps[cid] = dataclasses.replace(
            rec, bases=tuple(b for b in rec.bases if b in comps and comps[b].kind == "class"),
            calls=tuple(x for x in rec.calls if x in comps and x != cid))
    index = RepoIndex(repo_id=repository, files=file_records, components=comps)
    return PreprocessResult(index=index, references=references)


def _component(c: Any, file_id: str, eligible: bool, reads: Sequence[str] | None) -> ComponentRecord:
    kind = str(c.kind)
    is_async = bool(getattr(c, "is_async", False))
    if kind == "method":
        kind = "async_method" if is_async else "method"
    elif kind == "function":
        kind = "async_function" if is_async else "function"
    calls, bases = [], []
    base_names = [b.name for b in getattr(c, "bases", []) if b.name]
    for ref in c.references:
        for t in ref.targets:
            if t.component_id is None:
                continue
            if ref.is_call:
                calls.append(t.component_id)
            if str(t.kind) == "class" and ref.name in base_names:
                bases.append((base_names.index(ref.name), t.component_id))
    metadata: dict[str, Any] = {}
    if reads is not None:
        metadata["reads_files"] = list(reads)
    return ComponentRecord(
        component_id=c.component_id, file_id=file_id, qualname=c.component_id.rsplit("::", 1)[1], kind=kind,
        start_line=c.lines.cleaned_start, end_line=c.lines.cleaned_end, eligible=eligible,
        has_reference=c.docstring is not None, parent_id=c.parent_id,
        bases=tuple(dict.fromkeys(b for _, b in sorted(bases))),  # declaration order
        calls=tuple(sorted(set(calls))), metadata=metadata)


def _module(path: str) -> str:
    return path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def select_components(db: Any, repository: str, include: Sequence[str], files: Sequence[str]) -> list[str]:
    """Every non-overload component of the repository's files matching ``include``
    globs (``fnmatch`` on the path) or listed in ``files`` (paths)."""
    out = []
    for fid in sorted(db.get_file_ids(repository)):
        path = fid.split("::", 1)[1]
        if (include and any(fnmatch.fnmatch(path, g) for g in include)) or path in files:
            out += [c.component_id for c in db.get_metadata(fid).components if not getattr(c, "is_overload", False)]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--team-repo", required=True, help="their MADoc repository (put on sys.path)")
    ap.add_argument("--database", required=True, help="a working COPY of their data/madoc.db")
    ap.add_argument("--out", required=True, help="output folder (one subfolder per repository with --sample)")
    ap.add_argument("--repository", help="repository id, e.g. itsdangerous")
    ap.add_argument("--include", action="append", default=[], help="glob on file paths, e.g. 'src/*'")
    ap.add_argument("--files", nargs="*", default=[], help="file paths to include")
    ap.add_argument("--sample", action="store_true", help="their 300-component evaluation sample")
    ap.add_argument("--evaluation", action="store_true",
                    help="their whole evaluation (experiments.sample.get_components(sample=False))")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(args.team_repo).resolve()))
    from storage.database import Database

    out = Path(args.out)
    with Database(args.database) as db:
        if args.sample:
            ids = json.loads((Path(args.team_repo) / "experiments" / "sample_components.json").read_text())
            jobs = [(repo, ids[repo], out / repo) for repo in sorted(ids)]
        elif args.evaluation:
            from experiments.sample import get_components
            evaluation, _ = get_components(db, sample=False)
            jobs = [(repo, [c.component_id for c in items], out / repo) for repo, items in sorted(evaluation.items())]
        else:
            if not args.repository:
                ap.error("--repository is required without --sample")
            jobs = [(args.repository, select_components(db, args.repository, args.include, args.files), out)]
        for repo, targets, folder in jobs:
            result = build_index(db, repo, targets)
            problems = check_index(result.index)
            if problems:
                print(f"{repo}: index has {len(problems)} problem(s):", *problems[:20], sep="\n  ", file=sys.stderr)
                return 1
            save_preprocess_result(result, folder)
            idx = result.index
            reads = {f for c in idx.components.values() for f in c.metadata.get("reads_files", [])}
            print(f"{repo}: {len(idx.files)} files, {len(idx.components)} components, "
                  f"{len(idx.eligible_components())} targets, {len(reads)} files read by writers "
                  f"-> {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
