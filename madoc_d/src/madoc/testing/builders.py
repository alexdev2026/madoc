"""Build synthetic RepoIndex objects directly (no parsing) for graph tests."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

from madoc.contracts.repo import ComponentRecord, FileRecord, RepoIndex


def make_index(
    deps: Mapping[str, Sequence[str]],
    *,
    repo_id: str = "syn",
    functions_per_file: int | Mapping[str, int] = 1,
    passthrough: Sequence[str] = (),
) -> RepoIndex:
    """``deps``: relpath -> relpaths it imports from. Each non-passthrough file
    gets ``functions_per_file`` module-level functions ``f0, f1, ...`` (3 lines
    each, the first calls the previous one). Passthrough files contain only
    import lines and no components."""
    paths = sorted(set(deps) | {d for ds in deps.values() for d in ds})
    fid = {p: f"{repo_id}::{p}" for p in paths}
    files: dict[str, FileRecord] = {}
    comps: dict[str, ComponentRecord] = {}
    for p in paths:
        prereq = sorted(deps.get(p, ()))
        imports = [f"import {d[:-3].replace('/', '.')}" for d in prereq]
        n = 0 if p in passthrough else (
            functions_per_file.get(p, 1) if isinstance(functions_per_file, Mapping) else functions_per_file)
        body: list[str] = list(imports)
        for i in range(n):
            start = len(body) + 1
            body += [f"def f{i}(x):", f"    y = f{i - 1}(x)" if i else "    y = x", "    return y"]
            cid = f"{fid[p]}::f{i}"
            comps[cid] = ComponentRecord(
                component_id=cid, file_id=fid[p], qualname=f"f{i}", kind="function",
                start_line=start, end_line=start + 2, eligible=True,
                calls=(f"{fid[p]}::f{i - 1}",) if i else (),
            )
        module = p[:-3].replace("/", ".")
        if module.endswith(".__init__"):
            module = module[: -len(".__init__")]
        files[fid[p]] = FileRecord(
            file_id=fid[p], path=p, module=module, source="\n".join(body) + "\n",
            internal_dependencies=tuple(fid[d] for d in prereq if d != p),
        )
    return RepoIndex(repo_id=repo_id, files=files, components=comps)


def random_dag(n_files: int, *, seed: int, edge_prob: float = 0.08, cycle_pairs: int = 0) -> dict[str, list[str]]:
    """A random import graph over files m000.py..; edges go from higher to lower
    index (acyclic), plus ``cycle_pairs`` back-edges that create cycles."""
    rng = random.Random(seed)
    names = [f"m{i:03d}.py" for i in range(n_files)]
    deps: dict[str, list[str]] = {n: [] for n in names}
    for i in range(n_files):
        for j in range(i):
            if rng.random() < edge_prob:
                deps[names[i]].append(names[j])
    for _ in range(cycle_pairs):
        i, j = sorted(rng.sample(range(n_files), 2))
        deps[names[j]].append(names[i])
        if names[j] not in deps[names[i]]:
            deps[names[i]].append(names[j])
    return deps
