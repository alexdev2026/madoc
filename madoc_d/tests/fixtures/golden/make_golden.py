"""Regenerate golden plan data with an INDEPENDENT oracle (networkx), so the
golden file never shares logic with the code under test.

    python -I tests/fixtures/golden/make_golden.py

Only rerun if the vendored repo or the stub preprocessor changes, and review the diff.
"""

from __future__ import annotations

import ast
import heapq
import json
import sys
from pathlib import Path

import networkx as nx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from madoc.preprocess.stub import build_repo_index  # noqa: E402


def passthrough(src: str, has_components: bool) -> bool:
    if has_components:
        return False
    ok = (ast.Import, ast.ImportFrom, ast.Pass)
    for s in ast.parse(src).body:
        if isinstance(s, ok):
            continue
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
            continue
        if isinstance(s, ast.Assign) and [getattr(t, "id", None) for t in s.targets] == ["__all__"]:
            continue
        return False
    return True


def main() -> None:
    res = build_repo_index(ROOT / "tests/fixtures/repos/itsdangerous", "itsdangerous", include=("src/**/*.py",))
    idx = res.index
    pt = {fid for fid, f in idx.files.items() if passthrough(f.source, bool(idx.components_in(fid)))}
    g = nx.DiGraph()  # edge prerequisite -> dependent
    for fid, f in idx.files.items():
        if fid in pt:
            continue
        g.add_node(fid)
        for d in f.internal_dependencies:
            stack, seen = [d], set()
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                if x in pt:
                    stack.extend(idx.files[x].internal_dependencies)
                elif x != fid:
                    g.add_edge(x, fid)
    cond = nx.condensation(g)
    members = {n: tuple(sorted(cond.nodes[n]["members"])) for n in cond.nodes}
    indeg = {n: cond.in_degree(n) for n in cond.nodes}
    heap = [(members[n][0], n) for n in cond.nodes if indeg[n] == 0]
    heapq.heapify(heap)
    groups = []
    while heap:
        _, n = heapq.heappop(heap)
        groups.append(members[n])
        for m in cond.successors(n):
            indeg[m] -= 1
            if indeg[m] == 0:
                heapq.heappush(heap, (members[m][0], m))
    gi = {f: i for i, grp in enumerate(groups) for f in grp}
    file_graph = {f: sorted(g.predecessors(f)) for f in sorted(g.nodes)}
    worker_deps = {
        f"worker:{f}": sorted(f"worker:{d}" for d in file_graph[f] if gi[d] != gi[f]) for f in sorted(g.nodes)
    }
    writer_deps = {
        f"writer:{c.component_id}": sorted(f"worker:{x}" for x in groups[gi[c.file_id]])
        for c in idx.eligible_components()
    }
    out = {
        "source": "itsdangerous @ 672971d, src/ only, stub preprocessor",
        "index_hash": idx.content_hash(),
        "passthrough": sorted(pt),
        "groups": [list(x) for x in groups],
        "file_graph": file_graph,
        "worker_deps": worker_deps,
        "writer_deps": writer_deps,
        "n_components": len(idx.components),
        "n_eligible": len(idx.eligible_components()),
        "n_with_reference": sum(c.has_reference for c in idx.components.values()),
    }
    (HERE / "itsdangerous_plan.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(groups)} groups, {len(worker_deps)} workers, {len(writer_deps)} writers")


if __name__ == "__main__":
    main()
