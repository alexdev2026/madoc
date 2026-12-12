"""Planning: passthrough files, contracted graph, cycle groups, task graph, hashing."""

from __future__ import annotations

import dataclasses
import random

import networkx as nx
import pytest

from helpers import cid, fid
from madoc.orchestration.errors import PlanError
from madoc.orchestration.plan import (
    TaskKind,
    build_plan,
    contracted_file_graph,
    is_passthrough_file,
    scheduling_groups,
)
from madoc.testing.builders import make_index, random_dag

# ------------------------------------------------------------------ passthrough / graph


def test_passthrough_detection(repo):
    rx, un, it = repo("reexport"), repo("unresolved"), repo("itsdangerous")
    assert is_passthrough_file(rx.files[fid("reexport", "pkg/__init__.py")], rx)
    assert not is_passthrough_file(rx.files[fid("reexport", "pkg/consts.py")], rx)  # constants are content
    assert not is_passthrough_file(rx.files[fid("reexport", "pkg/a.py")], rx)
    assert is_passthrough_file(un.files[fid("unresolved", "app/__init__.py")], un)  # empty file
    assert is_passthrough_file(it.files[fid("itsdangerous", "src/itsdangerous/__init__.py")], it)
    assert not is_passthrough_file(it.files[fid("itsdangerous", "src/itsdangerous/_json.py")], it)


def test_contracted_graph_removes_reexport_false_cycle(repo):
    g = contracted_file_graph(repo("reexport"))
    f = lambda p: fid("reexport", p)  # noqa: E731
    assert f("pkg/__init__.py") not in g
    assert g[f("pkg/a.py")] == (f("pkg/b.py"),)  # a -> __init__ -> {a, b}  ==>  a -> b
    assert g[f("pkg/b.py")] == (f("pkg/consts.py"),)
    assert g[f("pkg/consts.py")] == ()


def test_contracted_graph_matches_golden(repo, golden):
    g = contracted_file_graph(repo("itsdangerous"))
    assert {k: list(v) for k, v in g.items()} == golden["file_graph"]


def test_unknown_dependency_raises(repo):
    idx = repo("demo")
    bad = dataclasses.replace(idx.files[fid("demo", "main.py")], internal_dependencies=("demo::nope.py",))
    idx2 = dataclasses.replace(idx, files={**idx.files, bad.file_id: bad})
    with pytest.raises(PlanError):
        contracted_file_graph(idx2)


# ------------------------------------------------------------------ scheduling groups


def test_groups_cycle(repo):
    groups = scheduling_groups(contracted_file_graph(repo("cycle")))
    f = lambda p: fid("cycle", p)  # noqa: E731
    assert groups == [(f("a.py"), f("b.py")), (f("c.py"),), (f("d.py"),)]


def test_groups_golden(repo, golden):
    groups = scheduling_groups(contracted_file_graph(repo("itsdangerous")))
    assert [list(g) for g in groups] == golden["groups"]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_groups_are_sccs_in_topological_order_and_order_independent(seed):
    deps = random_dag(120, seed=seed, cycle_pairs=6)
    idx = make_index(deps)
    graph = contracted_file_graph(idx)
    groups = scheduling_groups(graph)
    # same SCCs as networkx
    g = nx.DiGraph()
    g.add_nodes_from(graph)
    g.add_edges_from((d, f) for f, ds in graph.items() for d in ds)
    assert sorted(groups) == sorted(tuple(sorted(c)) for c in nx.strongly_connected_components(g))
    # every prerequisite is in the same or an earlier group
    pos = {f: i for i, grp in enumerate(groups) for f in grp}
    assert all(pos[d] <= pos[f] for f, ds in graph.items() for d in ds)
    # input ordering does not matter
    items = list(graph.items())
    random.Random(seed).shuffle(items)
    assert scheduling_groups(dict(items)) == groups


def test_groups_deep_chain_is_iterative():
    n = 5000
    graph = {f"syn::m{i}.py": ((f"syn::m{i - 1}.py",) if i else ()) for i in range(n)}
    groups = scheduling_groups(graph)
    assert len(groups) == n and groups[0] == ("syn::m0.py",) and groups[-1] == (f"syn::m{n - 1}.py",)


# ------------------------------------------------------------------ task graph


def test_demo_plan(repo, cfg, counter):
    plan = build_plan(repo("demo"), cfg(), counter)
    w = lambda p: f"worker:{fid('demo', p)}"  # noqa: E731
    wr = lambda p, q: f"writer:{cid('demo', p, q)}"  # noqa: E731
    assert set(plan.tasks) == {w("utils.py"), w("processor.py"), w("main.py"),
                               wr("utils.py", "clean_data"), wr("processor.py", "process"), wr("main.py", "run")}
    assert plan.tasks[w("utils.py")].depends_on == ()
    assert plan.tasks[w("processor.py")].depends_on == (w("utils.py"),)
    assert plan.tasks[w("main.py")].depends_on == (w("processor.py"),)
    assert plan.tasks[wr("processor.py", "process")].depends_on == (w("processor.py"),)
    assert plan.tasks[wr("processor.py", "process")].kind is TaskKind.WRITER
    assert plan.artifact_task_for(fid("demo", "utils.py")) == w("utils.py")
    assert plan.group_of(fid("demo", "main.py")) == 2


def test_cycle_plan_workers_do_not_wait_on_peers_writers_wait_on_group(repo, cfg, counter):
    plan = build_plan(repo("cycle"), cfg(), counter)
    w = lambda p: f"worker:{fid('cycle', p)}"  # noqa: E731
    assert plan.tasks[w("a.py")].depends_on == ()
    assert plan.tasks[w("b.py")].depends_on == ()
    assert plan.tasks[w("c.py")].depends_on == (w("a.py"),)
    assert plan.tasks[f"writer:{cid('cycle', 'a.py', 'ping')}"].depends_on == (w("a.py"), w("b.py"))
    assert plan.tasks[f"writer:{cid('cycle', 'c.py', 'start')}"].depends_on == (w("c.py"),)


def test_reexport_plan(repo, cfg, counter):
    plan = build_plan(repo("reexport"), cfg(), counter)
    w = lambda p: f"worker:{fid('reexport', p)}"  # noqa: E731
    assert w("pkg/__init__.py") not in plan.tasks
    assert plan.artifact_task_for(fid("reexport", "pkg/__init__.py")) is None
    assert plan.tasks[w("pkg/consts.py")].depends_on == ()  # zero-target worker still exists
    assert plan.tasks[w("pkg/b.py")].depends_on == (w("pkg/consts.py"),)
    assert plan.tasks[w("pkg/a.py")].depends_on == (w("pkg/b.py"),)


def test_unresolved_imports_do_not_break_planning(repo, cfg, counter):
    plan = build_plan(repo("unresolved"), cfg(), counter)
    assert plan.tasks[f"worker:{fid('unresolved', 'app/core.py')}"].depends_on == (
        f"worker:{fid('unresolved', 'app/helpers.py')}",)


def test_itsdangerous_plan_matches_golden(repo, golden, cfg, counter):
    plan = build_plan(repo("itsdangerous"), cfg(), counter)
    workers = {t.task_id: list(t.depends_on) for t in plan.tasks_of_kind(TaskKind.WORKER)}
    writers = {t.task_id: list(t.depends_on) for t in plan.tasks_of_kind(TaskKind.WRITER)}
    assert workers == golden["worker_deps"]
    assert writers == golden["writer_deps"]
    assert [list(g) for g in plan.groups] == golden["groups"]


@pytest.mark.parametrize("mode", ["madoc_d", "baseline_1", "baseline_2"])
def test_every_mode_targets_exactly_the_eligible_components(repo, cfg, counter, mode):
    idx = repo("itsdangerous")
    plan = build_plan(idx, cfg(mode=mode), counter)
    writers = plan.tasks_of_kind(TaskKind.WRITER)
    assert sorted(t.component_id for t in writers) == sorted(c.component_id for c in idx.eligible_components())
    if mode != "madoc_d":
        assert all(t.kind is TaskKind.WRITER for t in plan.tasks.values())
        assert all(t.depends_on == () for t in writers)


def test_chunked_file_plan(repo, cfg, counter):
    idx = repo("oversized")
    config = cfg(context_window=4096, prompt_overhead_tokens=48, worker_output_tokens=48,
                 worker_source_fraction=0.25)  # source budget 1000
    assert config.worker_source_budget == 1000
    plan = build_plan(idx, config, counter)
    f = fid("oversized", "big.py")
    chunks = sorted((t for t in plan.tasks.values() if t.kind is TaskKind.WORKER), key=lambda t: t.chunk.index)
    assert len(chunks) >= 4
    assert [t.task_id for t in chunks] == [f"worker:{f}#chunk{i}" for i in range(len(chunks))]
    assert all(t.chunk.count == len(chunks) for t in chunks)
    combine = plan.tasks[f"combine:{f}"]
    assert combine.kind is TaskKind.COMBINE and combine.depends_on == tuple(sorted(t.task_id for t in chunks))
    assert plan.artifact_task_for(f) == f"combine:{f}"
    assert all(t.depends_on == (f"combine:{f}",) for t in plan.tasks_of_kind(TaskKind.WRITER))


def test_plan_hash_is_stable_and_sensitive(repo, cfg, counter):
    idx = repo("diamond")
    h = build_plan(idx, cfg(), counter).plan_hash
    assert build_plan(idx, cfg(), counter).plan_hash == h
    assert build_plan(idx, cfg(max_concurrency=8, retry_backoff_s=5.0), counter).plan_hash == h
    assert build_plan(idx, cfg(writer_call_depth=1), counter).plan_hash != h
    assert build_plan(idx, cfg(mode="baseline_1"), counter).plan_hash != h
    assert build_plan(repo("demo"), cfg(), counter).plan_hash != h


def test_priorities(repo, cfg, counter):
    plan = build_plan(repo("diamond"), cfg(), counter)
    order = [t.task_id for t in sorted(plan.tasks.values(), key=lambda t: t.priority)]
    workers = [t for t in order if t.startswith("worker:")]
    writers = [t for t in order if t.startswith("writer:")]
    assert order == workers + writers  # all workers sort before all writers
    assert workers[0] == f"worker:{fid('diamond', 'base.py')}"  # most descendants
    assert writers == [f"writer:{cid('diamond', p, q)}" for p, q in
                       [("base.py", "root"), ("left.py", "left"), ("right.py", "right"), ("top.py", "top")]]
