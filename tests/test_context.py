"""Deterministic context selection (retrieval), budgets and reduction."""

from __future__ import annotations

import dataclasses

import pytest

from helpers import cid, fid, full_artifact, store_with_artifacts
from madoc.contracts.agents import ContextItem, SemanticArtifact
from madoc.contracts.store import InMemoryArtifactStore
from madoc.orchestration.chunking import render_chunk
from madoc.orchestration.context import Candidates, prepare_context, select, worker_candidates, writer_candidates
from madoc.orchestration.errors import ContextLimitReached
from madoc.orchestration.plan import TaskKind, build_plan
from madoc.testing.fakes import FakeReducer


def tiers(cands: Candidates) -> dict[int, list[tuple[str, str]]]:
    out: dict[int, list[tuple[str, str]]] = {}
    for i in cands.items:
        out.setdefault(i.tier, []).append((i.kind, i.ref))
    return out


D = lambda p, q=None: cid("demo", p, q) if q else fid("demo", p)  # noqa: E731
IT = lambda p, q=None: cid("itsdangerous", "src/itsdangerous/" + p, q) if q else fid("itsdangerous", "src/itsdangerous/" + p)  # noqa: E731


@pytest.fixture
def demo(repo, cfg, counter):
    idx = repo("demo")
    config = cfg()
    return idx, build_plan(idx, config, counter), config


# ------------------------------------------------------------------ writer (madoc_d)


def test_writer_context_for_process(demo, counter):
    idx, plan, config = demo
    c = writer_candidates(D("processor.py", "process"), plan, idx, store_with_artifacts(idx), config, counter)
    p = D("processor.py", "process")
    assert tiers(c) == {
        0: [("target_source", p), ("target_metadata", p), ("component_semantics", p)],
        1: [("component_semantics", D("utils.py", "clean_data"))],
        2: [("file_purpose", D("processor.py")), ("file_purpose", D("utils.py"))],
    }
    assert c.missing_dependencies == ()
    src = next(i for i in c.items if i.kind == "target_source")
    assert src.text == idx.component_source(p)


@pytest.mark.parametrize("depth,expect_t3", [(2, True), (1, False)])
def test_writer_callee_depth(demo, cfg, counter, depth, expect_t3):
    idx, _, _ = demo
    config = cfg(writer_call_depth=depth)
    plan = build_plan(idx, config, counter)
    c = writer_candidates(D("main.py", "run"), plan, idx, store_with_artifacts(idx), config, counter)
    t = tiers(c)
    assert t[1] == [("component_semantics", D("processor.py", "process"))]
    assert t[2] == [("file_purpose", D("main.py")), ("file_purpose", D("processor.py"))]
    assert t.get(3, []) == ([("component_semantics", D("utils.py", "clean_data"))] if expect_t3 else [])


def test_writer_context_for_overriding_method(repo, cfg, counter):
    idx = repo("itsdangerous")
    config = cfg()
    plan = build_plan(idx, config, counter)
    target = IT("timed.py", "TimedSerializer.loads")
    c = writer_candidates(target, plan, idx, store_with_artifacts(idx), config, counter)
    t = tiers(c)
    assert {ref for _, ref in t[1]} == {
        IT("timed.py", "TimedSerializer"),  # parent class
        IT("serializer.py", "Serializer"),  # parent's base
        IT("serializer.py", "Serializer.loads"),  # overridden method
        IT("encoding.py", "want_bytes"),  # callees
        IT("serializer.py", "Serializer.load_payload"),
        IT("timed.py", "TimedSerializer.iter_unsigners"),
    }
    assert [ref for _, ref in t[1]] == sorted(ref for _, ref in t[1])
    assert all(k == "component_semantics" for k, _ in t[1])
    assert [ref for _, ref in t[2]] == [IT("timed.py"), IT("encoding.py"), IT("serializer.py")]


def test_writer_context_for_large_class_uses_header(repo, cfg, counter):
    idx = repo("itsdangerous")
    config = cfg(context_window=4096)  # writer budget 2048 -> class source must be <= 1024 tokens
    plan = build_plan(idx, config, counter)
    target = IT("serializer.py", "Serializer")
    assert counter.count(idx.component_source(target)) > 1024  # precondition
    c = writer_candidates(target, plan, idx, store_with_artifacts(idx), config, counter)
    src = next(i for i in c.items if i.kind == "target_source")
    assert "class Serializer" in src.text and "def dumps" not in src.text
    children = {x.component_id for x in idx.components.values() if x.parent_id == target}
    assert {ref for _, ref in tiers(c)[1]} == children


def test_writer_missing_dependency_artifact(demo, counter):
    idx, plan, config = demo
    store = store_with_artifacts(idx, [D("processor.py"), D("main.py")])  # utils worker failed
    c = writer_candidates(D("processor.py", "process"), plan, idx, store, config, counter)
    assert c.missing_dependencies == (D("utils.py"),)
    assert D("utils.py", "clean_data") not in {i.ref for i in c.items}
    assert tiers(c)[2] == [("file_purpose", D("processor.py"))]


def test_writer_own_artifact_missing(demo, counter):
    idx, plan, config = demo
    store = store_with_artifacts(idx, [D("utils.py")])
    c = writer_candidates(D("processor.py", "process"), plan, idx, store, config, counter)
    assert c.missing_dependencies == (D("processor.py"),)
    assert ("component_semantics", D("processor.py", "process")) not in tiers(c)[0]
    assert ("target_source", D("processor.py", "process")) in tiers(c)[0]


def test_component_missing_from_present_artifact_is_skipped_quietly(demo, counter):
    idx, plan, config = demo
    store = store_with_artifacts(idx)
    store.put_artifact(SemanticArtifact(D("utils.py"), "purpose", ()))
    c = writer_candidates(D("processor.py", "process"), plan, idx, store, config, counter)
    assert 1 not in tiers(c)
    assert c.missing_dependencies == ()


# ------------------------------------------------------------------ worker (madoc_d)


def test_worker_context_for_processor(demo):
    idx, plan, _ = demo
    c = worker_candidates(plan.tasks[f"worker:{D('processor.py')}"], plan, idx, store_with_artifacts(idx))
    assert tiers(c) == {
        0: [("target_source", D("processor.py")), ("target_metadata", D("processor.py"))],
        1: [("component_semantics", D("utils.py", "clean_data"))],
        2: [("file_purpose", D("utils.py"))],
    }
    assert next(i for i in c.items if i.kind == "target_source").text == idx.files[D("processor.py")].source


def test_worker_t3_is_rest_of_prerequisite_artifacts(repo, cfg, counter):
    idx = repo("itsdangerous")
    plan = build_plan(idx, cfg(), counter)
    c = worker_candidates(plan.tasks[f"worker:{IT('serializer.py')}"], plan, idx, store_with_artifacts(idx))
    t = tiers(c)
    prereq_files = {IT("encoding.py"), IT("exc.py"), IT("signer.py")}
    t1 = {ref for _, ref in t[1]}
    t3 = {ref for _, ref in t.get(3, [])}
    assert IT("signer.py", "Signer") in t1 or IT("signer.py", "_make_keys_list") in t1
    assert t1.isdisjoint(t3)
    assert all(idx.components[r].file_id in prereq_files for r in t1 | t3)
    assert t1 | t3 == {x.component_id for x in idx.components.values() if x.file_id in prereq_files}
    assert [ref for _, ref in t[2]] == sorted(prereq_files)


def test_worker_in_cycle_group_gets_peer_source_never_peer_artifacts(repo, cfg, counter):
    idx = repo("cycle")
    plan = build_plan(idx, cfg(), counter)
    store = store_with_artifacts(idx)  # even if the peer happens to have finished first
    a = fid("cycle", "a.py")
    c = worker_candidates(plan.tasks[f"worker:{a}"], plan, idx, store)
    pong = cid("cycle", "b.py", "pong")
    assert tiers(c) == {0: [("target_source", a), ("target_metadata", a)], 1: [("peer_source", pong)]}
    assert next(i for i in c.items if i.kind == "peer_source").text == idx.component_source(pong)
    cc = worker_candidates(plan.tasks[f"worker:{fid('cycle', 'c.py')}"], plan, idx, store)
    assert tiers(cc)[1] == [("component_semantics", cid("cycle", "a.py", "ping"))]
    assert tiers(cc)[2] == [("file_purpose", a)]


def test_worker_missing_prerequisite(demo):
    idx, plan, _ = demo
    c = worker_candidates(plan.tasks[f"worker:{D('processor.py')}"], plan, idx, InMemoryArtifactStore())
    assert c.missing_dependencies == (D("utils.py"),)
    assert set(tiers(c)) == {0}


def test_worker_chunk_context(repo, cfg, counter):
    idx = repo("oversized")
    config = cfg(context_window=4096, prompt_overhead_tokens=48, worker_output_tokens=48, worker_source_fraction=0.25)
    plan = build_plan(idx, config, counter)
    task = plan.tasks[f"worker:{fid('oversized', 'big.py')}#chunk1"]
    c = worker_candidates(task, plan, idx, InMemoryArtifactStore())
    src = next(i for i in c.items if i.kind == "target_source")
    assert src.ref == f"{fid('oversized', 'big.py')}#chunk1"
    assert src.text == render_chunk(idx.files[fid("oversized", "big.py")], task.chunk)


# ------------------------------------------------------------------ baselines


def test_baseline_1_is_target_only(repo, cfg, counter):
    idx = repo("demo")
    config = cfg(mode="baseline_1")
    plan = build_plan(idx, config, counter)
    c = writer_candidates(D("processor.py", "process"), plan, idx, InMemoryArtifactStore(), config, counter)
    assert tiers(c) == {0: [("target_source", D("processor.py", "process"))]}


@pytest.mark.parametrize("own,expected", [
    (True, ["utils.py", "processor.py"]),
    (False, ["utils.py"]),
])
def test_baseline_2_full_dependency_files(repo, cfg, counter, own, expected):
    idx = repo("demo")
    config = cfg(mode="baseline_2", baseline2_include_own_file=own)
    plan = build_plan(idx, config, counter)
    c = writer_candidates(D("processor.py", "process"), plan, idx, InMemoryArtifactStore(), config, counter)
    assert tiers(c) == {0: [("target_source", D("processor.py", "process"))]
                        + [("dependency_source", D(p)) for p in expected]}
    assert c.items[1].text == idx.files[D("utils.py")].source


def test_baseline_2_is_transitive_and_includes_cycle_peers(repo, cfg, counter):
    idx = repo("cycle")
    config = cfg(mode="baseline_2", baseline2_include_own_file=True)
    plan = build_plan(idx, config, counter)
    c = writer_candidates(cid("cycle", "c.py", "start"), plan, idx, InMemoryArtifactStore(), config, counter)
    assert [i.ref for i in c.items if i.kind == "dependency_source"] == [
        fid("cycle", "a.py"), fid("cycle", "b.py"), fid("cycle", "c.py")]
    m = writer_candidates(D("main.py", "run"), build_plan(repo("demo"), config, counter), repo("demo"),
                          InMemoryArtifactStore(), config, counter)
    assert [i.ref for i in m.items if i.kind == "dependency_source"] == [D("utils.py"), D("processor.py"), D("main.py")]


# ------------------------------------------------------------------ select / prepare


def item(tier, ref, n_tokens, kind="component_semantics"):
    return ContextItem(kind, ref, "x" * (3 * n_tokens), tier)  # 3 chars/token counter


ITEMS = [item(0, "t0", 10, "target_source"), item(1, "a", 10), item(1, "b", 10),
         item(2, "big", 20, "file_purpose"), item(2, "small", 5, "file_purpose"), item(3, "deep", 10)]


def refs(seq):
    return [i.ref for i in seq]


def test_select_everything_fits(counter):
    s = select(ITEMS, 100, counter)
    assert s.fits and refs(s.items) == refs(ITEMS) and s.dropped == () and s.to_reduce == ()


def test_select_tier0_too_big(counter):
    assert not select(ITEMS, 9, counter).fits


def test_select_tier1_all_or_nothing(counter):
    s = select(ITEMS, 25, counter)
    assert s.fits and refs(s.items) == ["t0"]
    assert refs(s.to_reduce) == ["a", "b"]
    assert refs(s.dropped) == ["big", "small", "deep"]


def test_select_greedy_skip_in_optional_tiers(counter):
    s = select(ITEMS, 38, counter)
    assert refs(s.items) == ["t0", "a", "b", "small"]
    assert refs(s.dropped) == ["big", "deep"]


def test_select_is_stable_within_tier(counter):
    shuffled = [ITEMS[5], ITEMS[2], ITEMS[4], ITEMS[0], ITEMS[1], ITEMS[3]]
    assert refs(select(shuffled, 100, counter).items) == ["t0", "b", "a", "small", "big", "deep"]


def test_prepare_without_reduction_manifest(counter):
    p = prepare_context("task", Candidates(tuple(ITEMS), ("dep::x.py",)), 38, counter, None, allow_reduction=True)
    m = p.manifest
    assert refs(p.items) == ["t0", "a", "b", "small"]
    assert m.included == (("target_source", "t0", 0, 10), ("component_semantics", "a", 1, 10),
                          ("component_semantics", "b", 1, 10), ("file_purpose", "small", 2, 5))
    assert m.dropped == (("file_purpose", "big", 2), ("component_semantics", "deep", 3))
    assert (m.reduced, m.reduction_ratio, m.total_tokens) == (False, None, 35)
    assert m.missing_dependencies == ("dep::x.py",) and m.task_id == "task"


def test_prepare_with_reduction(counter):
    reducer = FakeReducer(counter=counter)
    p = prepare_context("task", Candidates(tuple(ITEMS), ()), 25, counter, reducer, allow_reduction=True)
    assert p.items[0].ref == "t0" and [i.kind for i in p.items[1:]] == ["reduced"]
    assert p.manifest.reduced and 0 < p.manifest.reduction_ratio <= 15 / 20
    assert p.manifest.total_tokens <= 25
    assert p.usage.llm_calls == 1
    [call] = reducer.calls
    assert refs(call.request.items) == ["a", "b"] and call.request.budget_tokens == 15


@pytest.mark.parametrize("reducer,allow", [(None, True), ("ok", False), ("overshoot", True)])
def test_prepare_context_limit(counter, reducer, allow):
    r = {None: None, "ok": FakeReducer(counter=counter), "overshoot": FakeReducer(counter=counter, overshoot=True)}[reducer]
    with pytest.raises(ContextLimitReached):
        prepare_context("task", Candidates(tuple(ITEMS), ()), 25, counter, r, allow_reduction=allow)


def test_prepare_tier0_too_big(counter):
    with pytest.raises(ContextLimitReached):
        prepare_context("task", Candidates(tuple(ITEMS), ()), 9, counter, FakeReducer(counter=counter), True)
