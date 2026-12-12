"""Conformance kits: check a teammate's component against the orchestrator's
contracts BEFORE wiring it into a run.

    from madoc.testing.conformance import check_worker
    report = check_worker(MyWorker(...))
    print(report)            # what was checked, problems, notes
    report.assert_ok()       # use in your own pytest suite

Every check sends the exact requests a real run would send (built with
``executor.build_context`` / ``build_request``) for a small built-in sample
repository, then validates the replies the way the executor does.
``problems`` are contract violations (a run would retry, fail or crash);
``notes`` are recommendations.

Kits: check_worker, check_writer, check_reducer, check_store,
check_scheduling_policy, check_context_policy.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from madoc.contracts.agents import (
    AgentError,
    AgentOutput,
    ComponentSemantics,
    ContextItem,
    DocstringResult,
    InvalidOutputError,
    ReduceRequest,
    SemanticArtifact,
    TransientAgentError,
    Usage,
)
from madoc.contracts.repo import ComponentRecord, FileRecord, RepoIndex
from madoc.contracts.store import ArtifactStore, InMemoryArtifactStore
from madoc.contracts.tokens import HeuristicTokenCounter, TokenCounter
from madoc.orchestration import render
from madoc.orchestration.config import OrchestratorConfig
from madoc.orchestration.plan import Plan, Task, TaskKind, build_plan
from madoc.orchestration.validation import validate_artifact, validate_docstring

# --------------------------------------------------------------------------- report


@dataclass
class ConformanceReport:
    subject: str
    checks: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems

    def assert_ok(self) -> None:
        if self.problems:
            raise AssertionError(str(self))

    def __str__(self) -> str:
        lines = [f"{self.subject}: {'OK' if self.ok else f'{len(self.problems)} PROBLEM(S)'}"]
        lines += [f"  checked: {c}" for c in self.checks]
        lines += [f"  PROBLEM: {p}" for p in self.problems]
        lines += [f"  note:    {n}" for n in self.notes]
        lines += [f"  stat:    {k} = {v}" for k, v in self.stats.items()]
        return "\n".join(lines)


# --------------------------------------------------------------------------- sample repository

REPO = "conformance"
_SHAPES = '''import math

UNIT = 1.0


class Shape:
    sides = 0

    def area(self):
        return 0.0

    def describe(self):
        return f"{type(self).__name__} with area {self.area():.2f}"


def total_area(shapes):
    return sum(s.area() for s in shapes) * UNIT
'''
_CIRCLE = '''import math

from shapes import Shape


class Circle(Shape):
    def __init__(self, radius):
        self.radius = radius

    def area(self):
        return math.pi * self.radius ** 2


def unit_circle():
    return Circle(1.0)
'''


def sample_index() -> RepoIndex:
    """Two files, a cross-file base class, an override, methods and calls."""
    s, c = f"{REPO}::shapes.py", f"{REPO}::circle.py"

    def comp(fid: str, q: str, kind: str, a: int, b: int, **kw: Any) -> ComponentRecord:
        return ComponentRecord(f"{fid}::{q}", fid, q, kind, a, b, True, **kw)  # type: ignore[arg-type]

    comps = [
        comp(s, "Shape", "class", 6, 13),
        comp(s, "Shape.area", "method", 9, 10, parent_id=f"{s}::Shape"),
        comp(s, "Shape.describe", "method", 12, 13, parent_id=f"{s}::Shape", calls=(f"{s}::Shape.area",)),
        comp(s, "total_area", "function", 16, 17, calls=(f"{s}::Shape.area",)),
        comp(c, "Circle", "class", 6, 11, bases=(f"{s}::Shape",)),
        comp(c, "Circle.__init__", "method", 7, 8, parent_id=f"{c}::Circle"),
        comp(c, "Circle.area", "method", 10, 11, parent_id=f"{c}::Circle"),
        comp(c, "unit_circle", "function", 14, 15, calls=(f"{c}::Circle",)),
    ]
    files = {
        s: FileRecord(s, "shapes.py", "shapes", _SHAPES),
        c: FileRecord(c, "circle.py", "circle", _CIRCLE, internal_dependencies=(s,)),
    }
    return RepoIndex(REPO, files, {x.component_id: x for x in comps})


def _sample_artifact(index: RepoIndex, file_id: str) -> SemanticArtifact:
    return SemanticArtifact(file_id, f"Purpose of {file_id}", tuple(
        ComponentSemantics(x.component_id, {"behavior": f"What {x.qualname} does."})
        for x in index.components_in(file_id)))


def _requests(plan: Plan, index: RepoIndex, store: ArtifactStore, config: OrchestratorConfig,
              counter: TokenCounter, kind: TaskKind) -> list[tuple[Task, Any]]:
    from madoc.orchestration.executor import build_context, build_request  # avoid an import cycle

    out = []
    for t in plan.tasks_of_kind(kind):
        prepared = build_context(t, plan, index, store, config, counter, None)
        out.append((t, build_request(t, index, prepared)))
    return out


# --------------------------------------------------------------------------- shared checks


def _call(report: ConformanceReport, what: str, fn: Callable[[], Any], retries: int = 2) -> Any:
    """Call once (retrying TransientAgentError); record a problem on failure."""
    for attempt in range(retries + 1):
        try:
            return fn()
        except TransientAgentError as e:
            if attempt == retries:
                report.problems.append(f"{what}: TransientAgentError on every try ({e})")
        except AgentError as e:
            report.problems.append(f"{what}: raised {type(e).__name__}: {e}")
            return None
        except Exception as e:  # noqa: BLE001
            report.problems.append(f"{what}: raised untyped {type(e).__name__}: {e} -- map client errors to "
                                   "madoc.contracts.agents errors (an untyped error fails the task, no retry)")
            return None
    return None


def _check_output(report: ConformanceReport, what: str, out: Any, value_type: type) -> Any:
    if not isinstance(out, AgentOutput):
        report.problems.append(f"{what}: returned {type(out).__name__}, expected AgentOutput")
        return None
    u = out.usage
    if not isinstance(u, Usage) or min(u.input_tokens, u.output_tokens, u.llm_calls) < 0 or u.latency_s < 0:
        report.problems.append(f"{what}: usage must be a non-negative madoc.contracts.agents.Usage")
    elif u.llm_calls == 0:
        report.notes.append(f"{what}: usage.llm_calls is 0 (token/call metrics will under-count)")
    if not isinstance(out.value, value_type):
        report.problems.append(f"{what}: value is {type(out.value).__name__}, expected {value_type.__name__}")
        return None
    return out.value


def _check_describe(report: ConformanceReport, obj: Any) -> None:
    describe = getattr(obj, "describe", None)
    if describe is None:
        report.notes.append("no describe() method: runs will not record the model / prompt version / "
                            "generation settings for this component")
        return
    try:
        json.dumps(dict(describe()), sort_keys=True)
        report.checks.append("describe() returns a JSON-serialisable mapping")
    except Exception as e:  # noqa: BLE001
        report.problems.append(f"describe() must return a JSON-serialisable mapping ({type(e).__name__}: {e})")


def _concurrently(report: ConformanceReport, what: str, fn: Callable[[], Any], n: int) -> list[Any]:
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(_call, report, f"{what} (concurrent call {i})", fn) for i in range(n)]
        return [f.result() for f in futures]


# --------------------------------------------------------------------------- agents


def check_worker(worker: Any, *, concurrency: int = 4, counter: TokenCounter | None = None) -> ConformanceReport:
    """Whole-file and chunk requests; coverage of targets; JSON-safe data; thread safety."""
    from madoc.orchestration.journal import _artifact_from_json, _artifact_to_json

    report = ConformanceReport(f"worker {type(worker).__name__}")
    counter = counter or HeuristicTokenCounter()
    index, config, store = sample_index(), OrchestratorConfig(), InMemoryArtifactStore()
    plan = build_plan(index, config, counter)

    def check_reply(task: Task, request: Any, out: Any) -> SemanticArtifact | None:
        what = task.task_id
        art = _check_output(report, what, out, SemanticArtifact)
        if art is None:
            return None
        try:
            cleaned = validate_artifact(art, request.file_id, request.target_component_ids, final_attempt=False)
        except InvalidOutputError as e:
            report.problems.append(f"{what}: {e} (the executor retries, then accepts a degraded artifact)")
            return None
        if cleaned.metadata.get("unexpected_components"):
            report.notes.append(f"{what}: returned components that were not requested (dropped): "
                                f"{cleaned.metadata['unexpected_components']}")
        if not isinstance(art.purpose, str) or not art.purpose.strip():
            report.notes.append(f"{what}: empty purpose (writers get no file purpose)")
        try:
            if _artifact_from_json(_artifact_to_json(cleaned)) != cleaned:
                report.problems.append(f"{what}: artifact does not survive a JSON round trip (use JSON types)")
        except TypeError as e:
            report.problems.append(f"{what}: artifact data is not JSON-serialisable ({e})")
        return cleaned

    for task, request in _requests(plan, index, store, config, counter, TaskKind.WORKER):
        out = _call(report, task.task_id, lambda r=request: worker.analyze(r))
        art = check_reply(task, request, out) if out is not None else None
        if art is not None:
            store.put_artifact(art)  # later workers get real dependency context, as in a run
    report.checks.append("whole-file requests (with dependency context) return a covering, JSON-safe artifact")

    # Force chunking: a source budget far below the sample files' size.
    chunk_cfg = dataclasses.replace(config, worker_source_fraction=40 / config.worker_input_budget)
    chunk_plan = build_plan(index, chunk_cfg, counter)
    chunk_reqs = [(t, r) for t, r in _requests(chunk_plan, index, InMemoryArtifactStore(), chunk_cfg, counter,
                                               TaskKind.WORKER) if t.chunk is not None and not t.chunk.oversized]
    for task, request in chunk_reqs:
        out = _call(report, task.task_id, lambda r=request: worker.analyze(r))
        if out is not None:
            check_reply(task, request, out)
    report.checks.append(f"chunk requests ({len(chunk_reqs)}) cover exactly the chunk's targets")
    report.stats["chunk_requests"] = len(chunk_reqs)

    task, request = _requests(plan, index, InMemoryArtifactStore(), config, counter, TaskKind.WORKER)[0]
    for out in _concurrently(report, task.task_id, lambda: worker.analyze(request), concurrency):
        if out is not None:
            check_reply(task, request, out)
    report.checks.append(f"{concurrency} concurrent calls from pool threads")
    _check_describe(report, worker)
    return report


def check_writer(writer: Any, *, concurrency: int = 4, max_docstring_chars: int | None = None,
                 counter: TokenCounter | None = None) -> ConformanceReport:
    """madoc_d and baseline requests; docstring validation; thread safety."""
    report = ConformanceReport(f"writer {type(writer).__name__}")
    counter = counter or HeuristicTokenCounter()
    index = sample_index()
    store = InMemoryArtifactStore()
    for fid in sorted(index.files):
        store.put_artifact(_sample_artifact(index, fid))

    def check_reply(task: Task, out: Any, limit: int) -> None:
        doc = _check_output(report, task.task_id, out, DocstringResult)
        if doc is None:
            return
        try:
            validate_docstring(doc, task.component_id, limit)  # type: ignore[arg-type]
        except InvalidOutputError as e:
            report.problems.append(f"{task.task_id}: {e} (the executor would retry)")

    for mode in ("madoc_d", "baseline_1", "baseline_2"):
        config = OrchestratorConfig(mode=mode)
        limit = max_docstring_chars or config.max_docstring_chars
        plan = build_plan(index, config, counter)
        for task, request in _requests(plan, index, store, config, counter, TaskKind.WRITER):
            out = _call(report, f"{mode} {task.task_id}", lambda r=request: writer.write(r))
            if out is not None:
                check_reply(task, out, limit)
        report.checks.append(f"{mode} requests return a valid docstring for the requested component")

    config = OrchestratorConfig()
    plan = build_plan(index, config, counter)
    task, request = _requests(plan, index, store, config, counter, TaskKind.WRITER)[0]
    for out in _concurrently(report, task.task_id, lambda: writer.write(request), concurrency):
        if out is not None:
            check_reply(task, out, config.max_docstring_chars)
    report.checks.append(f"{concurrency} concurrent calls from pool threads")
    _check_describe(report, writer)
    return report


def check_reducer(reducer: Any, *, counter: TokenCounter | None = None) -> ConformanceReport:
    """Output is a tuple of ContextItems within the token budget (per the run's counter)."""
    report = ConformanceReport(f"reducer {type(reducer).__name__}")
    counter = counter or HeuristicTokenCounter()
    index = sample_index()
    items = tuple(render.semantics_item(sem, 1) for fid in sorted(index.files)
                  for sem in _sample_artifact(index, fid).components)
    total = sum(counter.count(i.text) for i in items)
    for budget in (total // 2, max(8, total // 8)):
        what = f"reduce to {budget} of {total} tokens"
        out = _call(report, what, lambda b=budget: reducer.reduce(ReduceRequest("reduce:check", "reduce:check",
                                                                                items, b)))
        if out is None:
            continue
        value = _check_output(report, what, out, tuple)
        if value is None:
            continue
        if not all(isinstance(i, ContextItem) for i in value):
            report.problems.append(f"{what}: value must be a tuple of ContextItem")
            continue
        used = sum(counter.count(i.text) for i in value)
        if used > budget:
            report.problems.append(f"{what}: returned {used} tokens (the executor reports CONTEXT_LIMIT)")
        report.stats[f"tokens_at_budget_{budget}"] = used
    report.checks.append("outputs are ContextItem tuples that fit budget_tokens")
    _check_describe(report, reducer)
    return report


# --------------------------------------------------------------------------- store


def check_store(make_store: Callable[[], ArtifactStore], *, persistent: bool = False,
                concurrency: int = 8) -> ConformanceReport:
    """``make_store()`` must return a store over a TEST collection (the kit writes
    a few artifacts under unique, made-up file ids; never point it at real run
    data). With ``persistent=True`` a second ``make_store()`` must see earlier
    writes (use a factory that reconnects to the same collection)."""
    import uuid

    report = ConformanceReport("artifact store")
    store = make_store()
    prefix = f"check-{uuid.uuid4().hex[:12]}::"  # unique per check: repeatable on the same collection
    index = sample_index()
    art = dataclasses.replace(_sample_artifact(index, f"{REPO}::shapes.py"), file_id=f"{prefix}shapes.py",
                              uncertainties=("u1",), metadata={"missing_components": ["x"], "chunks": 2})
    if store.get_artifact(art.file_id) is not None:
        report.problems.append("get_artifact for a never-written file_id must return None")
    store.put_artifact(art)
    if store.get_artifact(art.file_id) != art:
        report.problems.append("get_artifact does not return an artifact equal to the one put "
                               "(tuples, metadata and component data must round-trip)")
    report.checks.append("put/get round trip")
    newer = dataclasses.replace(art, purpose="updated")
    store.put_artifact(newer)
    store.put_artifact(newer)
    if store.get_artifact(art.file_id) != newer:
        report.problems.append("put_artifact must upsert by file_id (latest write wins, idempotent)")
    report.checks.append("idempotent upsert by file_id")
    if store.get_artifact(f"{prefix}missing.py") is not None:
        report.problems.append("get_artifact for an unknown file_id must return None")

    def worker(i: int) -> bool:
        a = dataclasses.replace(art, file_id=f"{prefix}t{i}.py", purpose=f"p{i}")
        store.put_artifact(a)
        return store.get_artifact(a.file_id) == a and store.get_artifact(art.file_id) == newer

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        if not all(pool.map(worker, range(concurrency * 4))):
            report.problems.append("concurrent put/get from several threads returned wrong data")
    report.checks.append(f"{concurrency} threads reading and writing at once")
    if persistent:
        if make_store().get_artifact(art.file_id) != newer:
            report.problems.append("a new store instance does not see earlier writes (put must be durable)")
        report.checks.append("durability across store instances")
    return report


# --------------------------------------------------------------------------- MADoc-R policies


class _Counting:
    """Wraps a policy and counts its decisions (thread-safe)."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.name, self.calls = inner, getattr(inner, "name", type(inner).__name__), 0
        self._lock = threading.Lock()

    def select(self, *args: Any) -> Any:
        with self._lock:
            self.calls += 1
        return self.inner.select(*args)


def _policy_run(report: ConformanceReport, *, policy: Any = None, context_policy: Any = None,
                max_concurrency: int = 2) -> None:
    from madoc.orchestration.executor import run
    from madoc.testing.fakes import FakeAgentsBundle

    index = sample_index()
    config = OrchestratorConfig(retry_backoff_s=0.0, max_concurrency=max_concurrency)
    bundle = FakeAgentsBundle()
    counted_s = _Counting(policy) if policy is not None else None
    counted_c = _Counting(context_policy) if context_policy is not None else None
    with tempfile.TemporaryDirectory() as tmp:
        summary = run(index, config, bundle.agents(), bundle.store, Path(tmp) / "journal.sqlite", run_id="conformance",
                      policy=counted_s, context_policy=counted_c)
    decisions = (counted_s.calls if counted_s else 0) + (counted_c.calls if counted_c else 0)
    report.stats.update(decisions=decisions, fallbacks=summary.policy_fallbacks,
                        fallback_rate=round(summary.policy_fallbacks / decisions, 3) if decisions else 0.0)
    if not summary.finished or summary.status_counts["succeeded"] != len(build_plan(
            index, config, HeuristicTokenCounter()).tasks):
        report.problems.append(f"the run did not finish cleanly: {summary.status_counts}")
    if summary.policy_fallbacks:
        report.problems.append(f"{summary.policy_fallbacks} of {decisions} decisions were invalid or raised "
                               "and fell back to the deterministic choice")
    report.checks.append("a full run with fake agents (every decision validated by the guard)")


def check_scheduling_policy(policy: Any) -> ConformanceReport:
    """Run the sample repo with fake agents and this SchedulingPolicy; any fallback is a problem."""
    report = ConformanceReport(f"scheduling policy {getattr(policy, 'name', type(policy).__name__)}")
    if not isinstance(getattr(policy, "name", None), str):
        report.problems.append("policy must have a str 'name' (it is recorded with every run)")
    _policy_run(report, policy=policy)
    _check_describe(report, policy)
    return report


def check_context_policy(policy: Any) -> ConformanceReport:
    """Run the sample repo with fake agents and this ContextPolicy (called from
    several threads at once); any fallback is a problem."""
    report = ConformanceReport(f"context policy {getattr(policy, 'name', type(policy).__name__)}")
    if not isinstance(getattr(policy, "name", None), str):
        report.problems.append("policy must have a str 'name' (it is recorded with every run)")
    _policy_run(report, context_policy=policy, max_concurrency=4)
    _check_describe(report, policy)
    return report


__all__ = [
    "ConformanceReport", "check_context_policy", "check_reducer", "check_scheduling_policy", "check_store",
    "check_worker", "check_writer", "sample_index",
]
