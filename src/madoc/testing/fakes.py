"""Deterministic fake agents for orchestrator tests (no LLM, no network).

Scripting: ``script[task_id]`` is a list consumed one entry per call for that
task. An entry is an exception instance (raised), ``None`` (normal output), or
a callable ``(request) -> AgentOutput`` (custom output). Once a task's list is
exhausted every further call succeeds normally.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from madoc.contracts.agents import (
    AgentOutput,
    ComponentSemantics,
    ContextItem,
    DocstringResult,
    ReduceRequest,
    SemanticArtifact,
    Usage,
    WorkerRequest,
    WriterRequest,
)
from madoc.contracts.store import InMemoryArtifactStore
from madoc.contracts.tokens import HeuristicTokenCounter, TokenCounter

ScriptEntry = BaseException | None | Callable[[Any], AgentOutput]


class SimulatedCrash(BaseException):
    """Stands in for the process dying (KeyboardInterrupt, OOM kill). Not an
    Exception subclass, so the executor must not swallow it."""


class ConcurrencyTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.current = 0
        self.max_seen = 0

    def __enter__(self) -> ConcurrencyTracker:
        with self._lock:
            self.current += 1
            self.max_seen = max(self.max_seen, self.current)
        return self

    def __exit__(self, *exc: object) -> None:
        with self._lock:
            self.current -= 1


@dataclass
class CallRecord:
    task_id: str
    request: Any
    store_file_ids: tuple[str, ...]  # artifacts present in the store when the call began
    started: float
    finished: float = 0.0
    outcome: str = ""  # "ok" | exception class name


class _ScriptedAgent:
    def __init__(
        self,
        script: Mapping[str, list[ScriptEntry]] | None = None,
        *,
        store: InMemoryArtifactStore | None = None,
        delay_s: float = 0.0,
        tracker: ConcurrencyTracker | None = None,
    ) -> None:
        self._script = {k: list(v) for k, v in (script or {}).items()}
        self._store = store
        self._delay_s = delay_s
        self.tracker = tracker or ConcurrencyTracker()
        self._lock = threading.Lock()
        self.calls: list[CallRecord] = []

    def _next(self, task_id: str) -> ScriptEntry:
        with self._lock:
            entries = self._script.get(task_id)
            return entries.pop(0) if entries else None

    def _run(self, task_id: str, request: Any, normal: Callable[[], AgentOutput]) -> AgentOutput:
        rec = CallRecord(task_id, request,
                         tuple(self._store.file_ids()) if self._store else (), time.monotonic())
        with self._lock:
            self.calls.append(rec)
        with self.tracker:
            try:
                if self._delay_s:
                    time.sleep(self._delay_s)
                entry = self._next(task_id)
                if isinstance(entry, BaseException):
                    raise entry
                out = entry(request) if callable(entry) else normal()
                rec.outcome = "ok"
                return out
            except BaseException as e:
                rec.outcome = type(e).__name__
                raise
            finally:
                rec.finished = time.monotonic()

    def calls_for(self, task_id: str) -> list[CallRecord]:
        with self._lock:
            return [c for c in self.calls if c.task_id == task_id]

    def task_ids(self) -> list[str]:
        with self._lock:
            return [c.task_id for c in self.calls]


def _usage_for(items: tuple[ContextItem, ...], output_tokens: int) -> Usage:
    return Usage(input_tokens=sum(len(i.text) for i in items) // 3, output_tokens=output_tokens, llm_calls=1)


class FakeWorker(_ScriptedAgent):
    """Returns an artifact covering exactly the requested targets. (What flowed
    where is visible in ``calls[i].request.context``.)"""

    def analyze(self, request: WorkerRequest) -> AgentOutput[SemanticArtifact]:
        def normal() -> AgentOutput[SemanticArtifact]:
            comps = tuple(
                ComponentSemantics(cid, {"behavior": f"Behavior of {cid}", "n_context_items": len(request.context)})
                for cid in request.target_component_ids
            )
            chunk = request.chunk
            art = SemanticArtifact(
                file_id=request.file_id,
                purpose=f"Purpose of {request.file_id}" + (f" (chunk {chunk.index})" if chunk else ""),
                components=comps,
                partial=chunk is not None,
                chunk_index=chunk.index if chunk else None,
            )
            return AgentOutput(art, _usage_for(request.context, 50))

        return self._run(request.task_id, request, normal)


class FakeWriter(_ScriptedAgent):
    def write(self, request: WriterRequest) -> AgentOutput[DocstringResult]:
        def normal() -> AgentOutput[DocstringResult]:
            q = request.component.qualname
            return AgentOutput(DocstringResult(request.component_id, f"Docstring for {q}."),
                               _usage_for(request.context, 20))

        return self._run(request.task_id, request, normal)


class FakeReducer(_ScriptedAgent):
    """Concatenates and truncates to fit the budget (per ``counter``). With
    ``overshoot=True`` it returns twice the budget, to test the guard."""

    def __init__(self, *args: Any, counter: TokenCounter | None = None, overshoot: bool = False, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self._counter = counter or HeuristicTokenCounter()
        self._overshoot = overshoot

    def reduce(self, request: ReduceRequest) -> AgentOutput[tuple[ContextItem, ...]]:
        def normal() -> AgentOutput[tuple[ContextItem, ...]]:
            joined = "\n".join(f"[{i.ref}] {i.text}" for i in request.items)
            limit = request.budget_tokens * (2 if self._overshoot else 1)
            text = joined
            while text and self._counter.count(text) > limit:
                text = text[: max(0, int(len(text) * 0.9) - 1)]
            if self._overshoot:
                text = (text + " ") * 2 if text else "x" * (limit * 4)
            item = ContextItem("reduced", request.target_ref, text, 1)
            return AgentOutput((item,), _usage_for(request.items, self._counter.count(text)))

        return self._run(request.task_id, request, normal)


class CrashAfter:
    """Wraps a fake agent; the (n+1)-th call raises SimulatedCrash before the
    wrapped agent runs. Exposes the same method as the wrapped agent."""

    def __init__(self, agent: Any, n_calls: int) -> None:
        self._agent = agent
        self._remaining = n_calls
        self._lock = threading.Lock()

    def _tick(self) -> None:
        with self._lock:
            if self._remaining <= 0:
                raise SimulatedCrash("simulated process death")
            self._remaining -= 1

    def analyze(self, request: WorkerRequest) -> AgentOutput[SemanticArtifact]:
        self._tick()
        return self._agent.analyze(request)

    def write(self, request: WriterRequest) -> AgentOutput[DocstringResult]:
        self._tick()
        return self._agent.write(request)


@dataclass
class FakeAgentsBundle:
    """Convenience: fakes sharing one store and one concurrency tracker."""

    store: InMemoryArtifactStore = field(default_factory=InMemoryArtifactStore)
    tracker: ConcurrencyTracker = field(default_factory=ConcurrencyTracker)
    worker_script: dict[str, list[ScriptEntry]] = field(default_factory=dict)
    writer_script: dict[str, list[ScriptEntry]] = field(default_factory=dict)
    reducer_script: dict[str, list[ScriptEntry]] = field(default_factory=dict)
    delay_s: float = 0.0

    def __post_init__(self) -> None:
        self.worker = FakeWorker(self.worker_script, store=self.store, delay_s=self.delay_s, tracker=self.tracker)
        self.writer = FakeWriter(self.writer_script, store=self.store, delay_s=self.delay_s, tracker=self.tracker)
        self.reducer = FakeReducer(self.reducer_script, store=self.store, tracker=self.tracker)

    def agents(self, *, with_reducer: bool = True):
        from madoc.contracts.agents import Agents

        return Agents(worker=self.worker, writer=self.writer, reducer=self.reducer if with_reducer else None)
