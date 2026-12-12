"""Agent contracts: worker, writer and reducer.

Agents are SYNCHRONOUS callables. The executor runs them on a thread pool, so
agent implementers never deal with asyncio. Each call returns an
``AgentOutput`` (value + usage) or raises one of the ``AgentError`` subclasses
below; the orchestrator's retry / failure handling keys off the error class.

Real implementations (LLM prompts, LM Studio / vLLM clients) are owned by the
worker/writer authors. ``madoc.testing.fakes`` has deterministic fakes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, TypeVar

from madoc.contracts.repo import ComponentRecord

T = TypeVar("T")


# --------------------------------------------------------------------------- errors


class AgentError(Exception):
    """Base class. Subclass decides how the orchestrator reacts."""


class TransientAgentError(AgentError):
    """Server hiccup, timeout, connection reset. Retried with backoff."""


class InvalidOutputError(AgentError):
    """Output did not parse / validate (bad JSON, schema mismatch). Retried."""


class ContextOverflowError(AgentError):
    """The model rejected the prompt as too long. NOT retried as-is: the
    orchestrator shrinks context once, then reports CONTEXT_LIMIT."""


class FatalAgentError(AgentError):
    """Unrecoverable for this task (e.g. model refused). Not retried."""


# --------------------------------------------------------------------------- shared


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    latency_s: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.llm_calls + other.llm_calls,
            self.latency_s + other.latency_s,
        )


@dataclass(frozen=True)
class AgentOutput(Generic[T]):
    value: T
    usage: Usage = Usage()


ContextKind = Literal[
    "target_source",  # source of the thing being analysed / documented
    "target_metadata",  # static metadata of the target(s), rendered as text
    "component_semantics",  # one component record from a semantic artifact
    "file_purpose",  # the purpose line of a file artifact
    "peer_source",  # source of a component in the same cycle group (no artifact yet)
    "dependency_source",  # raw dependency file source (Baseline 2 only)
    "reduced",  # output of the reducer
    "file_artifact",  # a whole file artifact the agent looked up (context_owner="agent" only)
]


@dataclass(frozen=True)
class ContextItem:
    """One unit of context. ``ref`` identifies where it came from (a
    component_id or file_id) and is what retrieval evaluation compares."""

    kind: ContextKind
    ref: str
    text: str
    tier: int  # 0 = mandatory, higher = more optional


# --------------------------------------------------------------------------- artifacts


@dataclass(frozen=True)
class ComponentSemantics:
    """Worker's explanation of one component. ``data`` is owned by the worker
    team (behavior, parameters, returns, exceptions, side_effects, ...)."""

    component_id: str
    data: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SemanticArtifact:
    """File-level semantic artifact (or a partial one from a chunk)."""

    file_id: str
    purpose: str
    components: tuple[ComponentSemantics, ...] = ()
    uncertainties: tuple[str, ...] = ()
    partial: bool = False  # True for chunk outputs
    chunk_index: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)  # orchestrator flags, e.g. missing components

    def component(self, component_id: str) -> ComponentSemantics | None:
        for c in self.components:
            if c.component_id == component_id:
                return c
        return None


# --------------------------------------------------------------------------- requests


@dataclass(frozen=True)
class ChunkSpec:
    """A slice of one file. ``line_ranges`` are 1-based inclusive ranges of the
    cleaned source, in order; the module preamble and (for split classes) the
    class header are repeated in every chunk that needs them."""

    file_id: str
    index: int
    count: int
    line_ranges: tuple[tuple[int, int], ...]
    target_component_ids: tuple[str, ...]
    oversized: bool = False  # a single unit that cannot fit the budget


@dataclass(frozen=True)
class WorkerRequest:
    task_id: str
    file_id: str
    target_component_ids: tuple[str, ...]  # what the worker must explain
    components: Mapping[str, ComponentRecord]  # static metadata for the targets
    context: tuple[ContextItem, ...]  # selected by the orchestrator, budget-checked
    chunk: ChunkSpec | None = None
    missing_dependencies: tuple[str, ...] = ()  # file_ids whose artifacts are unavailable (failed)
    # context_owner="agent": the dependency artifacts this task may read, by file_id.
    # The agent builds its own prompt from them; ``context`` is then empty. Lookups
    # are recorded in the attempt's manifest. Empty in the default (orchestrator) mode.
    artifacts: Mapping[str, SemanticArtifact] = field(default_factory=dict)


@dataclass(frozen=True)
class WriterRequest:
    task_id: str
    component_id: str
    component: ComponentRecord
    context: tuple[ContextItem, ...]
    missing_dependencies: tuple[str, ...] = ()
    artifacts: Mapping[str, SemanticArtifact] = field(default_factory=dict)  # see WorkerRequest


@dataclass(frozen=True)
class DocstringResult:
    component_id: str
    docstring: str  # body text only, no surrounding triple quotes


@dataclass(frozen=True)
class ReduceRequest:
    task_id: str
    target_ref: str  # component_id or file_id the context is for
    items: tuple[ContextItem, ...]  # what must be compressed
    budget_tokens: int  # reducer output must fit in this


# --------------------------------------------------------------------------- protocols


class WorkerAgent(Protocol):
    def analyze(self, request: WorkerRequest) -> AgentOutput[SemanticArtifact]: ...


class WriterAgent(Protocol):
    def write(self, request: WriterRequest) -> AgentOutput[DocstringResult]: ...


class ReducerAgent(Protocol):
    def reduce(self, request: ReduceRequest) -> AgentOutput[tuple[ContextItem, ...]]: ...


@dataclass(frozen=True)
class Agents:
    worker: WorkerAgent
    writer: WriterAgent
    reducer: ReducerAgent | None = None  # None => no LLM reduction; overflow goes straight to CONTEXT_LIMIT
