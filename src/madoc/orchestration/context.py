"""Deterministic context selection for workers and writers.

This is the retrieval half of the orchestrator's job. Every dispatched task
gets a ``ContextManifest`` recording what was included, dropped and reduced;
retrieval evaluation (precision/recall vs. the parser) reads those manifests.

Tiers (0 = mandatory):
  Writer (madoc_d), target component c in file f:
    T0  target_source(c)       full source; for a CLASS whose source exceeds half
                               the writer budget, only its class header lines
        target_metadata(c)     compact JSON of the ComponentRecord
        component_semantics(c) c's record from f's artifact, if present
    T1  component_semantics of
          method c: its parent class; the parent's base classes (transitive);
                    the method c overrides = nearest same-named method found by a
                    breadth-first walk of the parent's bases (in ``bases`` order)
          class c:  its base classes (transitive); its direct children
          any c:    its direct callees (``calls``)
        Deduped, sorted by ref, never c itself.
    T2  file_purpose of f, then of each other file owning a T1 item (sorted)
    T3  component_semantics of callees at depth 2..config.writer_call_depth,
        sorted by (depth, ref), excluding anything already included
  Worker (madoc_d), file f (or one chunk of it):
    T0  target_source(f or chunk; ref = file_id or f"{file_id}#chunk{i}")
        target_metadata(f)     compact JSON of the target ComponentRecords
    T1  component_semantics of components the targets reference (calls/bases)
        in direct prerequisite files OUTSIDE f's group;
        peer_source of referenced components in OTHER files of f's group
    T2  file_purpose of each direct prerequisite file outside f's group (sorted)
    T3  remaining component_semantics of those files (sorted by ref)
  Files in the same cycle group NEVER see each other's artifacts, even if a
  peer happens to finish first: that would make context depend on timing.
  Baseline 1: T0 target_source(c) only.
  Baseline 2: T0 target_source(c) + dependency_source(g) for every file g reachable
    from f in the contracted graph (plus f itself if baseline2_include_own_file),
    ordered by (group_index, file_id). All tier 0: no dropping, no reduction.

Item text is produced ONLY by ``madoc.orchestration.render`` (pinned formats).

Missing artifacts (a prerequisite failed under the degrade policy) are skipped
and the file_id is recorded in ``missing_dependencies``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from madoc.contracts.agents import ContextItem, ReducerAgent, Usage
from madoc.contracts.repo import RepoIndex
from madoc.contracts.store import ArtifactStore
from madoc.contracts.tokens import TokenCounter
from madoc.orchestration.config import OrchestratorConfig
from madoc.orchestration.plan import Plan, Task


@dataclass(frozen=True)
class Candidates:
    items: tuple[ContextItem, ...]
    missing_dependencies: tuple[str, ...]  # sorted file_ids


@dataclass(frozen=True)
class Selection:
    items: tuple[ContextItem, ...]  # chosen, in tier order (stable within tier)
    dropped: tuple[ContextItem, ...]  # tier >= 2 items that did not fit
    to_reduce: tuple[ContextItem, ...]  # all tier-1 items, if tier 1 did not fit whole
    fits: bool  # False iff tier 0 alone exceeds the budget


@dataclass(frozen=True)
class ContextManifest:
    task_id: str
    included: tuple[tuple[str, str, int, int], ...]  # (kind, ref, tier, tokens)
    dropped: tuple[tuple[str, str, int], ...]  # (kind, ref, tier)
    reduced: bool
    reduction_ratio: float | None  # tokens after / tokens before, if reduced
    missing_dependencies: tuple[str, ...]
    total_tokens: int


@dataclass(frozen=True)
class PreparedContext:
    items: tuple[ContextItem, ...]
    manifest: ContextManifest
    usage: Usage  # reducer usage, if any


def writer_candidates(component_id: str, plan: Plan, index: RepoIndex, store: ArtifactStore,
                      config: OrchestratorConfig, counter: TokenCounter) -> Candidates:
    """Writer context candidates for ``plan.mode`` (madoc_d / baseline_1 / baseline_2),
    per the tier table in the module docstring."""
    raise NotImplementedError


def worker_candidates(task: Task, plan: Plan, index: RepoIndex, store: ArtifactStore) -> Candidates:
    """Worker context candidates for a worker task (chunked or not)."""
    raise NotImplementedError


def select(candidates: Sequence[ContextItem], budget_tokens: int, counter: TokenCounter) -> Selection:
    """Fit candidates to ``budget_tokens`` (sum of ``counter.count(item.text)``).

    1. Stable-sort by tier.
    2. Tier 0 must fit entirely, else ``fits=False`` (nothing else selected).
    3. Tier 1 is all-or-nothing: if it fits in what remains, include all of it;
       otherwise put all of it in ``to_reduce`` and drop every tier >= 2 item.
    4. Tiers >= 2: greedy in order; include an item if it fits, else drop it and
       keep going (a later, smaller item may still fit).
    """
    raise NotImplementedError


def prepare_context(
    task_id: str,
    candidates: Candidates,
    budget_tokens: int,
    counter: TokenCounter,
    reducer: ReducerAgent | None,
    allow_reduction: bool,
) -> PreparedContext:
    """select() then, if needed, reduce.

    * ``fits`` False -> raise ContextLimitReached.
    * ``to_reduce`` non-empty: if not allow_reduction or reducer is None -> raise
      ContextLimitReached. Otherwise call ``reducer.reduce(ReduceRequest(task_id,
      target_ref=task_id, items=to_reduce, budget_tokens=remaining))`` where
      remaining = budget - tier-0 tokens. If the returned items exceed
      ``remaining`` -> raise ContextLimitReached. AgentErrors from the reducer
      propagate unchanged (the task's normal retry handling applies).
    * Final items = tier 0 + (reduced output or tier 1) + selected tiers >= 2.
    * Manifest records everything (reduction_ratio = after/before tokens of the
      reduced set).
    """
    raise NotImplementedError
