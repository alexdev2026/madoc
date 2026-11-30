"""Decision policies: the seam where MADoc-R plugs in.

MADoc-D uses ``DeterministicPolicy`` and the deterministic ``context.select``.
MADoc-R supplies its own ``SchedulingPolicy`` and/or ``ContextPolicy``. The
executor wraps them in ``Guarded*`` so every LLM decision is validated and an
invalid one (or an exception) falls back to the deterministic choice for that
step only. This is the "backup" working at decision granularity: MADoc-R can
never stall or corrupt a run, and the fallback rate is itself a result.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from madoc.contracts.agents import ContextItem
from madoc.contracts.tokens import TokenCounter
from madoc.orchestration.core import TaskStatus
from madoc.orchestration.plan import Task


class StateView(Protocol):
    def status(self, task_id: str) -> TaskStatus: ...
    def counts(self) -> dict[TaskStatus, int]: ...


class SchedulingPolicy(Protocol):
    name: str

    def select(self, ready: Sequence[Task], slots: int, view: StateView) -> Sequence[str]:
        """Choose up to ``slots`` task_ids from ``ready`` (already priority-sorted)."""
        ...


class ContextPolicy(Protocol):
    name: str

    def select(self, task: Task, candidates: Sequence[ContextItem], budget_tokens: int) -> Sequence[ContextItem]:
        """Choose a subset of ``candidates`` that fits ``budget_tokens``."""
        ...


class DeterministicPolicy:
    name = "deterministic"

    def select(self, ready: Sequence[Task], slots: int, view: StateView) -> Sequence[str]:
        """The first ``slots`` ready tasks, in priority order."""
        raise NotImplementedError


def is_valid_schedule(selection: Sequence[str], ready: Sequence[Task], slots: int) -> bool:
    """Valid iff: every id is in ``ready``, no duplicates, len <= slots, and
    non-empty whenever ``ready`` and ``slots`` are both non-empty (a policy may
    not idle the run)."""
    raise NotImplementedError


def is_valid_context(choice: Sequence[ContextItem], candidates: Sequence[ContextItem],
                     budget_tokens: int, counter: TokenCounter) -> bool:
    """Valid iff: every chosen item equals some candidate, no duplicates, every
    tier-0 candidate is chosen, and the total token count fits the budget."""
    raise NotImplementedError


class GuardedSchedulingPolicy:
    """Wraps ``primary``; on exception or invalid output uses DeterministicPolicy
    for that step and increments ``fallbacks``."""

    def __init__(self, primary: SchedulingPolicy) -> None:
        raise NotImplementedError

    @property
    def fallbacks(self) -> int:
        raise NotImplementedError

    def select(self, ready: Sequence[Task], slots: int, view: StateView) -> list[str]:
        raise NotImplementedError


class GuardedContextPolicy:
    """Wraps ``primary``; on exception or invalid output returns ``None`` so the
    caller uses deterministic ``context.select``; increments ``fallbacks``."""

    def __init__(self, primary: ContextPolicy, counter: TokenCounter) -> None:
        raise NotImplementedError

    @property
    def fallbacks(self) -> int:
        raise NotImplementedError

    def select(self, task: Task, candidates: Sequence[ContextItem], budget_tokens: int) -> list[ContextItem] | None:
        raise NotImplementedError
