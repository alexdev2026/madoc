"""Decision policies: the seam where MADoc-R plugs in.

MADoc-D uses ``DeterministicPolicy`` and the deterministic ``context.select``.
MADoc-R supplies its own ``SchedulingPolicy`` and/or ``ContextPolicy``. The
executor wraps them in ``Guarded*`` so every LLM decision is validated and an
invalid one (or an exception) falls back to the deterministic choice for that
step only. This is the "backup" working at decision granularity: MADoc-R can
never stall or corrupt a run, and the fallback rate is itself a result.
"""

from __future__ import annotations

import threading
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
    """Called from executor pool THREADS (it may be a slow LLM call), possibly
    concurrently for different tasks: implementations must be thread-safe."""

    name: str

    def select(self, task: Task, candidates: Sequence[ContextItem], budget_tokens: int) -> Sequence[ContextItem]:
        """Choose a subset of ``candidates`` that fits ``budget_tokens``."""
        ...


class DeterministicPolicy:
    name = "deterministic"

    def select(self, ready: Sequence[Task], slots: int, view: StateView) -> Sequence[str]:
        """The first ``slots`` ready tasks, in priority order."""
        return [t.task_id for t in ready[:max(0, slots)]]


def is_valid_schedule(selection: Sequence[str], ready: Sequence[Task], slots: int) -> bool:
    """Valid iff: every id is in ``ready``, no duplicates, len <= slots, and
    non-empty whenever ``ready`` and ``slots`` are both non-empty (a policy may
    not idle the run)."""
    ids = {t.task_id for t in ready}
    sel = list(selection)
    if len(sel) != len(set(sel)) or len(sel) > slots or not all(s in ids for s in sel):
        return False
    return bool(sel) or not (ready and slots > 0)


def is_valid_context(choice: Sequence[ContextItem], candidates: Sequence[ContextItem],
                     budget_tokens: int, counter: TokenCounter) -> bool:
    """Valid iff: every chosen item equals some candidate, no duplicates, every
    tier-0 candidate is chosen, and the total token count fits the budget."""
    chosen = list(choice)
    cands = list(candidates)
    if any(c not in cands for c in chosen) or len(chosen) != len(set(chosen)):
        return False
    if any(c.tier == 0 and c not in chosen for c in cands):
        return False
    return sum(counter.count(c.text) for c in chosen) <= budget_tokens


class GuardedSchedulingPolicy:
    """Wraps ``primary``; on exception or invalid output uses DeterministicPolicy
    for that step and increments ``fallbacks``."""

    def __init__(self, primary: SchedulingPolicy) -> None:
        self.primary = primary
        self._fallback = DeterministicPolicy()
        self._fallbacks = 0
        self.decisions = 0

    @property
    def fallbacks(self) -> int:
        return self._fallbacks

    def select(self, ready: Sequence[Task], slots: int, view: StateView) -> list[str]:
        self.decisions += 1
        try:
            choice = list(self.primary.select(ready, slots, view))
            if is_valid_schedule(choice, ready, slots):
                return choice
        except Exception:  # noqa: BLE001 - any policy bug falls back; BaseExceptions propagate
            pass
        self._fallbacks += 1
        return list(self._fallback.select(ready, slots, view))


class GuardedContextPolicy:
    """Wraps ``primary``; on exception or invalid output returns ``None`` so the
    caller uses deterministic ``context.select``; increments ``fallbacks``."""

    def __init__(self, primary: ContextPolicy, counter: TokenCounter) -> None:
        self.primary = primary
        self._counter = counter
        self._fallbacks = 0
        self._decisions = 0
        self._lock = threading.Lock()  # select() runs on pool threads

    @property
    def fallbacks(self) -> int:
        with self._lock:
            return self._fallbacks

    @property
    def decisions(self) -> int:
        with self._lock:
            return self._decisions

    def select(self, task: Task, candidates: Sequence[ContextItem], budget_tokens: int) -> list[ContextItem] | None:
        with self._lock:
            self._decisions += 1
        try:
            choice = list(self.primary.select(task, candidates, budget_tokens))
            if is_valid_context(choice, candidates, budget_tokens, self._counter):
                return choice
        except Exception:  # noqa: BLE001 - any policy bug falls back; BaseExceptions propagate
            pass
        with self._lock:
            self._fallbacks += 1
        return None
