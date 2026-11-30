"""OrchestratorCore: the task state machine. Shared by MADoc-D and MADoc-R.

The core owns ALL task state and enforces the plan's dependency rules. It does
no I/O and calls no agents. A scheduling policy (deterministic or LLM) only
proposes which READY tasks to start; the core refuses anything illegal.

States:
    PENDING -> READY -> RUNNING -> SUCCEEDED
                  ^         |----> READY            (retryable error, attempts left)
                  |         |----> FAILED           (attempts exhausted / fatal)
                  |         '----> CONTEXT_LIMIT    (ContextLimitReached / ContextOverflowError)
    PENDING -> BLOCKED   (policy "block": a prerequisite failed)
    PENDING/READY -> SKIPPED   (policy "stop": something failed; run winds down)

Failure-terminal = FAILED, CONTEXT_LIMIT, BLOCKED, SKIPPED.

Readiness: a PENDING task becomes READY when every dependency is terminal and
  * policy "degrade": (any terminal status is fine), or
  * policy "block"/"stop": every dependency SUCCEEDED.
  Under "block", a task with a failure-terminal dependency becomes BLOCKED
  (and so, transitively, do its dependents).
  Under "stop", the first failure-terminal task moves every PENDING/READY task
  to SKIPPED and sets ``stopped``; RUNNING tasks finish normally and their
  results are kept, but nothing new becomes READY.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from madoc.orchestration.config import OrchestratorConfig
from madoc.orchestration.plan import Plan, Task


class TaskStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CONTEXT_LIMIT = "context_limit"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


TERMINAL = frozenset({TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.CONTEXT_LIMIT,
                      TaskStatus.BLOCKED, TaskStatus.SKIPPED})
FAILURE_TERMINAL = TERMINAL - {TaskStatus.SUCCEEDED}


@dataclass(frozen=True)
class TaskState:
    status: TaskStatus
    attempts: int = 0  # number of times start() was called (minus interrupted ones on resume)
    last_error: str | None = None  # "ErrorClass: message"


class OrchestratorCore:
    def __init__(
        self,
        plan: Plan,
        config: OrchestratorConfig,
        initial: Mapping[str, TaskState] | None = None,
    ) -> None:
        """Fresh run: every task PENDING, then readiness computed.

        Resume (``initial`` given, e.g. from the journal): states are restored;
        any RUNNING task (interrupted mid-attempt) becomes PENDING with
        ``attempts`` decremented by one (min 0); then readiness is recomputed.
        Task ids in ``initial`` that are not in the plan raise ValueError;
        plan tasks missing from ``initial`` start PENDING. The failure policy is
        applied to the restored states (e.g. under "stop", a restored
        failure-terminal task sets ``stopped`` and skips everything PENDING/READY;
        under "block", PENDING tasks behind a failure become BLOCKED), so a
        resumed core can always reach ``is_finished()``.
        """
        raise NotImplementedError

    # ---- queries ---------------------------------------------------------
    @property
    def plan(self) -> Plan:
        raise NotImplementedError

    @property
    def stopped(self) -> bool:
        raise NotImplementedError

    def status(self, task_id: str) -> TaskStatus:
        raise NotImplementedError

    def state(self, task_id: str) -> TaskState:
        raise NotImplementedError

    def ready_tasks(self) -> list[Task]:
        """READY tasks sorted by ``Task.priority``."""
        raise NotImplementedError

    def running_tasks(self) -> list[str]:
        raise NotImplementedError

    def is_finished(self) -> bool:
        """True when no task is PENDING, READY or RUNNING."""
        raise NotImplementedError

    def counts(self) -> dict[TaskStatus, int]:
        """Count of tasks per status (every status present, zeros included)."""
        raise NotImplementedError

    def snapshot(self) -> dict[str, TaskState]:
        raise NotImplementedError

    # ---- transitions -----------------------------------------------------
    def start(self, task_id: str) -> None:
        """READY -> RUNNING, attempts += 1. Anything else: IllegalTransition."""
        raise NotImplementedError

    def succeed(self, task_id: str) -> list[str]:
        """RUNNING -> SUCCEEDED. Returns task_ids that became READY, sorted by priority.
        Not RUNNING: IllegalTransition."""
        raise NotImplementedError

    def fail(self, task_id: str, error: BaseException) -> TaskStatus:
        """Record a failed attempt of a RUNNING task; returns the new status.

        * TransientAgentError / InvalidOutputError: READY if attempts < max_attempts,
          else FAILED.
        * ContextLimitReached / ContextOverflowError: CONTEXT_LIMIT.
        * FatalAgentError or any other exception: FAILED.
        * Once ``stopped`` is set, retryable errors are not retried: FAILED.
        Then apply the failure policy if the new status is failure-terminal.
        Not RUNNING: IllegalTransition.
        """
        raise NotImplementedError

    def reset_failed(self) -> list[str]:
        """For ``resume(retry_failed=True)``: every failure-terminal task goes back
        to PENDING with attempts=0 and last_error=None, ``stopped`` is cleared,
        readiness is recomputed. Returns the reset task_ids (sorted)."""
        raise NotImplementedError

    def reset(self, task_id: str) -> None:
        """Force one SUCCEEDED task back to PENDING (attempts=0, last_error=None),
        e.g. when resume finds its artifact missing from the store. Dependents
        that are READY go back to PENDING; terminal dependents are left alone
        (their outputs already exist). Readiness is then recomputed.
        Not SUCCEEDED: IllegalTransition."""
        raise NotImplementedError
