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

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

from madoc.contracts.agents import ContextOverflowError, InvalidOutputError, TransientAgentError
from madoc.orchestration.config import OrchestratorConfig
from madoc.orchestration.errors import ContextLimitReached, IllegalTransition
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
        self._plan = plan
        self._config = config
        self._stopped = False
        self._states: dict[str, TaskState] = {}
        self._by_status: dict[TaskStatus, set[str]] = {s: set() for s in TaskStatus}
        self._changed: set[str] = set()
        self._dependents: dict[str, list[str]] = {tid: [] for tid in plan.tasks}
        for tid in sorted(plan.tasks):
            for d in plan.tasks[tid].depends_on:
                self._dependents[d].append(tid)

        initial = dict(initial or {})
        unknown = sorted(set(initial) - set(plan.tasks))
        if unknown:
            raise ValueError(f"tasks not in the plan: {unknown[:5]}")
        for tid in sorted(plan.tasks):
            st = initial.get(tid, TaskState(TaskStatus.PENDING))
            if st.status is TaskStatus.RUNNING:  # interrupted: the lost attempt does not count
                st = TaskState(TaskStatus.PENDING, max(0, st.attempts - 1), st.last_error)
            elif st.status is TaskStatus.READY:  # readiness is recomputed below
                st = TaskState(TaskStatus.PENDING, st.attempts, st.last_error)
            self._set(tid, st)
        if config.failure_policy == "stop" and any(self._by_status[s] for s in FAILURE_TERMINAL):
            self._stop()
        self._settle(sorted(self._by_status[TaskStatus.PENDING]))

    # ---- queries ---------------------------------------------------------
    @property
    def plan(self) -> Plan:
        return self._plan

    @property
    def stopped(self) -> bool:
        return self._stopped

    def status(self, task_id: str) -> TaskStatus:
        return self._states[task_id].status

    def state(self, task_id: str) -> TaskState:
        return self._states[task_id]

    def ready_tasks(self) -> list[Task]:
        """READY tasks sorted by ``Task.priority``."""
        return self._by_priority(self._by_status[TaskStatus.READY])

    def running_tasks(self) -> list[str]:
        return sorted(self._by_status[TaskStatus.RUNNING])

    def is_finished(self) -> bool:
        """True when no task is PENDING, READY or RUNNING."""
        return not any(self._by_status[s] for s in (TaskStatus.PENDING, TaskStatus.READY, TaskStatus.RUNNING))

    def counts(self) -> dict[TaskStatus, int]:
        """Count of tasks per status (every status present, zeros included)."""
        return {s: len(self._by_status[s]) for s in TaskStatus}

    def snapshot(self) -> dict[str, TaskState]:
        return dict(sorted(self._states.items()))

    def take_changes(self) -> list[str]:
        """Task ids whose state changed since the last call (sorted), for journaling."""
        out = sorted(self._changed)
        self._changed.clear()
        return out

    # ---- transitions -----------------------------------------------------
    def start(self, task_id: str) -> None:
        """READY -> RUNNING, attempts += 1. Anything else: IllegalTransition."""
        st = self._require(task_id, TaskStatus.READY, "start")
        self._set(task_id, TaskState(TaskStatus.RUNNING, st.attempts + 1, st.last_error))

    def succeed(self, task_id: str) -> list[str]:
        """RUNNING -> SUCCEEDED. Returns task_ids that became READY, sorted by priority.
        Not RUNNING: IllegalTransition."""
        st = self._require(task_id, TaskStatus.RUNNING, "succeed")
        self._set(task_id, TaskState(TaskStatus.SUCCEEDED, st.attempts, None))
        return [t.task_id for t in self._by_priority(self._settle(self._dependents[task_id]))]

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
        st = self._require(task_id, TaskStatus.RUNNING, "fail")
        message = f"{type(error).__name__}: {error}"
        if isinstance(error, (ContextLimitReached, ContextOverflowError)):
            new = TaskStatus.CONTEXT_LIMIT
        elif isinstance(error, (TransientAgentError, InvalidOutputError)):
            retry = st.attempts < self._config.max_attempts and not self._stopped
            new = TaskStatus.READY if retry else TaskStatus.FAILED
        else:
            new = TaskStatus.FAILED
        self._set(task_id, TaskState(new, st.attempts, message))
        if new in FAILURE_TERMINAL:
            if self._config.failure_policy == "stop":
                self._stop()
            else:
                self._settle(self._dependents[task_id])
        return new

    def reset_failed(self) -> list[str]:
        """For ``resume(retry_failed=True)``: every failure-terminal task goes back
        to PENDING with attempts=0 and last_error=None, ``stopped`` is cleared,
        readiness is recomputed. Returns the reset task_ids (sorted)."""
        reset = sorted(t for s in FAILURE_TERMINAL for t in self._by_status[s])
        for tid in reset:
            self._set(tid, TaskState(TaskStatus.PENDING))
        self._stopped = False
        self._settle(sorted(self._by_status[TaskStatus.PENDING]))
        return reset

    def reset(self, task_id: str) -> None:
        """Force one SUCCEEDED task back to PENDING (attempts=0, last_error=None),
        e.g. when resume finds its artifact missing from the store. Dependents
        that are READY go back to PENDING; terminal dependents are left alone
        (their outputs already exist). Readiness is then recomputed.
        Not SUCCEEDED: IllegalTransition.

        Note: on a ``stopped`` core the reset task is SKIPPED, like every other
        task that is not yet done (see docs/review_notes.md b14)."""
        self._require(task_id, TaskStatus.SUCCEEDED, "reset")
        self._set(task_id, TaskState(TaskStatus.PENDING))
        demoted = [d for d in self._dependents[task_id] if self.status(d) is TaskStatus.READY]
        for d in demoted:
            st = self._states[d]
            self._set(d, TaskState(TaskStatus.PENDING, st.attempts, st.last_error))
        self._settle([task_id, *demoted])

    # ---- internals -------------------------------------------------------
    def _require(self, task_id: str, status: TaskStatus, action: str) -> TaskState:
        st = self._states.get(task_id)
        if st is None:
            raise IllegalTransition(f"{action}: unknown task {task_id!r}")
        if st.status is not status:
            raise IllegalTransition(f"{action}: {task_id} is {st.status.value}, expected {status.value}")
        return st

    def _set(self, task_id: str, state: TaskState) -> None:
        old = self._states.get(task_id)
        if old is not None:
            self._by_status[old.status].discard(task_id)
        self._states[task_id] = state
        self._by_status[state.status].add(task_id)
        self._changed.add(task_id)

    def _by_priority(self, task_ids: Iterable[str]) -> list[Task]:
        return sorted((self._plan.tasks[t] for t in task_ids), key=lambda t: t.priority)

    def _stop(self) -> None:
        self._stopped = True
        for tid in sorted(self._by_status[TaskStatus.PENDING] | self._by_status[TaskStatus.READY]):
            st = self._states[tid]
            self._set(tid, TaskState(TaskStatus.SKIPPED, st.attempts, st.last_error))

    def _settle(self, candidates: list[str]) -> list[str]:
        """Re-evaluate PENDING tasks in ``candidates`` (and, transitively, the
        dependents of any that become BLOCKED). Returns the ones now READY."""
        became_ready: list[str] = []
        stack = list(reversed(candidates))
        while stack:
            tid = stack.pop()
            st = self._states[tid]
            if st.status is not TaskStatus.PENDING:
                continue
            new = self._evaluate(tid)
            if new is TaskStatus.PENDING:
                continue
            self._set(tid, TaskState(new, st.attempts, st.last_error))
            if new is TaskStatus.READY:
                became_ready.append(tid)
            else:  # BLOCKED or SKIPPED: dependents may now be decided too
                stack.extend(reversed(self._dependents[tid]))
        return became_ready

    def _evaluate(self, task_id: str) -> TaskStatus:
        """New status for one PENDING task given its dependencies' states."""
        if self._stopped:
            return TaskStatus.SKIPPED
        deps = [self._states[d].status for d in self._plan.tasks[task_id].depends_on]
        policy = self._config.failure_policy
        if policy == "block" and any(d in FAILURE_TERMINAL for d in deps):
            return TaskStatus.BLOCKED
        if policy == "degrade":
            return TaskStatus.READY if all(d in TERMINAL for d in deps) else TaskStatus.PENDING
        return TaskStatus.READY if all(d is TaskStatus.SUCCEEDED for d in deps) else TaskStatus.PENDING
