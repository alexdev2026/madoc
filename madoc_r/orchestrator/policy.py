"""The choices that the scheduler leaves to a policy, and the fixed rule.

The scheduler (orchestrator/scheduler.py) enforces every hard rule itself: a
task only starts once what it needs is finished, no more tasks run than there
are slots, and every free worker slot is filled. A policy is only asked when
there is a real choice:

- Which ready worker tasks to start, when more are ready than slots are free.
- How many components to put in each part of a large file.
- Whether to ask once more for components that a worker left out, or to
  accept the record without them.

Writer tasks have no choice to make. They use their own model and slots, and
start as soon as their records exist.

FixedPolicy makes these choices by a simple rule. MADoc-R's reasoning policy
(orchestrator/reasoning.py) falls back to it.
"""

from dataclasses import dataclass
from typing import Protocol

from agents.chunker import MAX_COMPONENTS
from storage.database import AgentCall, Decision

# The part sizes that a policy can choose for a large file. A smaller part
# gives shorter replies, which leave out fewer components but need more
# requests.
PART_SIZES = (MAX_COMPONENTS, 8)
DEFAULT_PART_SIZE = MAX_COMPONENTS
# For the last try at components that are still missing.
RETRY_PART_SIZE = 4


@dataclass(frozen=True)
class WorkerOption:
    task_id: str
    paths: tuple[str, ...]  # The files it explains.
    components: int
    tokens: int
    level: int  # In the dependency graph. 0 if it needs nothing.
    waiting_workers: int  # Unfinished worker tasks that wait for it.
    waiting_writers: int  # Unfinished writer tasks that wait for it.
    chain: int  # Worker tasks that must then run one after another.
    part_sizes: tuple[int, ...]  # Empty if the size makes no difference.


@dataclass(frozen=True)
class ScheduleView:
    free_slots: int
    options: tuple[WorkerOption, ...]
    running_workers: tuple[WorkerOption, ...]
    finished_workers: int
    total_workers: int
    finished_writers: int
    running_writers: int
    ready_writers: int
    total_writers: int

    @property
    def to_start(self) -> int:
        return min(self.free_slots, len(self.options))


@dataclass(frozen=True)
class ScheduleChoice:
    starts: tuple[tuple[str, int], ...]  # Task ID and part size, in order.


@dataclass(frozen=True)
class FailureView:
    path: str
    components: int
    missing: tuple[str, ...]  # Names of the components without a record.
    errors: tuple[str, ...]
    writers_using_missing: int  # Unfinished writer tasks that use them.
    waiting_workers: int  # Unfinished worker tasks that wait for this file.
    waiting_writers: int  # Unfinished writer tasks that wait for this file.


@dataclass(frozen=True)
class FailureChoice:
    retry: bool


class Policy(Protocol):
    name: str

    def schedule(
        self, view: ScheduleView, log: list[AgentCall]
    ) -> tuple[ScheduleChoice, Decision | None]:
        """Choose. Return a Decision to save if the choice is to be recorded."""
        ...

    def failure(
        self, view: FailureView, log: list[AgentCall]
    ) -> tuple[FailureChoice, Decision | None]: ...


class FixedPolicy:
    """Graph order, then the tasks that the most others wait for. Default part
    size. Always ask once more for missing components."""

    name = "fixed"

    def schedule(
        self, view: ScheduleView, log: list[AgentCall]
    ) -> tuple[ScheduleChoice, Decision | None]:
        return fixed_schedule(view), None

    def failure(
        self, view: FailureView, log: list[AgentCall]
    ) -> tuple[FailureChoice, Decision | None]:
        return fixed_failure(view), None


def fixed_schedule(view: ScheduleView) -> ScheduleChoice:
    ranked = sorted(
        view.options,
        key=lambda item: (
            item.level,
            -(item.waiting_workers + item.waiting_writers),
            _number(item.task_id),
        ),
    )
    return ScheduleChoice(
        tuple((item.task_id, DEFAULT_PART_SIZE) for item in ranked[: view.to_start])
    )


def fixed_failure(view: FailureView) -> FailureChoice:
    return FailureChoice(retry=True)


def _number(task_id: str) -> int:
    return int(task_id[1:])
