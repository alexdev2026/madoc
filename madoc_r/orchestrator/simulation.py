"""Workers and writers that only pretend to run, on a simulated clock.

This lets the orchestrator be checked on a real plan without loading the worker
and writer models: each task "takes" a time based on its size, and failures can
be made to happen on purpose. Time spent by the orchestrator itself (for example
waiting for Qwen) is added to the clock, so its cost shows in the total.
"""

import heapq
import math
import random
from dataclasses import dataclass, field

from orchestrator.agent import Event, RetryDone, WorkerDone, WriterDone
from orchestrator.tasks import Plan


@dataclass(frozen=True)
class Faults:
    """How often each kind of failure happens."""

    worker_missing: float = 0.0  # A file comes back with components missing.
    retry_missing: float = 0.0  # A retry still leaves one missing.
    worker_error: float = 0.0  # A worker task fails outright.
    writer_error: float = 0.0  # A writer gives no usable docstring.


@dataclass
class SimulatedExecutor:
    plan: Plan
    faults: Faults = Faults()
    seed: int = 0
    # Seconds, roughly as measured on itsdangerous with Gemma 4 E4B and E2B.
    seconds_per_part: float = 20.0
    seconds_per_1k_tokens: float = 15.0
    writer_seconds: float = 8.0
    retry_seconds: float = 20.0
    clock: float = 0.0
    started: dict[str, int] = field(default_factory=dict)  # Starts of each task.

    def __post_init__(self) -> None:
        self._random = random.Random(self.seed)
        self._queue: list[tuple[float, int, Event]] = []
        self._count = 0

    def _schedule(self, seconds: float, event: Event) -> None:
        self._count += 1
        heapq.heappush(self._queue, (self.clock + seconds, self._count, event))

    def start_worker(self, task_id: str, part_size: int) -> None:
        self.started[task_id] = self.started.get(task_id, 0) + 1
        task = self.plan.workers[task_id]
        seconds = 0.0
        missing: dict[str, tuple[str, ...]] = {}
        for file_id in task.group.file_ids:
            components = [
                item.component_id
                for item in self.plan.metadata[file_id].components
                if not getattr(item, "is_overload", False)
            ]
            parts = max(1, math.ceil(len(components) / part_size))
            seconds += parts * self.seconds_per_part
            if components and self._random.random() < self.faults.worker_missing:
                count = self._random.randint(1, min(3, len(components)))
                missing[file_id] = tuple(self._random.sample(components, count))
        seconds += task.tokens / 1000 * self.seconds_per_1k_tokens
        if self._random.random() < self.faults.worker_error:
            self._schedule(seconds / 2, WorkerDone(task_id, error="the model stopped replying"))
        else:
            self._schedule(seconds, WorkerDone(task_id, missing))

    def start_retry(self, file_id: str) -> None:
        self.started[file_id] = self.started.get(file_id, 0) + 1
        still = ()
        if self._random.random() < self.faults.retry_missing:
            still = (f"{file_id}::still_missing",)
        self._schedule(self.retry_seconds, RetryDone(file_id, still))

    def start_writer(self, task_id: str) -> None:
        self.started[task_id] = self.started.get(task_id, 0) + 1
        if self._random.random() < self.faults.writer_error:
            self._schedule(
                self.writer_seconds, WriterDone(task_id, False, "the reply was code")
            )
        else:
            self._schedule(self.writer_seconds, WriterDone(task_id, True))

    def next_events(self) -> list[Event]:
        if not self._queue:
            raise RuntimeError("next_events was called with nothing running")
        # Wait for the next one, then take everything that finished by then.
        self.clock = max(self.clock, self._queue[0][0])
        events = []
        while self._queue and self._queue[0][0] <= self.clock:
            events.append(heapq.heappop(self._queue)[2])
        return events

    def elapsed(self, seconds: float) -> None:
        self.clock += seconds

    def file_final(self, file_id: str) -> None:
        pass
