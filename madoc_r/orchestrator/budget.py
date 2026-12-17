"""Keep the memory used by requests to all models within a limit.

The models share one GPU and 48 GB of memory. In the Phase 2 spike, two long
prompts read at the same time made the Mac swap 45 GB. So each request reserves
the memory it is expected to need before it is sent, and waits until there is
enough.

Requests are let through in the order they asked. A large request therefore
cannot be held back forever by a stream of small ones. A request that needs more
than the whole limit runs alone: it waits until nothing else is running, and
nothing else starts until it has finished. The models never truncate an input,
so this only costs time.
"""

import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from llm.models import ModelProfile

# Memory for requests, on top of the loaded models' weights: Gemma 4 E4B 6.4,
# Qwen3.5-4B 2.9 and Gemma 4 E2B 4.1, about 13.3 GiB. Weights and requests
# together stay at about 35 GiB, as with Phi-4-mini (11.3 + 24 GiB).
DEFAULT_LIMIT_GIB = 22.0

# Measured costs vary a little with the text, so reserve a bit more.
SAFETY_MARGIN = 1.25


def request_cost_gib(
    profile: ModelProfile, input_tokens: int, max_output_tokens: int
) -> float:
    """The memory that one request is expected to need at its peak."""
    tokens = input_tokens + max_output_tokens
    return tokens / 1000 * profile.peak_gib_per_1k_tokens * SAFETY_MARGIN


@dataclass(frozen=True)
class BudgetStatistics:
    reservations: int
    exclusive: int  # Requests that needed more than the limit, so ran alone.
    waited_seconds: float  # Time that requests spent waiting, added up.
    peak_gib: float  # The most reserved at once.


class MemoryBudget:
    """Shared by all of a run's threads."""

    def __init__(self, limit_gib: float = DEFAULT_LIMIT_GIB) -> None:
        if limit_gib <= 0:
            raise ValueError("the limit must be more than 0")
        self.limit_gib = limit_gib
        self._condition = threading.Condition()
        self._queue: deque[object] = deque()
        self._reserved = 0.0
        self._running = 0
        self._reservations = 0
        self._exclusive = 0
        self._waited = 0.0
        self._peak = 0.0

    @contextmanager
    def reserve(self, gib: float) -> Iterator[float]:
        """Wait until `gib` is free, and keep it until the block ends.

        Gives the seconds that were spent waiting.
        """
        if gib < 0:
            raise ValueError("a request cannot need less than no memory")
        ticket = object()
        start = time.monotonic()
        with self._condition:
            self._queue.append(ticket)
            try:
                self._condition.wait_for(lambda: self._can_start(ticket, gib))
            except BaseException:
                self._queue.remove(ticket)
                self._condition.notify_all()
                raise
            self._queue.popleft()
            self._reserved += gib
            self._running += 1
            waited = time.monotonic() - start
            self._reservations += 1
            self._exclusive += gib > self.limit_gib
            self._waited += waited
            self._peak = max(self._peak, self._reserved)
            # The next request may fit as well.
            self._condition.notify_all()
        try:
            yield waited
        finally:
            with self._condition:
                self._reserved -= gib
                self._running -= 1
                if self._running == 0:
                    self._reserved = 0.0  # Remove rounding errors.
                self._condition.notify_all()

    def statistics(self) -> BudgetStatistics:
        with self._condition:
            return BudgetStatistics(
                reservations=self._reservations,
                exclusive=self._exclusive,
                waited_seconds=self._waited,
                peak_gib=self._peak,
            )

    def _can_start(self, ticket: object, gib: float) -> bool:
        if self._queue[0] is not ticket:
            return False
        if self._running == 0:
            return True  # Even a request that is larger than the limit.
        return self._reserved + gib <= self.limit_gib
