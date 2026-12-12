import threading
import time

import pytest

from llm.models import GEMMA, PHI
from orchestrator.budget import SAFETY_MARGIN, MemoryBudget, request_cost_gib


def test_request_cost_uses_the_measured_cost_per_token():
    cost = request_cost_gib(PHI, input_tokens=100_000, max_output_tokens=1_000)
    assert cost == pytest.approx(101 * PHI.peak_gib_per_1k_tokens * SAFETY_MARGIN)
    # The same input costs much less on Gemma.
    assert request_cost_gib(GEMMA, 100_000, 1_000) < cost


def test_limit_is_never_exceeded_by_requests_that_fit():
    budget = MemoryBudget(limit_gib=10)
    lock = threading.Lock()
    in_use = [0.0]
    highest = [0.0]

    def request(gib):
        with budget.reserve(gib):
            with lock:
                in_use[0] += gib
                highest[0] = max(highest[0], in_use[0])
            time.sleep(0.002)
            with lock:
                in_use[0] -= gib

    threads = [
        threading.Thread(target=request, args=(1 + i % 7,)) for i in range(200)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert highest[0] <= 10
    statistics = budget.statistics()
    assert statistics.reservations == 200
    assert statistics.exclusive == 0
    assert statistics.peak_gib <= 10


def test_request_larger_than_the_limit_runs_alone():
    budget = MemoryBudget(limit_gib=10)
    events = []
    small_started = threading.Event()
    release_small = threading.Event()

    def small():
        with budget.reserve(2):
            events.append("small start")
            small_started.set()
            release_small.wait()
            events.append("small end")

    def large():
        with budget.reserve(50):
            events.append("large start")
            time.sleep(0.05)
            events.append("large end")

    def after():
        with budget.reserve(1):
            events.append("after")

    first = threading.Thread(target=small)
    first.start()
    small_started.wait()
    second = threading.Thread(target=large)
    second.start()
    time.sleep(0.05)
    # Asked after the large one, so it must wait for it, even though it fits.
    third = threading.Thread(target=after)
    third.start()
    time.sleep(0.05)
    assert events == ["small start"]

    release_small.set()
    for thread in (first, second, third):
        thread.join()

    assert events == ["small start", "small end", "large start", "large end", "after"]
    assert budget.statistics().exclusive == 1


def test_waiting_time_is_reported():
    budget = MemoryBudget(limit_gib=1)
    holding = threading.Event()
    release = threading.Event()

    def hold():
        with budget.reserve(1):
            holding.set()
            release.wait()

    thread = threading.Thread(target=hold)
    thread.start()
    holding.wait()
    threading.Timer(0.05, release.set).start()
    with budget.reserve(1) as waited:
        assert waited >= 0.04
    thread.join()


def test_budget_is_released_after_an_error():
    budget = MemoryBudget(limit_gib=1)
    with pytest.raises(RuntimeError):
        with budget.reserve(1):
            raise RuntimeError
    with budget.reserve(1) as waited:
        assert waited < 0.05


@pytest.mark.parametrize("value", [0, -1])
def test_limit_must_be_positive(value):
    with pytest.raises(ValueError):
        MemoryBudget(limit_gib=value)
