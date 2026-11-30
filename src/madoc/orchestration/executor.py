"""Executor: drives the core, calls agents, persists everything.

Concurrency model: a ``ThreadPoolExecutor(max_concurrency)`` runs agent calls;
ALL state changes (core, journal, store writes of combine results) happen on the
main thread, so the core needs no locks. Combine tasks run inline on the main
thread and do not use a slot.

Main loop:
  1. Run every READY combine task inline (chunking.combine -> store -> succeed).
  2. slots = max_concurrency - in-flight. Ask the (guarded) scheduling policy for
     up to ``slots`` READY worker/writer tasks.
  3. For each chosen task: core.start(); journal state; build candidates;
     if a ContextPolicy is set and its (guarded) choice is valid use it, else
     ``prepare_context`` (reduction allowed only in madoc_d). An oversized chunk
     or ContextLimitReached -> core.fail(ContextLimitReached) without calling
     an agent. Otherwise submit the agent call. On attempt > 1 the submitted
     callable first sleeps ``retry_backoff_s * 2 ** (attempt - 2)``.
  4. Wait for FIRST_COMPLETED. On success: validate (validation.py), persist
     (artifact -> store; chunk partial -> journal.save_partial; docstring ->
     journal), then core.succeed and journal. Context selection, any
     ContextPolicy call and any reducer call run INSIDE the submitted callable
     (they may be slow LLM calls); only state changes happen on the main thread.
     On ContextOverflowError: once per task, rebuild context with the budget
     multiplied by 0.75 and resubmit WITHOUT consuming an attempt; a second
     overflow -> CONTEXT_LIMIT. Other AgentErrors -> core.fail.
     Every attempt is journaled with its usage and manifest.
  5. Stop when no task is in flight and none is READY.
A ``BaseException`` that is not an ``Exception`` (KeyboardInterrupt, the test
suite's SimulatedCrash) is NOT handled: in-flight work is abandoned, the run is
marked "interrupted" if possible, and the exception propagates. Resume repairs it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from madoc.contracts.agents import Agents, Usage
from madoc.contracts.repo import RepoIndex
from madoc.contracts.store import ArtifactStore
from madoc.contracts.tokens import TokenCounter
from madoc.orchestration.config import OrchestratorConfig
from madoc.orchestration.journal import RunJournal
from madoc.orchestration.policy import ContextPolicy, SchedulingPolicy


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    mode: str
    status_counts: dict[str, int]  # TaskStatus.value -> count, all statuses present
    by_kind: dict[str, dict[str, int]]  # TaskKind.value -> {TaskStatus.value -> count}
    usage: Usage  # summed over every attempt, including reducer calls
    wall_time_s: float
    retries: int  # sum over tasks of max(0, attempts - 1), from final task states
    reductions: int  # tasks whose final context was reduced
    context_limits: int
    policy_fallbacks: int  # scheduling + context fallbacks (MADoc-R)
    # file_id -> number of tasks belonging to OTHER files whose final context
    # (last attempt's manifest) included a component_semantics or file_purpose
    # item from that file's artifact. Every file with an artifact task appears,
    # zeros included; empty for baseline modes.
    artifact_reuse: dict[str, int] = field(default_factory=dict)
    finished: bool = False  # nothing left PENDING/READY/RUNNING
    stopped: bool = False  # "stop" policy fired


def run(
    index: RepoIndex,
    config: OrchestratorConfig,
    agents: Agents,
    store: ArtifactStore,
    journal_path: str | Path,
    *,
    run_id: str | None = None,
    resume: bool = False,
    retry_failed: bool = False,
    counter: TokenCounter | None = None,
    policy: SchedulingPolicy | None = None,
    context_policy: ContextPolicy | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RunSummary:
    """Plan and execute (or resume) a run.

    * counter defaults to HeuristicTokenCounter(); policy to DeterministicPolicy().
    * New run: run_id defaults to f"{config.mode}-{index.content_hash()[:8]}-{UTC yyyymmddTHHMMSS}";
      journal.create_run(...).
    * resume=True: run_id required (ValueError otherwise); rebuild the plan and
      journal.check_resumable(run_id, plan_hash=...) (ResumeMismatch propagates);
      restore task states. Consistency repair: a SUCCEEDED worker/combine task
      whose artifact is missing from ``store``, a SUCCEEDED chunk worker whose
      partial is missing from the journal, or a SUCCEEDED writer whose
      docstring is missing from the journal, is ``core.reset``. If retry_failed,
      call ``core.reset_failed()``.
    * Run status at the end: "stopped" if the stop policy fired, else "finished".
    """
    raise NotImplementedError
