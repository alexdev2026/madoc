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

import dataclasses
import json
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from madoc.contracts.agents import (
    Agents,
    ContextOverflowError,
    FatalAgentError,
    ReducerAgent,
    SemanticArtifact,
    Usage,
    WorkerRequest,
    WriterRequest,
)
from madoc.contracts.repo import RepoIndex
from madoc.contracts.store import ArtifactStore
from madoc.contracts.tokens import HeuristicTokenCounter, TokenCounter
from madoc.interop.index_check import validate_index
from madoc.orchestration.chunking import combine
from madoc.orchestration.config import OrchestratorConfig
from madoc.orchestration.context import (
    ArtifactAccess,
    PreparedContext,
    agent_offer,
    agent_prepared,
    prepare_context,
    prepared_from_choice,
    worker_candidates,
    worker_targets,
    writer_candidates,
)
from madoc.orchestration.core import OrchestratorCore, TaskStatus
from madoc.orchestration.errors import ContextLimitReached
from madoc.orchestration.journal import RunJournal
from madoc.orchestration.plan import Plan, Task, TaskKind, build_plan
from madoc.orchestration.policy import (
    ContextPolicy,
    DeterministicPolicy,
    GuardedContextPolicy,
    GuardedSchedulingPolicy,
    SchedulingPolicy,
)
from madoc.orchestration.validation import validate_artifact, validate_docstring

OVERFLOW_SHRINK = 0.75
_OUTCOME = {TaskStatus.READY: "retry", TaskStatus.FAILED: "failed", TaskStatus.CONTEXT_LIMIT: "context_limit"}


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
    # "madoc_d" | "baseline_1" | "baseline_2" | "madoc_r" (madoc_d with a custom policy)
    system: str = ""
    policy_decisions: int = 0  # scheduling + context decisions asked of the (guarded) policies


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

    * The index is checked first (``interop.index_check``): InvalidIndexError lists every problem.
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
    * Recorded with the run (journal ``run_meta``): the system label, the full
      config, each agent's and policy's ``describe()`` (optional method returning a
      JSON-safe mapping: model, prompt version, generation settings...), and the
      final RunSummary. Each run()/resume call is a journal session.
    """
    validate_index(index)  # fail up front, listing every contract violation
    counter = counter or HeuristicTokenCounter()
    plan = build_plan(index, config, counter)
    journal = RunJournal(journal_path)
    try:
        identity = {
            "system": system_label(config, policy, context_policy),
            "agents": {name: describe(a) for name, a in
                       (("worker", agents.worker), ("writer", agents.writer), ("reducer", agents.reducer))
                       if a is not None},
            "policies": {"scheduling": describe(policy) if policy else None,
                         "context": describe(context_policy) if context_policy else None},
        }
        changed: list[str] = []
        if resume:
            if not run_id:
                raise ValueError("resume=True requires run_id")
            journal.check_resumable(run_id, plan_hash=plan.plan_hash)
            core = OrchestratorCore(plan, config, journal.load_task_states(run_id))
            _repair(core, plan, store, journal, run_id)
            if retry_failed:
                core.reset_failed()
            journal.set_run_status(run_id, "running")
            first = journal.meta(run_id)
            changed = sorted(k for k, v in identity.items() if k in first and first[k] != v)
        else:
            if run_id is None:
                run_id = default_run_id(config, index)
            journal.create_run(run_id, mode=config.mode, plan_hash=plan.plan_hash,
                               index_hash=index.content_hash(), config_hash=config.config_hash())
            with journal.batch():
                for key, value in identity.items():  # the identity of the FIRST session is the run's
                    journal.set_meta(run_id, key, value)
                journal.set_meta(run_id, "config", dataclasses.asdict(config))
            core = OrchestratorCore(plan, config)
        session = journal.start_session(run_id, {
            "resume": resume, "retry_failed": retry_failed, "max_concurrency": config.max_concurrency,
            "retry_backoff_s": config.retry_backoff_s, **identity,
            # a resumed session whose agents/policies differ from the first one; evaluation should know
            "identity_changed": changed,
        })
        r = _Run(index, config, agents, store, journal, run_id, counter, plan, core,
                 GuardedSchedulingPolicy(policy or DeterministicPolicy()),
                 GuardedContextPolicy(context_policy, counter) if context_policy else None, sleep,
                 session=session, system=identity["system"], raw_policies=(policy, context_policy))
        return r.execute()
    finally:
        journal.close()


def build_context(task: Task, plan: Plan, index: RepoIndex, store: ArtifactStore, config: OrchestratorConfig,
                  counter: TokenCounter, reducer: ReducerAgent | None, *, budget_factor: float = 1.0,
                  context_policy: GuardedContextPolicy | None = None) -> PreparedContext:
    """Candidates -> (guarded policy choice | deterministic selection + reduction),
    exactly as a run does it. May raise ContextLimitReached or reducer AgentErrors."""
    if task.kind is TaskKind.WRITER:
        cands = writer_candidates(task.component_id, plan, index, store, config, counter)  # type: ignore[arg-type]
        budget = config.writer_input_budget
    else:
        cands = worker_candidates(task, plan, index, store)
        budget = config.worker_input_budget
    budget = int(budget * budget_factor)
    if context_policy is not None:
        choice = context_policy.select(task, cands.items, budget)
        if choice is not None:
            return prepared_from_choice(task.task_id, cands, choice, counter)
    return prepare_context(task.task_id, cands, budget, counter, reducer, allow_reduction=plan.mode == "madoc_d")


def build_request(task: Task, index: RepoIndex, prepared: PreparedContext, *,
                  artifacts: ArtifactAccess | None = None) -> WorkerRequest | WriterRequest:
    """The exact request an agent receives for ``task`` with ``prepared`` context.
    With ``artifacts`` (context_owner="agent") the request carries those instead
    of context items, and their missing files as ``missing_dependencies``."""
    ctx, missing = prepared.items, prepared.manifest.missing_dependencies
    arts: Any = {}
    if artifacts is not None:
        ctx, missing, arts = (), artifacts.missing(), artifacts
    if task.kind is TaskKind.WRITER:
        comp = index.components[task.component_id]  # type: ignore[index]
        return WriterRequest(task.task_id, comp.component_id, comp, ctx, missing, artifacts=arts)
    targets = worker_targets(task, index)
    return WorkerRequest(task.task_id, task.file_id, targets,  # type: ignore[arg-type]
                         {c: index.components[c] for c in targets}, ctx, chunk=task.chunk,
                         missing_dependencies=missing, artifacts=arts)


def default_run_id(config: OrchestratorConfig, index: RepoIndex) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{config.mode}-{index.content_hash()[:8]}-{stamp}"


def system_label(config: OrchestratorConfig, policy: object | None, context_policy: object | None) -> str:
    """What evaluation compares: the mode, or "madoc_r" for madoc_d driven by a
    custom (MADoc-R) scheduling or context policy."""
    if policy is None and context_policy is None:
        return config.mode
    return "madoc_r" if config.mode == "madoc_d" else f"{config.mode}+custom_policy"


def describe(obj: object) -> dict[str, Any]:
    """Class path plus the object's optional ``describe()`` mapping (JSON-safe)."""
    out: dict[str, Any] = {"class": f"{type(obj).__module__}.{type(obj).__qualname__}"}
    name = getattr(obj, "name", None)
    if isinstance(name, str):
        out["name"] = name
    fn = getattr(obj, "describe", None)
    if callable(fn):
        try:
            details = dict(fn())
            json.dumps(details, sort_keys=True)
            out["details"] = details
        except Exception as e:  # noqa: BLE001 - a bad describe() must not stop a run
            out["describe_error"] = f"{type(e).__name__}: {e}"
    return out


def _repair(core: OrchestratorCore, plan: Plan, store: ArtifactStore, journal: RunJournal, run_id: str) -> None:
    """Resume consistency repair: re-run SUCCEEDED tasks whose output is gone."""
    docs = journal.docstrings(run_id)
    for tid in sorted(plan.tasks):
        t = plan.tasks[tid]
        if core.status(tid) is not TaskStatus.SUCCEEDED:
            continue
        if t.kind is TaskKind.WRITER:
            lost = t.component_id not in docs
        elif t.chunk is not None:
            lost = journal.load_partial(run_id, tid) is None
        else:
            lost = store.get_artifact(t.file_id) is None  # type: ignore[arg-type]
        if lost:
            core.reset(tid)


@dataclass
class _Job:
    task: Task
    attempt: int
    budget_factor: float = 1.0  # OVERFLOW_SHRINK once the task has overflowed
    resubmit: bool = False  # same attempt re-sent after an overflow: no backoff


@dataclass
class _Outcome:
    """What a pool callable hands back to the main thread (errors as data)."""

    value: Any = None
    prepared: PreparedContext | None = None
    usage: Usage = field(default_factory=Usage)
    error: Exception | None = None


class _RunStoreView:
    """Read-only store view for context selection: only artifacts whose artifact
    task SUCCEEDED in THIS run are visible (the store may hold stale artifacts
    from other runs; see docs/review_notes.md b2)."""

    def __init__(self, store: ArtifactStore, visible: frozenset[str]) -> None:
        self._store = store
        self._visible = visible

    def get_artifact(self, file_id: str) -> SemanticArtifact | None:
        return self._store.get_artifact(file_id) if file_id in self._visible else None

    def put_artifact(self, artifact: SemanticArtifact) -> None:
        raise RuntimeError("context selection must not write to the store")


class _Run:
    def __init__(self, index: RepoIndex, config: OrchestratorConfig, agents: Agents, store: ArtifactStore,
                 journal: RunJournal, run_id: str, counter: TokenCounter, plan: Plan, core: OrchestratorCore,
                 scheduler: GuardedSchedulingPolicy, context_policy: GuardedContextPolicy | None,
                 sleep: Callable[[float], None], *, session: int, system: str,
                 raw_policies: tuple[object | None, object | None]) -> None:
        self.index, self.config, self.agents, self.store = index, config, agents, store
        self.journal, self.run_id, self.counter, self.plan, self.core = journal, run_id, counter, plan, core
        self.scheduler, self.context_policy, self.sleep = scheduler, context_policy, sleep
        self.session, self.system, self.raw_policies = session, system, raw_policies
        self.shrunk: set[str] = set()  # tasks whose context was already shrunk after an overflow
        self.artifact_tasks = {f: at for f in sorted(plan.file_graph)
                               if (at := plan.artifact_task_for(f)) is not None}

    # ------------------------------------------------------------------ main loop
    def execute(self) -> RunSummary:
        started = time.monotonic()
        with self.journal.batch():
            self._sync()
        inflight: dict[Future[_Outcome], _Job] = {}
        pool = ThreadPoolExecutor(max_workers=max(1, self.config.max_concurrency))
        try:
            while True:
                self._run_combines()
                slots = self.config.max_concurrency - len(inflight)
                ready = [t for t in self.core.ready_tasks() if t.kind is not TaskKind.COMBINE]
                if ready and slots > 0:
                    for tid in self.scheduler.select(ready, slots, self.core):
                        job = self._dispatch(self.plan.tasks[tid])
                        if job is not None:
                            inflight[self._submit(pool, job)] = job
                    continue
                if not inflight:
                    break
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for fut in sorted(done, key=lambda f: inflight[f].task.task_id):  # stable handling order
                    job = inflight.pop(fut)
                    resubmit = self._handle(job, fut.result())  # re-raises BaseExceptions from the pool
                    if resubmit is not None:
                        inflight[self._submit(pool, resubmit)] = resubmit
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)  # abandon in-flight work; resume repairs it
            self._mark_interrupted([j for j in inflight.values()])
            raise
        pool.shutdown(wait=True)
        status = "stopped" if self.core.stopped else ("finished" if self.core.is_finished() else "interrupted")
        summary = self._summary(time.monotonic() - started)
        with self.journal.batch():
            self.journal.set_run_status(self.run_id, status)
            self.journal.set_meta(self.run_id, "summary", _summary_dict(summary))
            self.journal.end_session(self.run_id, self.session, status, self._session_info(summary.wall_time_s))
        return summary

    def _session_info(self, wall: float) -> dict[str, Any]:
        info: dict[str, Any] = {
            "wall_time_s": wall,
            "scheduling_decisions": self.scheduler.decisions, "scheduling_fallbacks": self.scheduler.fallbacks,
            "context_decisions": self.context_policy.decisions if self.context_policy else 0,
            "context_fallbacks": self.context_policy.fallbacks if self.context_policy else 0,
        }
        # MADoc-R policies may expose ``usage`` (a Usage) for their own LLM calls.
        for key, pol in zip(("scheduling_policy_usage", "context_policy_usage"), self.raw_policies):
            u = getattr(pol, "usage", None)
            if isinstance(u, Usage):
                info[key] = dataclasses.asdict(u)
        return info

    def _mark_interrupted(self, jobs: list[_Job]) -> None:
        try:  # best effort: the journal itself may be what failed
            with self.journal.batch():
                for j in sorted(jobs, key=lambda j: j.task.task_id):
                    self.journal.record_attempt(self.run_id, j.task.task_id, j.attempt, outcome="interrupted",
                                                error=None, usage=Usage(), manifest=None)
                self.journal.set_run_status(self.run_id, "interrupted")
                self.journal.end_session(self.run_id, self.session, "interrupted", self._session_info(0.0))
        except Exception:  # noqa: BLE001 - never mask the original BaseException
            pass

    def _sync(self) -> None:
        """Journal every task state the core changed (call inside a batch)."""
        for tid in self.core.take_changes():
            self.journal.save_task_state(self.run_id, tid, self.core.state(tid))

    def _visible_files(self) -> frozenset[str]:
        return frozenset(f for f, at in self.artifact_tasks.items() if self.core.status(at) is TaskStatus.SUCCEEDED)

    # ------------------------------------------------------------------ dispatch
    def _dispatch(self, task: Task) -> _Job | None:
        self.core.start(task.task_id)
        attempt = self.core.state(task.task_id).attempts
        if task.chunk is not None and task.chunk.oversized:
            self._fail(task, attempt, ContextLimitReached(f"{task.task_id}: a single unit exceeds the source "
                                                          "budget"), Usage(), None)
            return None
        with self.journal.batch():
            self._sync()  # RUNNING is durable before the agent is called
        return _Job(task, attempt, OVERFLOW_SHRINK if task.task_id in self.shrunk else 1.0)

    def _submit(self, pool: ThreadPoolExecutor, job: _Job) -> Future[_Outcome]:
        delay = 0.0
        if job.attempt > 1 and not job.resubmit:
            delay = self.config.retry_backoff_s * 2 ** (job.attempt - 2)
        visible = self._visible_files()  # snapshot on the main thread
        return pool.submit(self._call, job, visible, delay)

    def _call(self, job: _Job, visible: frozenset[str], delay: float) -> _Outcome:
        """Runs on a pool thread: backoff, context selection, policy, reducer, agent.
        Exceptions are returned as data; BaseExceptions propagate."""
        if delay > 0:
            self.sleep(delay)
        out = _Outcome()
        t = job.task
        if self.config.context_owner == "agent":
            return self._call_agent_owned(job, visible, out)
        try:
            out.prepared = build_context(t, self.plan, self.index, _RunStoreView(self.store, visible), self.config,
                                         self.counter, self.agents.reducer, budget_factor=job.budget_factor,
                                         context_policy=self.context_policy)
            out.usage = out.prepared.usage
            request = build_request(t, self.index, out.prepared)
            if t.kind is TaskKind.WRITER:
                result = self.agents.writer.write(request)  # type: ignore[arg-type]
            else:
                result = self.agents.worker.analyze(request)  # type: ignore[arg-type]
            out.value = result.value
            out.usage = out.usage + result.usage
        except Exception as e:  # noqa: BLE001 - handled on the main thread
            spent = getattr(e, "usage", None)
            if isinstance(spent, Usage):
                out.usage = out.usage + spent
            out.error = e
        return out

    def _call_agent_owned(self, job: _Job, visible: frozenset[str], out: _Outcome) -> _Outcome:
        """Pool thread, context_owner="agent": hand the agent the artifacts it may
        read; the manifest records the ones it looked up."""
        t = job.task
        access = ArtifactAccess(_RunStoreView(self.store, visible), agent_offer(t, self.plan, self.index))
        try:
            request = build_request(t, self.index, agent_prepared(t.task_id, access, self.counter),
                                    artifacts=access)
            if t.kind is TaskKind.WRITER:
                result = self.agents.writer.write(request)  # type: ignore[arg-type]
            else:
                result = self.agents.worker.analyze(request)  # type: ignore[arg-type]
            out.value, out.usage = result.value, result.usage
        except Exception as e:  # noqa: BLE001 - handled on the main thread
            spent = getattr(e, "usage", None)
            if isinstance(spent, Usage):
                out.usage = spent
            out.error = e
        out.prepared = agent_prepared(t.task_id, access, self.counter)
        return out

    # ------------------------------------------------------------------ results
    def _handle(self, job: _Job, out: _Outcome) -> _Job | None:
        """Main thread: validate, persist, transition, journal. Returns a job to
        resubmit (context overflow, first time) or None."""
        t = job.task
        manifest = out.prepared.manifest if out.prepared else None
        err = out.error
        if err is None:
            try:
                self._persist(job, out.value, manifest, out.usage)
                return None
            except Exception as e:  # noqa: BLE001 - invalid output or store failure fails the attempt
                err = e
        if (isinstance(err, ContextOverflowError) and t.task_id not in self.shrunk
                and self.config.context_owner != "agent"):  # agent-owned: nothing to shrink
            self.shrunk.add(t.task_id)
            self.journal.record_attempt(self.run_id, t.task_id, job.attempt, outcome="retry",
                                        error=f"{type(err).__name__}: {err}", usage=out.usage, manifest=manifest)
            return _Job(t, job.attempt, budget_factor=OVERFLOW_SHRINK, resubmit=True)  # same attempt number
        self._fail(t, job.attempt, err, out.usage, manifest)
        return None

    def _persist(self, job: _Job, value: Any, manifest: Any, usage: Usage) -> None:
        t = job.task
        final = job.attempt >= self.config.max_attempts or not self.config.worker_retry_missing
        if t.kind is TaskKind.WRITER:
            doc = validate_docstring(value, t.component_id, self.config.max_docstring_chars,  # type: ignore[arg-type]
                                     agent_owned=self.config.context_owner == "agent")
            with self.journal.batch():
                self.journal.save_docstring(self.run_id, t.component_id, doc.docstring)  # type: ignore[arg-type]
                self._succeed(t, job.attempt, usage, manifest)
            return
        art = validate_artifact(value, t.file_id, worker_targets(t, self.index), final_attempt=final)  # type: ignore[arg-type]
        if t.chunk is not None:
            art = dataclasses.replace(art, partial=True, chunk_index=t.chunk.index)
            with self.journal.batch():
                self.journal.save_partial(self.run_id, t.task_id, art)
                self._succeed(t, job.attempt, usage, manifest)
        else:
            art = dataclasses.replace(art, partial=False, chunk_index=None)
            self.store.put_artifact(art)  # durable before the task is marked SUCCEEDED
            with self.journal.batch():
                self._succeed(t, job.attempt, usage, manifest)

    def _succeed(self, t: Task, attempt: int, usage: Usage, manifest: Any) -> None:
        self.journal.record_attempt(self.run_id, t.task_id, attempt, outcome="succeeded", error=None,
                                    usage=usage, manifest=manifest)
        self.core.succeed(t.task_id)
        self._sync()

    def _fail(self, t: Task, attempt: int, err: BaseException, usage: Usage, manifest: Any) -> None:
        status = self.core.fail(t.task_id, err)
        with self.journal.batch():
            self.journal.record_attempt(self.run_id, t.task_id, attempt, outcome=_OUTCOME[status],
                                        error=f"{type(err).__name__}: {err}", usage=usage, manifest=manifest)
            self._sync()

    def _run_combines(self) -> None:
        """Run every READY combine task inline (deterministic, no LLM, no slot)."""
        while combines := [t for t in self.core.ready_tasks() if t.kind is TaskKind.COMBINE]:
            for t in combines:
                self.core.start(t.task_id)
                attempt = self.core.state(t.task_id).attempts
                try:
                    chunks = self.plan.chunk_tasks_for(t.file_id)  # type: ignore[arg-type]
                    partials = [self.journal.load_partial(self.run_id, c.task_id)
                                if self.core.status(c.task_id) is TaskStatus.SUCCEEDED else None for c in chunks]
                    if all(p is None for p in partials):
                        raise FatalAgentError(f"every chunk of {t.file_id} failed")
                    expected = [c.component_id for c in self.index.components_in(t.file_id)]  # type: ignore[arg-type]
                    res = combine(t.file_id, expected, partials)  # type: ignore[arg-type]
                    self.store.put_artifact(res.artifact)
                except Exception as e:  # noqa: BLE001
                    self._fail(t, attempt, e, Usage(), None)
                    continue
                with self.journal.batch():
                    self._succeed(t, attempt, Usage(), None)

    # ------------------------------------------------------------------ summary
    def _summary(self, wall: float) -> RunSummary:
        core, plan = self.core, self.plan
        attempts = self.journal.attempts(self.run_id)
        usage = Usage()
        last: dict[str, dict[str, Any]] = {}
        for a in attempts:  # ordered by (task_id, attempt, insertion)
            usage = usage + Usage(a["input_tokens"], a["output_tokens"], a["llm_calls"], a["latency_s"])
            last[a["task_id"]] = a
        final_manifests = {tid: a["manifest"] for tid, a in last.items() if a["manifest"]}

        reuse: dict[str, int] = {f: 0 for f in self.artifact_tasks}
        for tid in sorted(final_manifests):
            own = plan.tasks[tid].file_id if tid in plan.tasks else None
            used = set()
            for kind, ref, _tier, _tokens in final_manifests[tid]["included"]:
                if kind == "file_purpose":
                    used.add(ref)
                elif kind == "file_artifact":
                    used.add(ref)
                elif kind == "component_semantics" and ref in self.index.components:
                    used.add(self.index.components[ref].file_id)
            for f in sorted(used - {own}):
                if f in reuse:
                    reuse[f] += 1

        counts = core.counts()
        by_kind = {k.value: {s.value: 0 for s in TaskStatus} for k in TaskKind}
        for tid, t in plan.tasks.items():
            by_kind[t.kind.value][core.status(tid).value] += 1
        fallbacks = self.scheduler.fallbacks + (self.context_policy.fallbacks if self.context_policy else 0)
        return RunSummary(
            run_id=self.run_id,
            mode=plan.mode,
            status_counts={s.value: n for s, n in counts.items()},
            by_kind=by_kind,
            usage=usage,
            wall_time_s=wall,
            retries=sum(max(0, core.state(t).attempts - 1) for t in plan.tasks),
            reductions=sum(1 for m in final_manifests.values() if m["reduced"]),
            context_limits=counts[TaskStatus.CONTEXT_LIMIT],
            policy_fallbacks=fallbacks,
            artifact_reuse=reuse if plan.mode == "madoc_d" else {},
            finished=core.is_finished(),
            stopped=core.stopped,
            system=self.system,
            policy_decisions=self.scheduler.decisions + (self.context_policy.decisions if self.context_policy else 0),
        )


def _summary_dict(summary: RunSummary) -> dict[str, Any]:
    return dataclasses.asdict(summary)

