"""Run a MADoc run's worker and writer tasks, in an order that a policy helps choose.

The scheduler keeps every hard rule (see orchestrator/policy.py) and asks the
policy only when there is a real choice. Worker and writer tasks overlap: a
writer starts as soon as the files whose records it uses are finished.

Each finished file and docstring is saved at once, from this thread, so a run
can be stopped and started again. A file counts as finished once its artifact
is saved, which only happens after any retry for missing components.
"""

import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from agents.calls import AgentCaller
from agents.context import component_name, file_path
from agents.schemas import StoredFileArtifact
from agents.worker import WorkerResult, analyse_file, explain_missing
from agents.writer import WriterResult, write_docstring
from llm.models import Role
from orchestrator.policy import (
    DEFAULT_PART_SIZE,
    PART_SIZES,
    RETRY_PART_SIZE,
    FailureView,
    Policy,
    ScheduleView,
    WorkerOption,
)
from orchestrator.tasks import Plan
from storage.database import AgentCall, Database, Decision, StoredArtifact


class SchedulerError(Exception):
    """The run cannot go on, for example because a policy broke a rule."""


@dataclass
class RunStatistics:
    seconds: float = 0.0
    worker_tasks: int = 0
    files_retried: int = 0
    files_accepted_with_missing: int = 0
    writer_tasks: int = 0
    schedule_steps: int = 0  # Times that worker tasks were started.
    schedule_choices: int = 0  # Of those, the ones with a real choice.
    failure_choices: int = 0
    decisions_by_source: dict[str, int] = field(default_factory=dict)


@dataclass
class _Pending:
    """A file whose worker finished, but whose artifact is not final yet."""

    result: WorkerResult
    errors: list[str]


class Scheduler:
    def __init__(
        self,
        plan: Plan,
        caller: AgentCaller,
        policy: Policy,
        database: Database,
        run_id: str,
        worker_prompt: str,
        *,
        worker_slots: int | None = None,
        writer_slots: int | None = None,
        report: Callable[[str], None] = print,
    ) -> None:
        self.plan = plan
        self.caller = caller
        self.policy = policy
        self.database = database
        self.run_id = run_id
        self.worker_prompt = worker_prompt
        self.worker_slots = worker_slots or caller.profiles[Role.WORKER].parallel
        self.writer_slots = writer_slots or caller.profiles[Role.WRITER].parallel
        self.report = report
        self.statistics = RunStatistics()

        saved = database.get_artifacts(run_id)
        self.final: dict[str, StoredFileArtifact | None] = {
            file_id: (
                None
                if item.artifact is None
                else StoredFileArtifact.model_validate(item.artifact)
            )
            for file_id, item in saved.items()
            if file_id in plan.task_of_file
        }
        self.finished_workers = {
            task_id
            for task_id, task in plan.workers.items()
            if all(file_id in self.final for file_id in task.group.file_ids)
        }
        docstrings = database.get_docstrings(run_id)
        self.finished_writers = {
            task_id
            for task_id, task in plan.writers.items()
            if (result := docstrings.get(task.component.component_id)) is not None
            and (result.response is not None or "context limit" in (result.error or ""))
        }
        self.running_workers: dict[str, int] = {}  # Task ID: part size.
        self.running_writers: set[str] = set()
        self.pending: dict[str, _Pending] = {}
        self.retries: deque[str] = deque()  # Files to ask again about.
        self.retrying: set[str] = set()
        self.retried: set[str] = set()

    # Running

    def run(self) -> RunStatistics:
        started = time.monotonic()
        workers = ThreadPoolExecutor(self.worker_slots, thread_name_prefix="worker")
        writers = ThreadPoolExecutor(self.writer_slots, thread_name_prefix="writer")
        running: dict[Future, tuple[str, str]] = {}
        try:
            while True:
                self._start(workers, writers, running)
                if not running:
                    break
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    kind, key = running.pop(future)
                    # This raises if LM Studio stopped, which ends the run.
                    result = future.result()
                    if kind == "worker":
                        self._worker_finished(key, *result)
                    elif kind == "retry":
                        self._retry_finished(key, *result)
                    else:
                        self._writer_finished(key, *result)
        finally:
            workers.shutdown(cancel_futures=True)
            writers.shutdown(cancel_futures=True)
            self.statistics.seconds += time.monotonic() - started
        left_workers = set(self.plan.workers) - self.finished_workers
        left_writers = set(self.plan.writers) - self.finished_writers
        if left_workers or left_writers:
            raise SchedulerError(
                f"stopped with {len(left_workers)} worker and {len(left_writers)} "
                "writer tasks unfinished"
            )
        return self.statistics

    def _start(
        self,
        workers: ThreadPoolExecutor,
        writers: ThreadPoolExecutor,
        running: dict[Future, tuple[str, str]],
    ) -> None:
        # Writers: no choice to make.
        for task_id in self._ready_writers():
            if len(self.running_writers) >= self.writer_slots:
                break
            future = writers.submit(self._write, task_id, self._artifacts())
            running[future] = ("writer", task_id)
            self.running_writers.add(task_id)

        free = self.worker_slots - len(self.running_workers) - len(self.retrying)
        # A retry was already decided on, so it goes first.
        while free > 0 and self.retries:
            file_id = self.retries.popleft()
            artifacts = self._artifacts()
            for other, pending in self.pending.items():
                artifacts.setdefault(other, pending.result.artifact)
            previous = self.pending[file_id].result.artifact
            future = workers.submit(self._retry, file_id, previous, artifacts)
            running[future] = ("retry", file_id)
            self.retrying.add(file_id)
            free -= 1
        ready = self._ready_workers()
        if free <= 0 or not ready:
            return

        view = self._schedule_view(free, ready)
        self.statistics.schedule_steps += 1
        has_choice = len(ready) > free or any(item.part_sizes for item in view.options)
        if has_choice:
            log: list[AgentCall] = []
            choice, decision = self.policy.schedule(view, log)
            self._save_calls(log)
            self.statistics.schedule_choices += 1
            if decision is not None:
                self._save_decision(decision)
            starts = list(choice.starts)
            self._check_choice(view, starts)
        else:
            starts = [(item.task_id, DEFAULT_PART_SIZE) for item in view.options]
        for task_id, part_size in starts:
            future = workers.submit(self._explain, task_id, part_size, self._artifacts())
            running[future] = ("worker", task_id)
            self.running_workers[task_id] = part_size

    def _check_choice(self, view: ScheduleView, starts: list[tuple[str, int]]) -> None:
        """Policies must keep the rules. The reasoning policy validates replies
        and falls back to the fixed rule, so this only catches bugs."""
        offered = {item.task_id: item for item in view.options}
        ids = [task_id for task_id, _ in starts]
        if len(ids) != view.to_start or len(set(ids)) != len(ids):
            raise SchedulerError(f"policy started {ids}, but {view.to_start} were needed")
        for task_id, part_size in starts:
            option = offered.get(task_id)
            if option is None:
                raise SchedulerError(f"policy started {task_id}, which is not ready")
            if part_size not in (option.part_sizes or (DEFAULT_PART_SIZE,)):
                raise SchedulerError(f"policy chose part size {part_size} for {task_id}")

    # What is ready

    def _ready_workers(self) -> list[str]:
        return [
            task_id
            for task_id in self.plan.workers
            if task_id not in self.finished_workers
            and task_id not in self.running_workers
            and not self._is_waiting_for_retry(task_id)
            and self.plan.prerequisites[task_id] <= self.finished_workers
        ]

    def _is_waiting_for_retry(self, task_id: str) -> bool:
        files = self.plan.workers[task_id].group.file_ids
        return any(file_id in self.pending for file_id in files)

    def _ready_writers(self) -> list[str]:
        return [
            task_id
            for task_id, task in self.plan.writers.items()
            if task_id not in self.finished_writers
            and task_id not in self.running_writers
            and all(file_id in self.final for file_id in task.needs)
        ]

    def _option(self, task_id: str) -> WorkerOption:
        task = self.plan.workers[task_id]
        return WorkerOption(
            task_id=task_id,
            paths=tuple(file_path(item) for item in task.group.file_ids),
            components=task.components,
            tokens=task.tokens,
            level=task.group.level,
            waiting_workers=len(self.plan.waiting_workers[task_id] - self.finished_workers),
            waiting_writers=len(self.plan.waiting_writers[task_id] - self.finished_writers),
            chain=self.plan.chain[task_id],
            # The size only matters if a file has more than the smaller size.
            part_sizes=PART_SIZES if task.largest_file > min(PART_SIZES) else (),
        )

    def _schedule_view(self, free: int, ready: list[str]) -> ScheduleView:
        return ScheduleView(
            free_slots=free,
            options=tuple(self._option(task_id) for task_id in ready),
            running_workers=tuple(self._option(task_id) for task_id in self.running_workers),
            finished_workers=len(self.finished_workers),
            total_workers=len(self.plan.workers),
            finished_writers=len(self.finished_writers),
            running_writers=len(self.running_writers),
            ready_writers=len(self._ready_writers()),
            total_writers=len(self.plan.writers),
        )

    def _artifacts(self) -> dict[str, StoredFileArtifact | None]:
        """A copy for a task, made in this thread, as the original changes."""
        return dict(self.final)

    # Work done in other threads. They only read what they are given, and
    # never use the database.

    def _explain(
        self,
        task_id: str,
        part_size: int,
        artifacts: dict[str, StoredFileArtifact | None],
    ) -> tuple[list[tuple[str, WorkerResult]], list[AgentCall]]:
        """Explain the files of a group, one after another."""
        log: list[AgentCall] = []
        results = []
        for file_id in self.plan.workers[task_id].group.file_ids:
            result = analyse_file(
                self.caller,
                self.worker_prompt,
                self.plan.sources[file_id],
                self.plan.metadata[file_id],
                artifacts,
                log,
                max_components=part_size,
            )
            artifacts[file_id] = result.artifact  # For the next file in a cycle.
            results.append((file_id, result))
        return results, log

    def _retry(
        self,
        file_id: str,
        previous: StoredFileArtifact,
        artifacts: dict[str, StoredFileArtifact | None],
    ) -> tuple[WorkerResult, list[AgentCall]]:
        log: list[AgentCall] = []
        result = explain_missing(
            self.caller,
            self.worker_prompt,
            self.plan.sources[file_id],
            self.plan.metadata[file_id],
            artifacts,
            previous,
            log,
            max_components=RETRY_PART_SIZE,
        )
        return result, log

    def _write(
        self, task_id: str, artifacts: dict[str, StoredFileArtifact | None]
    ) -> tuple[WriterResult, list[AgentCall]]:
        task = self.plan.writers[task_id]
        component = task.component
        file_id = component.component_id.rpartition("::")[0]
        log: list[AgentCall] = []
        result = write_docstring(
            self.caller,
            component,
            self.plan.component_sources[component.component_id],
            self.plan.sources[file_id],
            self.plan.metadata[file_id],
            artifacts,
            log,
        )
        return result, log

    # Results

    def _worker_finished(
        self, task_id: str, results: list[tuple[str, WorkerResult]], log: list[AgentCall]
    ) -> None:
        self._save_calls(log)
        del self.running_workers[task_id]
        for file_id, result in results:
            if result.artifact.missing and file_id not in self.retried:
                self.pending[file_id] = _Pending(result, list(result.errors))
                self._decide_failure(task_id, file_id)
            else:
                self._finish_file(file_id, result, list(result.errors))
        self._finish_task_if_done(task_id)

    def _retry_finished(
        self, file_id: str, result: WorkerResult, log: list[AgentCall]
    ) -> None:
        self._save_calls(log)
        self.retrying.discard(file_id)
        pending = self.pending.pop(file_id)
        self._finish_file(file_id, result, pending.errors + list(result.errors))
        self._finish_task_if_done(self.plan.task_of_file[file_id])

    def _decide_failure(self, task_id: str, file_id: str) -> None:
        pending = self.pending[file_id]
        missing = set(pending.result.artifact.missing)
        writers_using = sum(
            1
            for writer_id, writer in self.plan.writers.items()
            if writer_id not in self.finished_writers
            and any(
                item == used or item.startswith(used + ".")
                for used in writer.uses.get(file_id, ())
                for item in missing
            )
        )
        view = FailureView(
            path=file_path(file_id),
            components=len(pending.result.artifact.components) + len(missing),
            missing=tuple(component_name(item) for item in pending.result.artifact.missing),
            errors=tuple(pending.errors),
            writers_using_missing=writers_using,
            waiting_workers=len(self.plan.waiting_workers[task_id] - self.finished_workers),
            waiting_writers=len(self.plan.waiting_writers[task_id] - self.finished_writers),
        )
        log: list[AgentCall] = []
        choice, decision = self.policy.failure(view, log)
        self._save_calls(log)
        self.statistics.failure_choices += 1
        if decision is not None:
            self._save_decision(decision)
        if choice.retry:
            self.retried.add(file_id)
            self.retries.append(file_id)
            self.statistics.files_retried += 1
            self.report(f"  retry {view.path}: {len(missing)} missing")
        else:
            del self.pending[file_id]
            self._finish_file(file_id, pending.result, pending.errors)

    def _finish_file(self, file_id: str, result: WorkerResult, errors: list[str]) -> None:
        artifact = result.artifact
        if artifact.missing:
            self.statistics.files_accepted_with_missing += 1
        self.database.save_artifact(
            self.run_id,
            StoredArtifact(
                file_id=file_id,
                artifact=artifact.model_dump(),
                error="; ".join(errors) or None,
                chunks=result.chunks,
            ),
        )
        self.final[file_id] = artifact

    def _finish_task_if_done(self, task_id: str) -> None:
        files = self.plan.workers[task_id].group.file_ids
        if task_id in self.running_workers or not all(f in self.final for f in files):
            return
        self.finished_workers.add(task_id)
        self.statistics.worker_tasks += 1
        self.report(
            f"  {task_id} done ({', '.join(file_path(f) for f in files)}): "
            f"{len(self.finished_workers)} of {len(self.plan.workers)} worker tasks, "
            f"{len(self.finished_writers)} of {len(self.plan.writers)} writers"
        )

    def _writer_finished(
        self, task_id: str, result: WriterResult, log: list[AgentCall]
    ) -> None:
        self._save_calls(log)
        self.database.save_docstring(self.run_id, result.docstring)
        self.running_writers.discard(task_id)
        self.finished_writers.add(task_id)
        self.statistics.writer_tasks += 1

    def _save_calls(self, log: list[AgentCall]) -> None:
        for call in log:
            self.database.save_agent_call(self.run_id, call)

    def _save_decision(self, decision: Decision) -> None:
        self.database.save_decision(self.run_id, decision)
        counts = self.statistics.decisions_by_source
        counts[decision.source] = counts.get(decision.source, 0) + 1
