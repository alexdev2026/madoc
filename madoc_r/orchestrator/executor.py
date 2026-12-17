"""Run the agent orchestrator's tasks with the real worker and writer models.

Tasks run in threads, one pool for worker slots and one for writer slots. The
threads only read what they are given and never use the database. Everything
is saved from the orchestrator's thread, as soon as it is final, so a run can
be stopped and started again:

- A file's records are saved once the file is final, after any retry.
- Each docstring is saved when its writer finishes. A writer that is run again
  replaces it.

A writer whose docstring cannot be used is run again with less context
(agents/writer.py, CONTEXTS): first the records without the file, then the
target alone. Each time it also sees its earlier reply and what was wrong.
"""

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any

from agents.calls import AgentCaller
from agents.schemas import StoredFileArtifact
from agents.worker import WorkerResult, analyse_file, explain_missing
from agents.writer import CONTEXTS, WriterResult, write_docstring
from llm.client import ModelUnavailableError
from orchestrator.agent import Event, RetryDone, WorkerDone, WriterDone
from orchestrator.policy import RETRY_PART_SIZE
from orchestrator.tasks import Plan
from storage.database import AgentCall, Database, StoredArtifact


def is_finished(docstring: Any) -> bool:
    """Whether a saved docstring finishes its writer task when a run continues."""
    return docstring is not None and docstring.docstring is not None


class ModelExecutor:
    def __init__(
        self,
        plan: Plan,
        caller: AgentCaller,
        database: Database,
        run_id: str,
        worker_prompt: str,
        *,
        worker_slots: int,
        writer_slots: int,
    ) -> None:
        self.plan = plan
        self.caller = caller
        self.database = database
        self.run_id = run_id
        self.worker_prompt = worker_prompt
        self.workers = ThreadPoolExecutor(worker_slots, thread_name_prefix="worker")
        self.writers = ThreadPoolExecutor(writer_slots, thread_name_prefix="writer")
        self.running: dict[Future, tuple[str, str]] = {}
        # Records that are final, which tasks are given. Only files of the plan.
        saved = database.get_artifacts(run_id)
        self.final: dict[str, StoredFileArtifact | None] = {
            file_id: (
                None if item.artifact is None else StoredFileArtifact.model_validate(item.artifact)
            )
            for file_id, item in saved.items()
            if file_id in plan.task_of_file
        }
        # The latest result of each file that is not final yet.
        self.pending: dict[str, WorkerResult] = {}
        self.errors: dict[str, list[str]] = {}
        self.writer_attempts: dict[str, int] = {}
        self.writer_contexts: dict[str, list[str]] = {}  # For the report.
        # The last reply that could not be used, and why, for the next attempt.
        self.writer_feedback: dict[str, tuple[str, str]] = {}

    def restored(self) -> tuple[set[str], set[str]]:
        """Final files, and writer tasks with a usable docstring, from earlier."""
        docstrings = self.database.get_docstrings(self.run_id)
        writers = {
            task_id
            for task_id, task in self.plan.writers.items()
            if is_finished(docstrings.get(task.component.component_id))
        }
        return set(self.final), writers

    def close(self) -> None:
        self.workers.shutdown(cancel_futures=True)
        self.writers.shutdown(cancel_futures=True)

    # Starting tasks

    def start_worker(self, task_id: str, part_size: int) -> None:
        future = self.workers.submit(self._explain, task_id, part_size, dict(self.final))
        self.running[future] = ("worker", task_id)

    def start_retry(self, file_id: str) -> None:
        artifacts: dict[str, StoredFileArtifact | None] = dict(self.final)
        for other, result in self.pending.items():
            artifacts.setdefault(other, result.artifact)
        previous = self.pending[file_id].artifact
        future = self.workers.submit(self._retry, file_id, previous, artifacts)
        self.running[future] = ("retry", file_id)

    def start_writer(self, task_id: str) -> None:
        attempt = self.writer_attempts.get(task_id, 0) + 1
        self.writer_attempts[task_id] = attempt
        context = CONTEXTS[min(attempt, len(CONTEXTS)) - 1]
        self.writer_contexts.setdefault(task_id, []).append(context)
        future = self.writers.submit(
            self._write, task_id, context, self.writer_feedback.get(task_id), dict(self.final)
        )
        self.running[future] = ("writer", task_id)

    def elapsed(self, seconds: float) -> None:
        pass

    def file_final(self, file_id: str) -> None:
        result = self.pending.pop(file_id, None)
        errors = self.errors.pop(file_id, [])
        if result is None:  # The worker failed every time.
            artifact = None
            stored = StoredArtifact(file_id, None, "; ".join(errors) or "the worker failed")
        else:
            artifact = result.artifact
            stored = StoredArtifact(
                file_id, artifact.model_dump(), "; ".join(errors) or None, result.chunks
            )
        self.database.save_artifact(self.run_id, stored)
        self.final[file_id] = artifact

    # Waiting for tasks

    def next_events(self) -> list[Event]:
        if not self.running:
            raise RuntimeError("next_events was called with nothing running")
        done, _ = wait(self.running, return_when=FIRST_COMPLETED)
        events: list[Event] = []
        for future in done:
            kind, key = self.running.pop(future)
            try:
                result = future.result()
            except ModelUnavailableError:
                raise  # LM Studio stopped. The run can be continued later.
            except Exception as error:  # noqa: BLE001 - any failure is reported to the agent.
                if kind == "writer":
                    events.append(WriterDone(key, False, f"{type(error).__name__}: {error}"))
                elif kind == "retry":
                    # Keep what the first try found.
                    self.errors.setdefault(key, []).append(f"retry failed: {error}")
                    events.append(RetryDone(key, tuple(self.pending[key].artifact.missing)))
                else:
                    events.append(WorkerDone(key, error=f"{type(error).__name__}: {error}"))
                continue
            events.append(getattr(self, f"_{kind}_done")(key, *result))
        return events

    def _worker_done(
        self, task_id: str, results: list[tuple[str, WorkerResult]], log: list[AgentCall]
    ) -> Event:
        self._save_calls(log)
        missing = {}
        for file_id, result in results:
            self.pending[file_id] = result
            self.errors[file_id] = list(result.errors)
            if result.artifact.missing:
                missing[file_id] = tuple(result.artifact.missing)
        return WorkerDone(task_id, missing)

    def _retry_done(self, file_id: str, result: WorkerResult, log: list[AgentCall]) -> Event:
        self._save_calls(log)
        self.pending[file_id] = result
        self.errors.setdefault(file_id, []).extend(result.errors)
        return RetryDone(file_id, tuple(result.artifact.missing))

    def _writer_done(self, task_id: str, result: WriterResult, log: list[AgentCall]) -> Event:
        self._save_calls(log)
        self.database.save_docstring(self.run_id, result.docstring)
        docstring = result.docstring
        if docstring.docstring is None and docstring.response:
            self.writer_feedback[task_id] = (docstring.response, docstring.error or "")
        return WriterDone(task_id, docstring.docstring is not None, docstring.error)

    def _save_calls(self, log: list[AgentCall]) -> None:
        for call in log:
            self.database.save_agent_call(self.run_id, call)

    # Work done in other threads

    def _explain(
        self, task_id: str, part_size: int, artifacts: dict[str, StoredFileArtifact | None]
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
        self,
        task_id: str,
        context: str,
        feedback: tuple[str, str] | None,
        artifacts: dict[str, StoredFileArtifact | None],
    ) -> tuple[WriterResult, list[AgentCall]]:
        component = self.plan.writers[task_id].component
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
            context=context,
            feedback=feedback,
        )
        return result, log
