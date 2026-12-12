"""Run MADoc's worker and writer agents on the evaluation components, then score them.

The reasoning orchestrator (MADoc-R) is not built yet, so this schedules the
work in a fixed order:

1. Workers explain every file whose records the writers need, and the files
   those depend on, each after the files it depends on.
2. One writer request per component, with its file and the records of the code
   it uses (agents/writer.py).

Both steps save as they go, so this can be stopped and started again. The
writer's run is then scored, and compared with both baselines if they were run
with the same writer model.

Run with: uv run python -m experiments.run_madoc --sample
"""

import argparse
import json
import sys
from collections.abc import Collection, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any

from agents.calls import AgentCaller
from agents.context import referenced_components
from agents.schemas import StoredFileArtifact
from agents.worker_prompt import SYSTEM_PROMPT as WORKER_PROMPT
from agents.writer import OUTPUT_TOKENS, WriterResult, write_docstring
from config.paths import DATA_DIR, DATABASE_PATH, PROJECT_ROOT
from evaluation.reference_metrics import MissingDataError
from evaluation.report import ScoredDocstring, summarize, summarize_by_repository
from experiments.baseline_1 import score_run
from experiments.baseline_2 import group_by_dependencies
from experiments.compare_worker_prompts import run_workers
from experiments.results import (
    UncommittedChangesError,
    format_comparison,
    format_tables,
    format_usage,
    get_code_version,
    record_session,
    summarize_sessions,
    summarize_usage,
    write_results,
)
from experiments.sample import SAMPLE_SUFFIX, get_components
from experiments.targets import AnyComponent
from llm.client import ModelClient, ModelError
from llm.models import PROFILES, Role, check_models
from orchestrator.budget import MemoryBudget
from storage.database import AgentCall, Database, DatabaseError
from writer.prompt import SYSTEM_PROMPT as WRITER_PROMPT

# In seconds. A worker request for a large part of a file can take minutes.
TIMEOUT = 3600

ALL = "All components"
ALL_USABLE = "All three gave a usable docstring"
WITH_DEPENDENCIES = "Components whose files have dependencies"
WITHOUT_DEPENDENCIES = "Components whose files have no dependencies"


def needed_files(database: Database, components: Iterable[AnyComponent]) -> list[str]:
    """The files whose records the writers use, and all the files they depend on.

    The dependencies are needed so that each of those files is explained with
    the records of its own dependencies, as in a full MADoc run.
    """
    used: set[str] = set()
    for component in components:
        metadata = database.get_metadata(component.component_id.rpartition("::")[0])
        own = [
            item.component_id
            for item in metadata.components
            if item.component_id == component.component_id
            or item.component_id.startswith(component.component_id + ".")
        ]
        used |= set(referenced_components(metadata, own, include_module=False))
    files = set(used)
    for file_id in used:
        files |= set(database.get_all_dependencies(file_id))
    return sorted(files)


def run_writers(
    database: Database,
    run_id: str,
    components: list[AnyComponent],
    caller: AgentCaller,
    artifacts: Mapping[str, StoredFileArtifact | None],
) -> int:
    """Write the docstrings that the run does not have yet. Return how many."""
    saved = database.get_docstrings(run_id)
    remaining = [
        item
        for item in components
        if (result := saved.get(item.component_id)) is None or result.response is None
    ]
    # The database cannot be used from other threads, so read everything first.
    inputs = []
    for component in remaining:
        file_id = component.component_id.rpartition("::")[0]
        inputs.append(
            (
                component,
                database.get_component_source(component.component_id),
                database.get_cleaned_source(file_id),
                database.get_metadata(file_id),
            )
        )

    def one(item: tuple) -> tuple[WriterResult, list[AgentCall]]:
        log: list[AgentCall] = []
        return write_docstring(caller, *item, artifacts, log), log

    with ThreadPoolExecutor(caller.profiles[Role.WRITER].parallel) as executor:
        futures = [executor.submit(one, item) for item in inputs]
        for done, future in enumerate(as_completed(futures), start=1):
            result, log = future.result()
            for call in log:
                database.save_agent_call(run_id, call)
            database.save_docstring(run_id, result.docstring)
            if done % 50 == 0 or done == len(futures):
                print(f"  writer: {done} of {len(futures)}", flush=True)
    return len(remaining)


def compare(
    runs: Mapping[str, Collection[ScoredDocstring]], independent: Collection[str]
) -> dict[str, Mapping[str, Any]]:
    """Summarize each run for all components, and for groups that are the same
    components in every run."""
    by_id = {
        name: {item.component.component_id: item for item in run}
        for name, run in runs.items()
    }
    ids = next(iter(by_id.values())).keys()
    if any(run.keys() != ids for run in by_id.values()):
        raise ValueError("the runs do not have the same components")
    groups = {
        ALL: set(ids),
        ALL_USABLE: {
            item for item in ids if all(run[item].docstring for run in by_id.values())
        },
        WITH_DEPENDENCIES: ids - set(independent),
        WITHOUT_DEPENDENCIES: ids & set(independent),
    }
    return {
        group_name: {
            name: summarize(run[item] for item in ids if item in group)
            for name, run in by_id.items()
        }
        for group_name, group in groups.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", action="store_true", help="use the 300-component sample")
    parser.add_argument(
        "--score-only", action="store_true", help="score the saved docstrings again"
    )
    args = parser.parse_args()
    suffix = SAMPLE_SUFFIX if args.sample else ""
    worker = PROFILES[Role.WORKER]
    writer = PROFILES[Role.WRITER]
    worker_run = f"madoc_workers_{worker.identifier}{suffix}"
    writer_run = f"madoc_writer_{writer.identifier}{suffix}"
    folder = DATA_DIR / "results" / writer_run

    try:
        code_version = get_code_version()
        with Database(DATABASE_PATH) as database:
            evaluation, _ = get_components(database, sample=args.sample)
            components = [item for items in evaluation.values() for item in items]
            if not args.score_only:
                client = ModelClient(timeout=TIMEOUT)
                problems = check_models(client, PROFILES.values(), probe=True)
                if problems:
                    raise ModelError("; ".join(problems))
                caller = AgentCaller(client, MemoryBudget())
                files = needed_files(database, components)
                database.create_run(
                    worker_run,
                    "madoc_worker",
                    {
                        "model": client.get_model_details(
                            worker.identifier, context_length=worker.context_length
                        ),
                        "system_prompt": WORKER_PROMPT,
                        "files": files,
                    },
                )
                print(f"Workers: {len(files)} files", flush=True)
                run_workers(database, worker_run, files, caller, WORKER_PROMPT)

                artifacts = {
                    file_id: StoredFileArtifact.model_validate(item.artifact)
                    for file_id, item in database.get_artifacts(worker_run).items()
                    if item.artifact is not None
                }
                database.create_run(
                    writer_run,
                    "madoc_writer",
                    {
                        "model": client.get_model_details(
                            writer.identifier, context_length=writer.context_length
                        ),
                        "reducer": PROFILES[Role.REDUCER].identifier,
                        "system_prompt": WRITER_PROMPT,
                        "max_tokens": OUTPUT_TOKENS,
                        "worker_run": worker_run,
                    },
                )
                started = datetime.now(UTC)
                generated = 0
                try:
                    generated = run_writers(
                        database, writer_run, components, caller, artifacts
                    )
                finally:
                    record_session(folder, started, generated)

            scored = score_run(database, writer_run, evaluation)
            summaries = summarize_by_repository(scored)
            usage = summarize_usage(database.get_docstrings(writer_run))
            sessions = summarize_sessions(folder)
            calls = database.get_agent_calls(writer_run)
            details = {
                **database.get_run_details(writer_run),
                "scored_with_commit": code_version,
                "usage": usage,
                "sessions": sessions,
                "reducer_calls": sum(1 for call in calls if call.role == Role.REDUCER),
            }
            baselines = [f"baseline_{n}_{writer.identifier}{suffix}" for n in (1, 2)]
            runs = {"MADoc": [item for items in scored.values() for item in items]}
            for number, run_id in enumerate(baselines, start=1):
                if database.get_docstrings(run_id):
                    runs[f"Baseline {number}"] = [
                        item
                        for items in score_run(database, run_id, evaluation).values()
                        for item in items
                    ]
            independent = {
                item.component_id
                for item in group_by_dependencies(database, components).get((), [])
            }
    except (
        DatabaseError,
        LookupError,
        MissingDataError,
        ModelError,
        UncommittedChangesError,
    ) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1

    title = " (300-component sample)" if args.sample else ""
    write_results(folder, summaries, scored, details)
    tables = f"{format_tables(summaries)}\n{format_usage(usage, sessions)}"
    report = PROJECT_ROOT / "results" / f"{writer_run}.md"
    report.write_text(
        f"# MADoc's writer with {writer.identifier}{title}\n\n"
        f"Worker records from `{worker_run}`. Reducer calls: "
        f"{details['reducer_calls']}. Scored with commit `{code_version}`.\n\n{tables}",
        encoding="utf-8",
    )
    print(tables)
    print(f"Wrote {report}")

    if len(runs) > 1:
        comparison = compare(
            {name: runs[name] for name in ("Baseline 1", "Baseline 2", "MADoc") if name in runs},
            independent,
        )
        name = f"comparison_madoc_{writer.identifier}{suffix}"
        data = {"scored_with_commit": code_version, "results": comparison}
        (DATA_DIR / "results" / f"{name}.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
        table = format_comparison(comparison)
        path = PROJECT_ROOT / "results" / f"{name}.md"
        path.write_text(
            f"# MADoc and the baselines with {writer.identifier}{title}\n\n"
            f"Scored with commit `{code_version}`.\n\n{table}",
            encoding="utf-8",
        )
        print(table)
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
