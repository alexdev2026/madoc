"""Run MADoc-R end to end: Qwen orchestrates the workers and writers. Then score it.

The orchestrator (orchestrator/scheduler.py and orchestrator/reasoning.py)
starts worker and writer tasks as they become ready, and asks Qwen whenever
there is a real choice. Everything goes into one run: the worker artifacts,
the docstrings, every model call and every decision. It can be stopped and
started again.

Test it on itsdangerous, which is not in the evaluation:
uv run python -m experiments.run_madoc_r --itsdangerous --name _test

Then run it on the 300-component sample:
uv run python -m experiments.run_madoc_r --sample

Use --policy fixed to make the same run with the fixed rule instead of Qwen.
"""

import argparse
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from agents.calls import AgentCaller
from agents.worker_prompt import SYSTEM_PROMPT as WORKER_PROMPT
from agents.writer import OUTPUT_TOKENS
from config.paths import DATA_DIR, DATABASE_PATH, PROJECT_ROOT
from evaluation.reference_metrics import MissingDataError
from evaluation.report import summarize_by_repository
from experiments.baseline_1 import score_run
from experiments.baseline_2 import group_by_dependencies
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
from experiments.run_madoc import compare
from experiments.sample import SAMPLE_SUFFIX, get_components
from experiments.targets import DEVELOPMENT_REPOSITORY, get_development
from llm.client import ModelClient, ModelError
from llm.models import PROFILES, Role, check_models
from orchestrator.budget import MemoryBudget
from orchestrator.policy import FixedPolicy
from orchestrator.reasoning import SYSTEM_PROMPT as ORCHESTRATOR_PROMPT
from orchestrator.reasoning import ReasoningPolicy
from orchestrator.scheduler import Scheduler, SchedulerError
from orchestrator.tasks import build_plan
from storage.database import Database, DatabaseError
from writer.prompt import SYSTEM_PROMPT as WRITER_PROMPT

TIMEOUT = 3600  # Seconds. A worker request for a large part can take minutes.
ITSDANGEROUS_SUFFIX = "_itsdangerous"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--sample", action="store_true", help="the 300-component sample")
    targets.add_argument(
        "--itsdangerous",
        action="store_true",
        help="itsdangerous's development components, for testing",
    )
    parser.add_argument("--policy", choices=["reasoning", "fixed"], default="reasoning")
    parser.add_argument("--worker-slots", type=int, help="fewer worker tasks at once")
    parser.add_argument("--name", default="", help="added to the run's name")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    writer = PROFILES[Role.WRITER]
    prefix = "madoc_r" if args.policy == "reasoning" else "madoc_fixed"
    suffix = SAMPLE_SUFFIX if args.sample else ITSDANGEROUS_SUFFIX
    run_id = f"{prefix}_{writer.identifier}{suffix}{args.name}"
    folder = DATA_DIR / "results" / run_id

    try:
        code_version = get_code_version()
        with Database(DATABASE_PATH) as database:
            if args.sample:
                evaluation, _ = get_components(database, sample=True)
            else:
                development = get_development(database)
                evaluation = {DEVELOPMENT_REPOSITORY: development[DEVELOPMENT_REPOSITORY]}
            components = [item for items in evaluation.values() for item in items]
            if not args.score_only:
                _run(database, run_id, folder, components, args)
            report = _report(database, run_id, folder, evaluation, components, code_version)
    except (
        DatabaseError,
        LookupError,
        MissingDataError,
        ModelError,
        SchedulerError,
        UncommittedChangesError,
    ) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    print(report)
    return 0


def _run(database: Database, run_id: str, folder, components, args) -> None:
    client = ModelClient(timeout=TIMEOUT)
    problems = check_models(client, PROFILES.values(), probe=True)
    if problems:
        raise ModelError("; ".join(problems))
    details = {
        "policy": args.policy,
        "models": {
            str(role): client.get_model_details(
                profile.identifier, context_length=profile.context_length
            )
            for role, profile in PROFILES.items()
        },
        "worker_prompt": WORKER_PROMPT,
        "writer_prompt": WRITER_PROMPT,
        "writer_max_tokens": OUTPUT_TOKENS,
        "worker_slots": args.worker_slots,
    }
    if args.policy == "reasoning":
        details["orchestrator_prompt"] = ORCHESTRATOR_PROMPT
    database.create_run(run_id, f"madoc_{args.policy}", details)

    print("Planning...", flush=True)
    caller = AgentCaller(client, MemoryBudget())
    plan = build_plan(database, components, caller.profiles[Role.WORKER])
    print(
        f"{len(plan.workers)} worker tasks ({len(plan.task_of_file)} files), "
        f"{len(plan.writers)} writer tasks",
        flush=True,
    )
    policy = ReasoningPolicy(caller) if args.policy == "reasoning" else FixedPolicy()
    scheduler = Scheduler(
        plan,
        caller,
        policy,
        database,
        run_id,
        WORKER_PROMPT,
        worker_slots=args.worker_slots,
        report=lambda line: print(line, flush=True),
    )
    started = datetime.now(UTC)
    before = len(scheduler.finished_writers)
    try:
        statistics = scheduler.run()
    finally:
        record_session(folder, started, len(scheduler.finished_writers) - before)
    print(f"Finished: {asdict(statistics)}", flush=True)


def efficiency(database: Database, run_id: str) -> dict[str, Any]:
    """Model calls, tokens and time by role, and how decisions were made."""
    by_role: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
    )
    for call in database.get_agent_calls(run_id):
        row = by_role[call.role]
        row["calls"] += 1
        row["failed"] += call.error is not None
        row["input_tokens"] += call.input_tokens or 0
        row["output_tokens"] += call.output_tokens or 0
        row["seconds"] += call.seconds or 0.0
    decisions: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for decision in database.get_decisions(run_id):
        decisions[decision.kind][decision.source] += 1
        if decision.kind == "failure":
            decisions["failure_action"][decision.chosen["action"]] += 1
    artifacts = database.get_artifacts(run_id)
    missing = 0
    for item in artifacts.values():
        missing += len((item.artifact or {}).get("missing", []))
    return {
        "by_role": dict(by_role),
        "decisions": {kind: dict(counts) for kind, counts in decisions.items()},
        "files": len(artifacts),
        "components_missing": missing,
    }


def format_efficiency(data: dict[str, Any]) -> str:
    rows = [
        f"| {role} | {row['calls']:,} | {row['failed']:,} | {row['input_tokens']:,} | "
        f"{row['output_tokens']:,} | {row['seconds'] / 60:,.1f} |"
        for role, row in sorted(data["by_role"].items())
    ]
    lines = [
        "## Model calls",
        "",
        "Minutes add up each call's own time. Calls run at the same time, so the "
        "total is more than the run took.",
        "",
        "| Role | Calls | Failed | Input tokens | Output tokens | Minutes |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
        "## Orchestrator decisions",
        "",
        "Decisions are only made where there was a real choice. \"model\" means "
        "the first reply was used, \"model_retry\" the second, and \"fallback\" "
        "that the fixed rule decided.",
        "",
        "| Kind | Count by source |",
        "| --- | --- |",
    ]
    for kind, counts in sorted(data["decisions"].items()):
        lines.append(f"| {kind} | {', '.join(f'{k}: {v}' for k, v in sorted(counts.items()))} |")
    lines += [
        "",
        f"Worker records: {data['files']} files, {data['components_missing']} "
        "components left without a record.",
        "",
    ]
    return "\n".join(lines)


def _report(database, run_id, folder, evaluation, components, code_version) -> str:
    scored = score_run(database, run_id, evaluation)
    summaries = summarize_by_repository(scored)
    usage = summarize_usage(database.get_docstrings(run_id))
    sessions = summarize_sessions(folder)
    data = efficiency(database, run_id)
    details = {
        **database.get_run_details(run_id),
        "scored_with_commit": code_version,
        "usage": usage,
        "sessions": sessions,
        "efficiency": data,
    }
    write_results(folder, summaries, scored, details)
    text = (
        f"# {run_id}\n\nScored with commit `{code_version}`.\n\n"
        f"{format_tables(summaries)}\n{format_usage(usage, sessions)}\n{format_efficiency(data)}"
    )

    # Compare with the other runs on the same components, if they exist.
    writer = PROFILES[Role.WRITER].identifier
    suffix = SAMPLE_SUFFIX if run_id.endswith(SAMPLE_SUFFIX) else None
    if suffix:
        others = {
            "Baseline 1": f"baseline_1_{writer}{suffix}",
            "Baseline 2": f"baseline_2_{writer}{suffix}",
            "MADoc, fixed order": f"madoc_writer_{writer}{suffix}",
        }
        runs = {}
        for name, other in others.items():
            try:
                database.get_docstrings(other)
            except LookupError:
                continue
            runs[name] = [item for items in score_run(database, other, evaluation).values() for item in items]
        runs["MADoc-R"] = [item for items in scored.values() for item in items]
        independent = {
            item.component_id
            for item in group_by_dependencies(database, components).get((), [])
        }
        text += f"\n# Compared with the other runs\n\n{format_comparison(compare(runs, independent))}"
    path = PROJECT_ROOT / "results" / f"{run_id}.md"
    path.write_text(text, encoding="utf-8")
    return text + f"\nWrote {path}"


if __name__ == "__main__":
    sys.exit(main())
