"""Run MADoc with the agent orchestrator: Qwen runs the job with tools. Then score it.

Qwen is woken up by events (a task finished or failed) and uses tools to see
what is ready and to start tasks or decide problems (orchestrator/agent.py).
The guardian checks every wake-up and corrects whatever Qwen left undone, so
the run always finishes. Workers and writers are the real models
(orchestrator/executor.py). Everything goes into one run: worker records,
docstrings, every model call, and every wake-up as a decision. It can be
stopped and started again.

Test it on itsdangerous's development components:
uv run python -m experiments.run_madoc_agent --itsdangerous

Then run it on the 300-component sample:
uv run python -m experiments.run_madoc_agent --sample

With --no-agent, the guardian alone runs the job by the fixed rule.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from agents.calls import AgentCaller
from agents.worker_prompt import SYSTEM_PROMPT as WORKER_PROMPT
from agents.writer import CONTEXTS, OUTPUT_TOKENS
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
from experiments.run_madoc_r import ITSDANGEROUS_SUFFIX, efficiency, format_efficiency
from experiments.sample import SAMPLE_SUFFIX, get_components
from experiments.targets import DEVELOPMENT_REPOSITORY, get_development
from llm.client import ModelClient, ModelError
from llm.models import PROFILES, Role, check_models
from orchestrator import agent
from orchestrator.agent import Orchestrator, OrchestratorError, WakeRecord
from orchestrator.budget import MemoryBudget
from orchestrator.executor import ModelExecutor
from orchestrator.tasks import build_plan
from storage.database import Database, DatabaseError, Decision
from writer.prompt import SYSTEM_PROMPT as WRITER_PROMPT

TIMEOUT = 3600  # Seconds. A worker request for a large part can take minutes.


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--sample", action="store_true", help="the 300-component sample")
    targets.add_argument(
        "--itsdangerous", action="store_true", help="itsdangerous's development components"
    )
    parser.add_argument("--no-agent", action="store_true", help="the guardian alone")
    parser.add_argument("--worker-slots", type=int, help="fewer worker tasks at once")
    parser.add_argument("--name", default="", help="added to the run's name")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    writer = PROFILES[Role.WRITER]
    prefix = "madoc_guardian" if args.no_agent else "madoc_agent"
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
        OrchestratorError,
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
    worker_slots = args.worker_slots or PROFILES[Role.WORKER].parallel
    writer_slots = PROFILES[Role.WRITER].parallel
    details: dict[str, Any] = {
        "orchestrator": "guardian" if args.no_agent else "agent",
        "models": {
            str(role): client.get_model_details(
                profile.identifier, context_length=profile.context_length
            )
            for role, profile in PROFILES.items()
        },
        "worker_prompt": WORKER_PROMPT,
        "writer_prompt": WRITER_PROMPT,
        "writer_max_tokens": OUTPUT_TOKENS,
        "writer_contexts": list(CONTEXTS),
        "worker_slots": worker_slots,
        "writer_slots": writer_slots,
        "limits": {
            "turns": agent.MAX_TURNS,
            "turns_after_reminder": agent.MAX_TURNS_AFTER_REMINDER,
            "worker_attempts": agent.MAX_WORKER_ATTEMPTS,
            "writer_attempts": agent.MAX_WRITER_ATTEMPTS,
        },
    }
    if not args.no_agent:
        details["orchestrator_prompt"] = agent.SYSTEM_PROMPT
        details["tools"] = agent.TOOLS
    database.create_run(run_id, f"madoc_{details['orchestrator']}", details)

    print("Planning...", flush=True)
    caller = AgentCaller(client, MemoryBudget())
    plan = build_plan(database, components, caller.profiles[Role.WORKER])
    print(
        f"{len(plan.workers)} worker tasks ({len(plan.task_of_file)} files), "
        f"{len(plan.writers)} writer tasks",
        flush=True,
    )
    executor = ModelExecutor(
        plan, caller, database, run_id, WORKER_PROMPT,
        worker_slots=worker_slots, writer_slots=writer_slots,
    )
    restored = executor.restored()

    def save_calls(calls) -> None:
        for call in calls:
            database.save_agent_call(run_id, call)

    def save_wake(record: WakeRecord) -> None:
        database.save_decision(
            run_id,
            Decision(
                kind="wake",
                offered={"events": record.events},
                chosen={
                    "tool_calls": record.tool_calls,
                    "corrections": record.corrections,
                    "turns": record.turns,
                    "reminded": record.reminded,
                    "replies_without_tools": record.replies_without_tools,
                    "model_error": record.model_error,
                    "seconds": round(record.seconds, 2),
                },
                source=record.source,
                started_at=datetime.now(UTC).isoformat(timespec="seconds"),
                rejected=record.invalid_calls or None,
            ),
        )

    orchestrator = Orchestrator(
        plan,
        executor,
        None if args.no_agent else caller,
        worker_slots=worker_slots,
        writer_slots=writer_slots,
        on_calls=save_calls,
        on_wake=save_wake,
        report=lambda line: print(line, flush=True),
        restore=restored,
    )
    started = datetime.now(UTC)
    try:
        state = orchestrator.run()
    finally:
        executor.close()
        record_session(folder, started, len(orchestrator.state.finished_writers) - len(restored[1]))
        # Which contexts each writer used in this session, for the report.
        path = folder / "writer_contexts.json"
        earlier = json.loads(path.read_text()) if path.exists() else {}
        earlier.update(executor.writer_contexts)
        path.write_text(json.dumps(earlier, indent=1) + "\n", encoding="utf-8")
    print(
        f"Finished: {len(state.finished_workers)} worker and {len(state.finished_writers)} "
        f"writer tasks; {len(state.writers_without_docstring)} without a docstring",
        flush=True,
    )


def agent_summary(database: Database, run_id: str, folder) -> dict[str, Any]:
    """How the orchestrator behaved, and how writers that failed were run again."""
    wakes = [item for item in database.get_decisions(run_id) if item.kind == "wake"]
    corrections: Counter[str] = Counter()
    for wake in wakes:
        for item in wake.chosen["corrections"]:
            corrections[
                "decided a problem" if item.startswith("decided")
                else "started a worker" if item.startswith("started W")
                else "started a writer"
            ] += 1
    invalid: Counter[str] = Counter()
    for wake in wakes:
        for item in wake.rejected or []:
            name, _, text = item.partition(":")
            invalid[f"{name}: {_kind(text)}"] += 1
    path = folder / "writer_contexts.json"
    contexts = json.loads(path.read_text()) if path.exists() else {}
    last = Counter(items[-1] for items in contexts.values())
    return {
        "wakes": len(wakes),
        "by_source": dict(Counter(item.source for item in wakes)),
        "turns": sum(item.chosen["turns"] for item in wakes),
        "tool_calls": sum(len(item.chosen["tool_calls"]) for item in wakes),
        "invalid_calls": sum(invalid.values()),
        "invalid_reasons": dict(invalid.most_common(10)),
        "reminded": sum(1 for item in wakes if item.chosen["reminded"]),
        "replies_without_tools": sum(item.chosen["replies_without_tools"] for item in wakes),
        "model_errors": sum(1 for item in wakes if item.chosen["model_error"]),
        "corrections": dict(corrections),
        "seconds": sum(item.chosen["seconds"] for item in wakes),
        "tools_used": dict(
            Counter(call["name"] for item in wakes for call in item.chosen["tool_calls"])
        ),
        "writers_run_again": sum(1 for items in contexts.values() if len(items) > 1),
        "final_writer_context": dict(last),
    }


def _kind(text: str) -> str:
    for key in (
        "not valid JSON", "no tool called", "not a worker task ID", "not a writer task ID",
        "already running", "already finished", "not been listed", "is not ready",
        "no worker slot", "no writer slot", "part size", "not an open problem", "must be",
    ):
        if key in text:
            return key
    return text.strip()[:60]


def format_agent(data: dict[str, Any]) -> str:
    lines = [
        "## The agent orchestrator",
        "",
        "Each wake-up is a short conversation in which Qwen uses tools. \"model\" "
        "means Qwen did everything, \"model+guardian\" that the guardian corrected "
        "something it left undone, and \"guardian\" that Qwen could not act (a "
        "model error), so the guardian did it all.",
        "",
        "| Measurement | Value |",
        "| --- | --- |",
        f"| Wake-ups | {data['wakes']:,} |",
        f"| Wake-ups by source | {', '.join(f'{k}: {v}' for k, v in sorted(data['by_source'].items()))} |",
        f"| Qwen turns | {data['turns']:,} ({data['turns'] / max(data['wakes'], 1):.1f} per wake-up) |",
        f"| Tool calls | {data['tool_calls']:,} |",
        f"| Tool calls refused | {data['invalid_calls']:,} |",
        f"| Reminders | {data['reminded']:,} |",
        f"| Replies without a tool call | {data['replies_without_tools']:,} |",
        f"| Wake-ups with a model error | {data['model_errors']:,} |",
        f"| Guardian corrections | {', '.join(f'{k}: {v}' for k, v in sorted(data['corrections'].items())) or 'none'} |",
        f"| Time in wake-ups | {data['seconds'] / 60:.1f} minutes |",
        f"| Writers run again with less context | {data['writers_run_again']:,} |",
        f"| Context of each docstring's last attempt | {', '.join(f'{k}: {v}' for k, v in sorted(data['final_writer_context'].items()))} |",
        "",
        "Tools used: " + ", ".join(f"{k} {v}" for k, v in sorted(data["tools_used"].items())),
        "",
    ]
    if data["invalid_reasons"]:
        lines += ["Why tool calls were refused:", ""]
        lines += [f"- {reason}: {count}" for reason, count in data["invalid_reasons"].items()]
        lines.append("")
    return "\n".join(lines)


def _report(database, run_id, folder, evaluation, components, code_version) -> str:
    scored = score_run(database, run_id, evaluation)
    summaries = summarize_by_repository(scored)
    usage = summarize_usage(database.get_docstrings(run_id))
    sessions = summarize_sessions(folder)
    data = efficiency(database, run_id)
    behaviour = agent_summary(database, run_id, folder)
    details = {
        **database.get_run_details(run_id),
        "scored_with_commit": code_version,
        "usage": usage,
        "sessions": sessions,
        "efficiency": data,
        "agent": behaviour,
    }
    write_results(folder, summaries, scored, details)
    text = (
        f"# {run_id}\n\nScored with commit `{code_version}`.\n\n"
        f"{format_tables(summaries)}\n{format_usage(usage, sessions)}\n"
        f"{format_efficiency(data)}\n{format_agent(behaviour)}"
    )

    writer = PROFILES[Role.WRITER].identifier
    if run_id.endswith(SAMPLE_SUFFIX):
        others = {
            "Baseline 1": f"baseline_1_{writer}{SAMPLE_SUFFIX}",
            "Baseline 2": f"baseline_2_{writer}{SAMPLE_SUFFIX}",
            "MADoc, fixed order": f"madoc_writer_{writer}{SAMPLE_SUFFIX}",
            "MADoc-R, scheduler": f"madoc_r_{writer}{SAMPLE_SUFFIX}",
        }
    else:
        others = {"MADoc-R, scheduler": f"madoc_r_{writer}{ITSDANGEROUS_SUFFIX}_test1"}
    runs = {}
    for name, other in others.items():
        try:
            if not database.get_docstrings(other):
                continue
        except LookupError:
            continue
        runs[name] = [item for items in score_run(database, other, evaluation).values() for item in items]
    if runs:
        runs["MADoc-R, agent"] = [item for items in scored.values() for item in items]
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
