"""Run Baseline 1 or 2 on the evaluation components, then score it.

This can be stopped and started again at any time.

Run with: uv run python -m experiments.run_baseline 1 --model gemma-4-e4b
Add --sample to run on the 300-component sample instead.
"""

import argparse
import sys
from datetime import UTC, datetime

from config.paths import DATA_DIR, DATABASE_PATH, PROJECT_ROOT
from evaluation.reference_metrics import MissingDataError
from evaluation.report import summarize_by_repository
from experiments.baseline_1 import run_baseline_1, score_run
from experiments.baseline_2 import run_baseline_2
from experiments.generation import read_saved_responses
from experiments.results import (
    UncommittedChangesError,
    format_tables,
    format_usage,
    get_code_version,
    record_session,
    summarize_sessions,
    summarize_usage,
    write_results,
)
from experiments.sample import SAMPLE_SUFFIX, get_components
from llm.client import ModelClient, ModelError, ModelSettings
from storage.database import Database, DatabaseError
from writer.prompt import SYSTEM_PROMPT

RUN = {1: run_baseline_1, 2: run_baseline_2}
# In seconds. Reading a long context can take several minutes, and stopping a
# request early would look like a failure of the model.
TIMEOUT = {1: 600, 2: 3600}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", type=int, choices=RUN)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--score-only", action="store_true", help="score the saved responses again"
    )
    parser.add_argument(
        "--sample", action="store_true", help="use the 300-component sample"
    )
    args = parser.parse_args()
    suffix = SAMPLE_SUFFIX if args.sample else ""
    run_id = f"baseline_{args.baseline}_{args.model}{suffix}"
    # The full results include the repositories' docstrings, so they stay out of
    # Git. The report only has the scores.
    folder = DATA_DIR / "results" / run_id
    generated = 0

    def on_progress(done: int, total: int) -> None:
        nonlocal generated
        generated = done
        _print_progress(done, total)

    try:
        code_version = get_code_version()
        with Database(DATABASE_PATH) as database:
            evaluation, _ = get_components(database, sample=args.sample)
            if args.score_only:
                changed = read_saved_responses(database, run_id)
                print(f"{changed} results changed")
            else:
                components = [item for items in evaluation.values() for item in items]
                started = datetime.now(UTC)
                try:
                    RUN[args.baseline](
                        database,
                        run_id,
                        components,
                        SYSTEM_PROMPT,
                        ModelClient(timeout=TIMEOUT[args.baseline]),
                        ModelSettings(args.model),
                        on_progress,
                    )
                finally:
                    record_session(folder, started, generated)
            scored = score_run(database, run_id, evaluation)
            summaries = summarize_by_repository(scored)
            usage = summarize_usage(database.get_docstrings(run_id))
            sessions = summarize_sessions(folder)
            details = {
                **database.get_run_details(run_id),
                "scored_with_commit": code_version,
                "usage": usage,
                "sessions": sessions,
            }
    except (
        DatabaseError,
        LookupError,  # The run or a component is not in the database.
        MissingDataError,
        ModelError,
        UncommittedChangesError,
    ) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1

    write_results(folder, summaries, scored, details)
    report = PROJECT_ROOT / "results" / f"{run_id}.md"
    report.parent.mkdir(exist_ok=True)
    tables = f"{format_tables(summaries)}\n{format_usage(usage, sessions)}"
    report.write_text(
        f"# Baseline {args.baseline} with {args.model}"
        f"{' (300-component sample)' if args.sample else ''}\n\n"
        f"Scored with commit `{code_version}`.\n\n{tables}",
        encoding="utf-8",
    )
    print(tables)
    print(f"Wrote {report}")
    return 0


def _print_progress(done: int, total: int) -> None:
    if done % 100 == 0 or done == total:
        print(f"{done} of {total}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
