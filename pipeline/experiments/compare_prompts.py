"""Compare the writer prompts on components that are not used for evaluation.

Run with: uv run python -m experiments.compare_prompts
"""

import argparse
import json

from config.paths import DATABASE_PATH, DATA_DIR
from evaluation.report import summarize_by_repository
from experiments.baseline_1 import run_baseline_1, score_run
from experiments.generation import read_saved_responses
from experiments.prompt_candidates import PROMPTS
from experiments.targets import get_development
from llm.client import ModelClient, ModelSettings
from storage.database import Database


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gemma-4-e4b")
    # Results differ between runs, so one run cannot show a small improvement.
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--score-only", action="store_true", help="score the saved responses again"
    )
    args = parser.parse_args()

    client = ModelClient()
    settings = ModelSettings(args.model)
    summaries = {}
    with Database(DATABASE_PATH) as database:
        development = get_development(database)
        components = [item for items in development.values() for item in items]
        for repeat in range(1, args.repeats + 1):
            for name, prompt in PROMPTS.items():
                run_id = f"prompts_{args.model}_{name}_{repeat}"
                if args.score_only:
                    changed = read_saved_responses(database, run_id)
                    print(f"{changed} results changed in {run_id}")
                else:
                    run_baseline_1(
                        database, run_id, components, prompt, client, settings
                    )
                scored = score_run(database, run_id, development)
                summaries[run_id] = summarize_by_repository(scored)
                print(f"finished {run_id}", flush=True)

    path = DATA_DIR / "results" / f"prompts_{args.model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
