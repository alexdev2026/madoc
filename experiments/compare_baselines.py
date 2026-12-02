"""Compare Baseline 1 and Baseline 2 for one model, after running both.

Both runs are scored again from their saved responses, with the same code.
The model is not used.

Run with: uv run python -m experiments.compare_baselines --model granite-4-h-tiny
Add --sample to compare the runs on the 300-component sample.
"""

import argparse
import json
import sys
from collections.abc import Collection, Mapping
from typing import Any

from config.paths import DATA_DIR, DATABASE_PATH, PROJECT_ROOT
from evaluation.reference_metrics import MissingDataError
from evaluation.report import ScoredDocstring, summarize
from experiments.baseline_1 import score_run
from experiments.baseline_2 import group_by_dependencies
from experiments.results import (
    UncommittedChangesError,
    format_comparison,
    get_code_version,
)
from experiments.sample import get_components
from storage.database import Database, DatabaseError

ALL = "All components"
BOTH_USABLE = "Both baselines gave a usable docstring"
WITH_DEPENDENCIES = "Components whose files have dependencies"
WITHOUT_DEPENDENCIES = "Components whose files have no dependencies"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--sample", action="store_true", help="compare the runs on the 300-component sample"
    )
    args = parser.parse_args()
    try:
        code_version = get_code_version()
        with Database(DATABASE_PATH) as database:
            evaluation, suffix = get_components(database, sample=args.sample)
            components = [item for items in evaluation.values() for item in items]
            independent = {
                item.component_id
                for item in group_by_dependencies(database, components).get((), [])
            }
            first, second = (
                [
                    item
                    for items in score_run(
                        database, f"baseline_{number}_{args.model}{suffix}", evaluation
                    ).values()
                    for item in items
                ]
                for number in (1, 2)
            )
    except (
        DatabaseError,
        LookupError,
        MissingDataError,
        UncommittedChangesError,
    ) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1

    comparison = compare(first, second, independent)
    name = f"comparison_{args.model}{suffix}"
    data = {"scored_with_commit": code_version, "results": comparison}
    path = DATA_DIR / "results" / f"{name}.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    table = format_comparison(comparison)
    report = PROJECT_ROOT / "results" / f"{name}.md"
    report.write_text(
        f"# Baseline 1 and Baseline 2 with {args.model}\n\n"
        f"Scored with commit `{code_version}`.\n\n{table}",
        encoding="utf-8",
    )
    print(table)
    print(f"Wrote {report}")
    return 0


def compare(
    first: Collection[ScoredDocstring],
    second: Collection[ScoredDocstring],
    independent: Collection[str],
) -> dict[str, Mapping[str, Any]]:
    """Summarize both runs for all components, and for some groups of them.

    A run can look better on the components it succeeded with because they were
    easier. Each group therefore has the same components for both runs.
    `independent` has the IDs of those without dependencies. Both baselines
    have the same input for these, so differences between their scores do not
    come from the context.
    """
    runs = [{item.component.component_id: item for item in run} for run in (first, second)]
    if runs[0].keys() != runs[1].keys():
        raise ValueError("the runs do not have the same components")
    ids = runs[0].keys()
    groups = {
        ALL: ids,
        BOTH_USABLE: {item for item in ids if all(run[item].docstring for run in runs)},
        WITH_DEPENDENCIES: ids - set(independent),
        WITHOUT_DEPENDENCIES: ids & set(independent),
    }
    return {
        name: {
            f"Baseline {number}": summarize(run[item] for item in ids if item in group)
            for number, run in enumerate(runs, start=1)
        }
        for name, group in groups.items()
    }


if __name__ == "__main__":
    sys.exit(main())
