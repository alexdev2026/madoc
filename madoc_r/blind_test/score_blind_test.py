"""Score the blind test: how often raters preferred MADoc over the original docstring.

Standard library only. Put the CSV files the raters sent back in one folder
(or list them), then run from the repository root:

    python -m blind_test.score_blind_test results_folder/
    python -m blind_test.score_blind_test a.csv b.csv c.csv d.csv
"""

import csv
import json
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent


def two_sided_sign_test(wins: int, total: int) -> float:
    """Exact binomial test against 50/50 preference."""
    if total == 0:
        return 1.0
    tail = min(wins, total - wins)
    p = sum(comb(total, k) for k in range(tail + 1)) / 2**total
    return min(1.0, 2 * p)


def main(arguments: list[str]) -> None:
    if not arguments:
        sys.exit(__doc__)
    paths: list[Path] = []
    for argument in arguments:
        path = Path(argument)
        paths += sorted(path.glob("*.csv")) if path.is_dir() else [path]

    key = json.loads((HERE / "answer_key.json").read_text(encoding="utf-8"))
    golden = {
        item["item_id"]: item
        for item in json.loads((HERE / "golden_dataset.json").read_text(encoding="utf-8"))["items"]
    }

    rows, seen = [], set()
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                item_id, choice = row["item_id"], row["choice"].strip().upper()
                if item_id not in key:
                    print(f"warning: {path.name}: unknown item {item_id}, skipped")
                    continue
                if key[item_id]["rater_key"] != row["rater_key"]:
                    print(f"warning: {path.name}: {item_id} belongs to another key")
                if (row["rater_key"], item_id) in seen:
                    print(f"warning: {path.name}: {item_id} answered twice, later answer kept")
                    rows = [r for r in rows if (r["rater_key"], r["item_id"]) != (row["rater_key"], item_id)]
                seen.add((row["rater_key"], item_id))
                if choice not in ("A", "B"):
                    print(f"warning: {path.name}: {item_id} has no choice, skipped")
                    continue
                rows.append({
                    **row,
                    "preferred": "MADoc" if choice == key[item_id]["madoc_side"] else "Ground truth",
                    "repository": golden[item_id]["repository"],
                    "kind": golden[item_id]["kind"],
                })

    def report(title: str, group_of) -> None:
        groups: dict[str, list[dict]] = {}
        for row in rows:
            groups.setdefault(group_of(row), []).append(row)
        print(f"\n{title}")
        print(f"{'':<22}{'n':>4}{'MADoc':>8}{'Truth':>8}{'MADoc %':>10}{'p (sign)':>11}")
        for name in sorted(groups):
            group = groups[name]
            wins = sum(r["preferred"] == "MADoc" for r in group)
            print(f"{name:<22}{len(group):>4}{wins:>8}{len(group) - wins:>8}"
                  f"{100 * wins / len(group):>9.1f}%{two_sided_sign_test(wins, len(group)):>11.3f}")

    report("By rater", lambda r: r["rater_name"] or r["rater_key"])
    report("By repository", lambda r: r["repository"])
    report("By component kind", lambda r: r["kind"])
    report("Overall", lambda r: "all")
    missing = sorted(set(key) - {r["item_id"] for r in rows})
    if missing:
        print(f"\nNo answer yet for {len(missing)} of {len(key)} items: {', '.join(missing)}")

    out = HERE / "blind_test_results.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        fields = ["rater_key", "rater_name", "item_id", "repository", "kind", "choice", "preferred",
                  "seconds_on_item", "comment"]
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["item_id"]))
    print(f"\nPer-item results written to {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
