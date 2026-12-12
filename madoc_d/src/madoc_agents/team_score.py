"""Score orchestrator run exports with the teammates' evaluation, and compare
the systems with their own tables. Runs in THEIR environment (Python 3.14, nltk,
rouge-score, sacrebleu: `uv sync --frozen` in their repository):

    cd work/team && uv run --frozen python ../../src/madoc_agents/team_score.py \\
        --team-repo . --database ../team.db --out ../results/itsdangerous \\
        --system "Baseline 1=../runs/itsdangerous/exports/team-itsdangerous-baseline_1" \\
        --system "Baseline 2=../runs/itsdangerous/exports/team-itsdangerous-baseline_2" \\
        --system "MADoc-D=../runs/itsdangerous/exports/team-itsdangerous-madoc_d"

A system may list several export folders (``LABEL=DIR1,DIR2``; one per sample
repository). ``--saved "LABEL=run_id"`` adds a run already in their database
(e.g. their own MLX runs, ``baseline_1_gemma-4-e2b_sample``) for reference.

Their database is never changed: the exports are written into a fresh scratch
copy (``--out``/score.db) under run IDs "madoc_export:<LABEL>", then scored with
``experiments.baseline_1.score_run`` and compared with
``experiments.run_madoc.compare`` / ``experiments.results.format_comparison``.
The targets are the exports' eligible components, the same for every system;
a component without a docstring counts as a failure, as in their runs.

Writes ``comparison.md`` (their quality tables + our run table: completion,
tokens, calls, wall time, retries, context limits), ``comparison.json`` and
``scored.jsonl`` (one line per system and component) to ``--out``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_export(folders: list[Path]) -> dict[str, Any]:
    """Docstrings, targets, per-writer usage and run totals of one system."""
    docs: dict[str, str] = {}
    targets: list[str] = []
    writer_usage: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    last_error: dict[str, str] = {}
    totals = defaultdict(float)
    systems = set()
    for folder in folders:
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        systems.add(run["system"])
        targets += [c["component_id"] for c in _read_jsonl(folder / "components.jsonl") if c["eligible"]]
        docs.update({d["component_id"]: d["docstring"] for d in _read_jsonl(folder / "docstrings.jsonl")})
        for a in _read_jsonl(folder / "attempts.jsonl"):
            if a["task_id"].startswith("writer:"):
                cid = a["task_id"].removeprefix("writer:")
                for k in ("input_tokens", "output_tokens", "latency_s"):
                    writer_usage[cid][k] += a[k] or 0
                if a["error"]:
                    last_error[cid] = a["error"]
        s = run["summary"]
        totals["tasks"] += sum(run["status_counts"].values())
        totals["succeeded"] += run["status_counts"]["succeeded"]
        totals["failed"] += run["status_counts"]["failed"] + run["status_counts"]["blocked"] \
            + run["status_counts"]["skipped"]
        totals["context_limits"] += s["context_limits"]
        totals["retries"] += s["retries"]
        totals["llm_calls"] += run["usage"]["llm_calls"]
        totals["input_tokens"] += run["usage"]["input_tokens"]
        totals["output_tokens"] += run["usage"]["output_tokens"]
        totals["wall_time_s"] += sum(x.get("wall_time_s", 0.0) or 0.0 for x in run["sessions"]) \
            if run.get("sessions") else run["totals"].get("wall_time_s", 0.0)
        for kind, counts in s["by_kind"].items():
            totals[f"{kind}_tasks"] += sum(counts.values())
    return dict(docs=docs, targets=sorted(set(targets)), writer_usage=writer_usage, last_error=last_error,
                totals=dict(totals), systems=sorted(systems))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--team-repo", required=True)
    ap.add_argument("--database", required=True, help="their database (a copy is made; it is not changed)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--system", action="append", default=[], help="LABEL=EXPORT_DIR[,EXPORT_DIR...]")
    ap.add_argument("--saved", action="append", default=[], help="LABEL=RUN_ID already in their database")
    ap.add_argument("--sample", action="store_true",
                    help="targets = their 300-component sample (the exports must cover exactly these)")
    args = ap.parse_args(argv)

    repo = Path(args.team_repo).resolve()
    sys.path.insert(0, str(repo))
    from experiments.baseline_1 import score_run
    from experiments.baseline_2 import group_by_dependencies
    from experiments.results import format_comparison
    from experiments.run_madoc import compare
    from storage.database import Database, GeneratedDocstring

    args.out.mkdir(parents=True, exist_ok=True)
    scratch = args.out / "score.db"
    shutil.copyfile(args.database, scratch)
    for suffix in ("-wal", "-shm"):
        Path(str(scratch) + suffix).unlink(missing_ok=True)

    exports = {}
    for item in args.system:
        label, _, dirs = item.partition("=")
        exports[label] = load_export([Path(d) for d in dirs.split(",") if d])
    target_sets = {label: tuple(e["targets"]) for label, e in exports.items()}
    if len(set(target_sets.values())) > 1:
        print("the systems were run on different targets:", {k: len(v) for k, v in target_sets.items()},
              file=sys.stderr)
        return 2
    targets = next(iter(target_sets.values()), ())
    if args.sample:
        ids = json.loads((repo / "experiments" / "sample_components.json").read_text(encoding="utf-8"))
        sample = tuple(sorted(i for items in ids.values() for i in items))
        if exports and targets != sample:
            print(f"the exports cover {len(targets)} targets, not the {len(sample)} of the sample", file=sys.stderr)
            return 2
        targets = sample
    if not targets:
        print("no targets: give --system exports or --sample", file=sys.stderr)
        return 2

    with Database(scratch) as db:
        components = [db.get_component(cid) for cid in targets]
        evaluation: dict[str, list[Any]] = defaultdict(list)
        for c in components:
            evaluation[c.component_id.split("::", 1)[0]].append(c)
        runs: dict[str, list[Any]] = {}
        for label, e in exports.items():
            run_id = f"madoc_export:{label}"
            db.create_run(run_id, "madoc_export", {"systems": e["systems"]})
            for cid in targets:
                u = e["writer_usage"].get(cid, {})
                db.save_docstring(run_id, GeneratedDocstring(
                    component_id=cid, input_hash="madoc-export", docstring=e["docs"].get(cid),
                    error=None if cid in e["docs"] else e["last_error"].get(cid, "no docstring"),
                    input_tokens=int(u.get("input_tokens", 0)), output_tokens=int(u.get("output_tokens", 0)),
                    seconds=float(u.get("latency_s", 0.0))))
            runs[label] = [s for items in score_run(db, run_id, evaluation).values() for s in items]
        for item in args.saved:
            label, _, run_id = item.partition("=")
            if not db.get_docstrings(run_id):
                print(f"saved run {run_id} not found in the database", file=sys.stderr)
                return 2
            runs[label] = [s for items in score_run(db, run_id, evaluation).values() for s in items]
        independent = {c.component_id for c in group_by_dependencies(db, components).get((), [])}
        comparison = compare(runs, independent)

    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    run_rows = []
    for label, e in exports.items():
        t = e["totals"]
        n = len(targets)
        done = sum(1 for cid in targets if cid in e["docs"])
        run_rows.append(
            f"| {label} | {done}/{n} ({100 * done / n:.1f}%) | {int(t.get('worker_tasks', 0))} | "
            f"{int(t['llm_calls']):,} | {int(t['input_tokens']):,} | {int(t['output_tokens']):,} | "
            f"{t['wall_time_s'] / 60:.1f} | {int(t['retries'])} | {int(t['context_limits'])} | "
            f"{int(t['failed'])} |")
    md = [
        f"# MADoc systems scored with the teammates' evaluation\n",
        f"Targets: {len(targets)} components. Scored with their code at commit `{commit.strip()}`.\n",
        "## Runs (orchestrator records; tokens and calls include workers)\n",
        "| System | Docstrings | Worker tasks | LLM calls | Input tokens | Output tokens | Wall time (min) "
        "| Retries | Context limits | Failed tasks |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *run_rows,
        "",
        format_comparison(comparison),
    ]
    (args.out / "comparison.md").write_text("\n".join(md), encoding="utf-8")
    (args.out / "comparison.json").write_text(json.dumps(
        {"targets": len(targets), "team_commit": commit.strip(), "results": comparison,
         "runs": {k: e["totals"] for k, e in exports.items()}}, indent=2, default=str) + "\n", encoding="utf-8")
    with (args.out / "scored.jsonl").open("w", encoding="utf-8") as fh:
        for label, items in runs.items():
            for s in items:
                row = dataclasses.asdict(s) if dataclasses.is_dataclass(s) else dict(vars(s))
                fh.write(json.dumps({"system": label, **row}, default=str) + "\n")
    print((args.out / "comparison.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
