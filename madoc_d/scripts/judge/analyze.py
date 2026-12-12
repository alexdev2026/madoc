"""Analyse judge runs: means with paired bootstrap 95% intervals, paired differences for the key
comparisons, the split by dependency use, factual errors, and agreement between two judges.

    python3 scripts/judge/analyze.py RUN_DIR [RUN_DIR ...] [--check RUN_DIR] [--retest RUN_DIR]
                                     [--out REPORT.md]

RUN_DIR is a judge.py run (key.jsonl + replies.jsonl). Several RUN_DIRs of the same judge and
rubric are merged (e.g. MADoc-R's docstrings graded later with --candidates MADoc-R). --check
is a second judge's run (e.g. Sonnet on the 60-component subset): agreement is computed on the
docstrings both graded. --retest is the same judge grading some docstrings again: how
consistent it is with itself.

A candidate with no usable docstring scores 1 on every criterion (as a failure counts in the
other metrics). repository_awareness only exists for targets that use code from other files.
"overall" is the mean of the criteria a docstring has. Two views are reported: all components
(failures included) and only components where every system gave a usable docstring (the
docstring text itself). Standard library only.
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import CRITERIA  # noqa: E402

ORDER = ["Baseline 1", "Baseline 2", "MADoc-R", "MADoc-D", "Original docstring"]
ALL = CRITERIA + ["overall"]
COMPARISONS = [("MADoc-D", "Baseline 2"), ("MADoc-D", "Baseline 1"),
               ("MADoc-R", "MADoc-D"), ("Baseline 1", "Original docstring"), ("Baseline 2", "Original docstring"),
               ("MADoc-D", "Original docstring")]
BOOTSTRAP = 2000


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_many(run_dirs: list[Path]) -> tuple[dict, dict]:
    """Merge runs of one judge; refuse runs with another model or rubric."""
    configs = [json.loads((d / "config.json").read_text()) for d in run_dirs]
    for c in configs[1:]:
        if (c["model"], c.get("rubric")) != (configs[0]["model"], configs[0].get("rubric")):
            raise SystemExit(f"cannot merge runs with different models or rubrics: {configs}")
    scores, meta = {}, {}
    for d in run_dirs:
        s, m = load(d)
        meta |= m
        for cid, by in s.items():
            scores.setdefault(cid, {}).update(by)
    return scores, meta


def load(run_dir: Path) -> tuple[dict, dict]:
    """scores[component][candidate] = {criterion: value, "errors": n}; meta[component] = uses_other_files.
    Candidates with a usable docstring but no parsed reply yet are left out."""
    key = read_jsonl(run_dir / "key.jsonl")
    replies = {r["custom_id"]: r for r in read_jsonl(run_dir / "replies.jsonl") if r["parsed"] is not None}
    scores: dict[str, dict[str, dict]] = {}
    meta: dict[str, bool] = {}
    for k in key:
        cid, uses = k["component_id"], k["uses_other_files"]
        meta[cid] = uses
        criteria = [c for c in CRITERIA if uses or c != "repository_awareness"]
        if not k["usable"]:
            row = {c: 1 for c in criteria} | {"errors": None, "failed": True}
        elif k["custom_id"] in replies:
            parsed = replies[k["custom_id"]]["parsed"]
            row = {c: parsed["scores"][c] for c in criteria} | {"errors": len(parsed["factual_errors"]), "failed": False}
        else:
            continue
        row["overall"] = sum(row[c] for c in criteria) / len(criteria)
        row["words"] = k.get("words")
        scores.setdefault(cid, {})[k["candidate"]] = row
    return scores, meta


def systems_in(scores: dict) -> list[str]:
    found = {s for by in scores.values() for s in by}
    return [s for s in ORDER if s in found] + sorted(found - set(ORDER))


def complete(scores: dict, systems: list[str], usable_only: bool) -> list[str]:
    ids = []
    for cid, by in sorted(scores.items()):
        if all(s in by for s in systems) and not (usable_only and any(by[s]["failed"] for s in systems)):
            ids.append(cid)
    return ids


def values(scores, ids, system, criterion):
    return [scores[c][system][criterion] for c in ids if criterion in scores[c][system]]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap(ids: list[str], stat, seed: int = 0) -> tuple[float, float, float]:
    """stat(ids) on the components, and a percentile 95% interval by resampling components."""
    rng = random.Random(seed)
    point = stat(ids)
    samples = sorted(stat([rng.choice(ids) for _ in ids]) for _ in range(BOOTSTRAP))
    return point, samples[int(0.025 * BOOTSTRAP)], samples[int(0.975 * BOOTSTRAP) - 1]


def fmt(point, lo, hi, signed=False):
    sign = "+" if signed else ""
    return f"{point:{sign}.2f} [{lo:{sign}.2f}, {hi:{sign}.2f}]"


def means_table(scores, ids, systems) -> list[str]:
    lines = ["| Criterion | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    for crit in ALL:
        cells = []
        for s in systems:
            sub = [c for c in ids if crit in scores[c][s]]
            if not sub:
                cells.append("–")
                continue
            cells.append(fmt(*bootstrap(sub, lambda b: mean([scores[c][s][crit] for c in b]))))
        lines.append(f"| {crit} | " + " | ".join(cells) + " |")
    return lines


def diff_table(scores, ids, systems, criteria=ALL) -> list[str]:
    pairs = [(a, b) for a, b in COMPARISONS if a in systems and b in systems]
    lines = ["| Comparison | " + " | ".join(criteria) + " |", "|---|" + "---|" * len(criteria)]
    for a, b in pairs:
        cells = []
        for crit in criteria:
            sub = [c for c in ids if crit in scores[c][a]]
            if not sub:
                cells.append("–")
                continue
            point, lo, hi = bootstrap(sub, lambda bs: mean([scores[c][a][crit] - scores[c][b][crit] for c in bs]))
            mark = " *" if lo > 0 or hi < 0 else ""
            cells.append(fmt(point, lo, hi, signed=True) + mark)
        lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Paired over the same components; [95% bootstrap interval]; * = interval excludes 0.")
    return lines


def errors_table(scores, ids, systems) -> list[str]:
    lines = ["| System | Usable docstrings | Factual errors per usable docstring | Share with ≥1 error |", "|---|---|---|---|"]
    for s in systems:
        graded = [scores[c][s]["errors"] for c in ids if not scores[c][s]["failed"]]
        lines.append(f"| {s} | {len(graded)}/{len(ids)} | {mean(graded):.2f} | "
                     f"{mean([1 if e else 0 for e in graded]):.0%} |")
    return lines


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sxy / (sx * sy) if sx and sy else float("nan")


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def weighted_kappa(x: list[int], y: list[int], k: int = 5) -> float:
    """Quadratically weighted Cohen's kappa for scores 1..k."""
    n = len(x)
    obs = [[0] * k for _ in range(k)]
    for a, b in zip(x, y):
        obs[a - 1][b - 1] += 1
    row = [sum(obs[i]) for i in range(k)]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = [[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]
    o = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k)) / n
    e = sum(w[i][j] * row[i] * col[j] for i in range(k) for j in range(k)) / n / n
    return 1 - o / e if e else float("nan")


def agreement(main, check, systems) -> list[str]:
    pairs = [(c, s) for c in sorted(check) for s in check[c]
             if c in main and s in main[c] and not check[c][s]["failed"] and not main[c][s]["failed"]]
    lines = [f"Docstrings graded by both judges: {len(pairs)} (on {len({c for c, _ in pairs})} components).", "",
             "| Criterion | n | Spearman | Weighted kappa | Exact agreement | Within 1 point | Mean (main) | Mean (check) |",
             "|---|---|---|---|---|---|---|---|"]
    for crit in ALL:
        both = [(main[c][s][crit], check[c][s][crit]) for c, s in pairs if crit in main[c][s]]
        if not both:
            continue
        x, y = [a for a, _ in both], [b for _, b in both]
        kappa = weighted_kappa(x, y) if crit != "overall" else float("nan")
        lines.append(f"| {crit} | {len(both)} | {spearman(x, y):.2f} | "
                     f"{'–' if crit == 'overall' else f'{kappa:.2f}'} | "
                     f"{mean([a == b for a, b in both]):.0%} | {mean([abs(a - b) <= 1 for a, b in both]):.0%} | "
                     f"{mean(x):.2f} | {mean(y):.2f} |")
    shared = [c for c in complete(check, systems, False) if c in main and all(s in main[c] for s in systems)]
    order_main = sorted(systems, key=lambda s: -mean([main[c][s]["overall"] for c in shared]))
    order_check = sorted(systems, key=lambda s: -mean([check[c][s]["overall"] for c in shared]))
    lines += ["", f"System order by overall score on the {len(shared)} shared components (failures count 1):",
              "- main judge:  " + " > ".join(f"{s} ({mean([main[c][s]['overall'] for c in shared]):.2f})" for s in order_main),
              "- check judge: " + " > ".join(f"{s} ({mean([check[c][s]['overall'] for c in shared]):.2f})" for s in order_check),
              f"- same order: {'yes' if order_main == order_check else 'no'}"]
    return lines


def length_check(scores, ids, systems) -> list[str]:
    """Verbosity bias: does a longer docstring get a higher score?"""
    lines = ["| | n | Spearman(words, clarity) | Spearman(words, overall) | Median words |", "|---|---|---|---|---|"]
    groups = [(s, [(c, s) for c in ids if not scores[c][s]["failed"]]) for s in systems]
    groups.append(("all systems pooled", [p for _, g in groups for p in g]))
    for name, pairs in groups:
        pairs = [(c, s) for c, s in pairs if scores[c][s].get("words") is not None]
        if len(pairs) < 3:
            continue
        words = [scores[c][s]["words"] for c, s in pairs]
        lines.append(f"| {name} | {len(pairs)} | {spearman(words, [scores[c][s]['clarity'] for c, s in pairs]):.2f} | "
                     f"{spearman(words, [scores[c][s]['overall'] for c, s in pairs]):.2f} | {sorted(words)[len(words) // 2]} |")
    lines += ["", "Within one component, how often the longer of two usable docstrings scored higher overall "
              "(50% = length does not matter): " + within_component_length(scores, ids, systems)]
    return lines


def within_component_length(scores, ids, systems) -> str:
    wins = ties = n = 0
    for c in ids:
        usable = [s for s in systems if not scores[c][s]["failed"] and scores[c][s].get("words") is not None]
        for i, a in enumerate(usable):
            for b in usable[i + 1:]:
                ra, rb = scores[c][a], scores[c][b]
                if ra["words"] == rb["words"]:
                    continue
                longer, shorter = (ra, rb) if ra["words"] > rb["words"] else (rb, ra)
                n += 1
                wins += longer["overall"] > shorter["overall"]
                ties += longer["overall"] == shorter["overall"]
    if not n:
        return "–"
    return f"{wins / n:.0%} higher, {ties / n:.0%} equal, {(n - wins - ties) / n:.0%} lower ({n} pairs)"


def report(run_dirs: list[Path], check_dir: Path | None, retest_dir: Path | None = None) -> str:
    scores, meta = load_many(run_dirs)
    systems = systems_in(scores)
    config = json.loads((run_dirs[0] / "config.json").read_text())
    out = [f"# LLM judge results (exploratory): {config['model']}, rubric {config.get('rubric')}, "
           f"run {', '.join(f'`{d.name}`' for d in run_dirs)}", ""]
    for title, usable_only in (("All components (an unusable reply scores 1)", False),
                               ("Only components where every system gave a usable docstring", True)):
        ids = complete(scores, systems, usable_only)
        dep = [c for c in ids if meta[c]]
        out += [f"## {title}: {len(ids)} components ({len(dep)} use code from other files)", "",
                "### Mean score per system, 1-5 [95% bootstrap interval]", ""] + means_table(scores, ids, systems)
        out += ["", "### Paired differences", ""] + diff_table(scores, ids, systems)
        for name, sub in (("uses code from other files", dep), ("uses no code from other files", [c for c in ids if not meta[c]])):
            if sub:
                out += ["", f"### Paired differences, targets that {name} ({len(sub)})", ""] + diff_table(scores, sub, systems)
        out += [""]
    ids = complete(scores, systems, False)
    out += ["## Factual errors found by the judge", ""] + errors_table(scores, ids, systems)
    out += ["", "## Verbosity check: docstring length vs score (usable docstrings)", ""] + length_check(scores, ids, systems)
    missing = sum(sum(1 for k in read_jsonl(d / "key.jsonl") if k["usable"])
                  - len({r["custom_id"] for r in read_jsonl(d / "replies.jsonl") if r["parsed"] is not None})
                  for d in run_dirs)
    out += ["", f"Usable docstrings not (yet) graded: {missing}."]
    for title, other_dir in (("Agreement between judges", check_dir), ("Consistency: the same judge grading again", retest_dir)):
        if other_dir:
            other, _ = load(other_dir)
            other_config = json.loads((other_dir / "config.json").read_text())
            if other_config.get("rubric") != config.get("rubric"):
                out += ["", f"WARNING: {other_dir.name} used a different rubric ({other_config.get('rubric')})."]
            out += ["", f"## {title}: {config['model']} (main) vs {other_config['model']} (`{other_dir.name}`)", ""]
            out += agreement(scores, other, systems)
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--check")
    parser.add_argument("--retest")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    text = report([Path(d) for d in args.run_dirs], Path(args.check) if args.check else None,
                  Path(args.retest) if args.retest else None)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
