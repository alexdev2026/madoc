"""Judge sensitivity test: can the judge tell a docstring that states a fact about the called
code correctly (A) from one that leaves it out (B) and one that states it wrongly (C)?

    python3 scripts/judge/sensitivity/sensitivity.py build JUDGE_INPUTS OUT.jsonl
    python3 scripts/judge/judge.py prepare OUT.jsonl RUN_DIR --model ...   (then run)
    python3 scripts/judge/sensitivity/sensitivity.py analyze RUN_DIR [RUN_DIR ...]

variants.json (hand-written) holds, per target that calls a function in another file, a
correct base docstring with a {FACT} slot, a correct sentence and a wrong sentence about
what the called code does. A, B and C differ only in that slot, so a score difference can
only come from it. The candidate names (A, B, C) never reach the judge.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import analyze  # noqa: E402

CRITERIA = ["repository_awareness", "functional_correctness", "faithfulness", "completeness",
            "clarity", "practical_usefulness", "overall"]


def render(base: str, fact: str) -> str:
    text = base.replace("{FACT}", fact)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build(inputs: Path, out: Path) -> int:
    variants = json.loads((HERE / "variants.json").read_text())
    items = [json.loads(line) for line in inputs.open(encoding="utf-8")]
    rows = []
    for v in variants:
        found = [i for i in items if i["component_id"].endswith(v["component"])]
        assert len(found) == 1, (v["component"], len(found))
        item = dict(found[0])
        assert item["uses_other_files"]
        fill = {"A": v["correct"], "B": v.get("omitted", ""), "C": v["wrong"]}
        item["candidates"] = {k: {"docstring": render(v["base"], s), "error": None} for k, s in fill.items()}
        rows.append(item)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} targets x 3 variants -> {out}")
    return 0


def analyse(run_dirs: list[Path]) -> int:
    for run_dir in run_dirs:
        scores, _ = analyze.load(run_dir)
        model = json.loads((run_dir / "config.json").read_text())["model"]
        ids = sorted(c for c in scores if all(k in scores[c] for k in "ABC"))
        print(f"\n## {model} ({run_dir.name}), {len(ids)} targets\n")
        print("| Criterion | A correct | B left out | C wrong | A>B | A>C | B>C | A>=B>=C on all |")
        print("|---|---|---|---|---|---|---|---|")
        for crit in CRITERIA:
            a, b, c = ([scores[i][k][crit] for i in ids] for k in "ABC")
            pairs = lambda x, y: f"{sum(p > q for p, q in zip(x, y))}/{sum(p < q for p, q in zip(x, y))}"  # noqa: E731
            order = sum(p >= q >= r for p, q, r in zip(a, b, c))
            print(f"| {crit} | {analyze.mean(a):.2f} | {analyze.mean(b):.2f} | {analyze.mean(c):.2f} | "
                  f"{pairs(a, b)} | {pairs(a, c)} | {pairs(b, c)} | {order}/{len(ids)} |")
        print("\nA>B etc.: targets where the first scored higher / lower.")
        flagged = sum(1 for i in ids if scores[i]["C"]["errors"])
        print(f"Wrong version C has at least one factual error listed: {flagged}/{len(ids)}; "
              f"A: {sum(1 for i in ids if scores[i]['A']['errors'])}/{len(ids)}; "
              f"B: {sum(1 for i in ids if scores[i]['B']['errors'])}/{len(ids)}")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        sys.exit(build(Path(sys.argv[2]), Path(sys.argv[3])))
    if sys.argv[1:2] == ["analyze"]:
        sys.exit(analyse([Path(p) for p in sys.argv[2:]]))
    print(__doc__)
    sys.exit(2)
