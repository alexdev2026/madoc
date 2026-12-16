"""Write the generated docstrings of a scored dataset as flat files for another evaluation
(e.g. human grading): for each target component, its code (docstrings removed, as the
writer saw it), the original docstring (the reference) and every system's docstring.

    python3 scripts/team/export_docstrings.py RESULTS_DIR [OUT_DIR]

RESULTS_DIR is what scripts/team/score.sh writes (work/results/sample, or a copy pulled
from Great Lakes): it reads scored.jsonl and score.db there. OUT_DIR (default
RESULTS_DIR/docstrings) gets:

  components.jsonl  one line per component: component_id, repository, path, kind,
                    qualified_name, signature, code, reference, systems:
                    {label: {"docstring": str | null, "error": str | null}}
  docstrings.csv    one row per component and system (the same data, long format;
                    opens in a spreadsheet): component_id, repository, path, kind,
                    qualified_name, system, usable, docstring, error, reference, code

A null docstring is a reply that could not be used (error says why: code instead of a
docstring, cut off at max_tokens, context limit...). Standard library only.
"""

import csv
import json
import sqlite3
import sys
from pathlib import Path

# Labels score.sh gives their saved Mac runs (--saved), by run ID in their database.
SAVED_RUNS = {
    "Baseline 1 (their Mac/MLX run)": "baseline_1_gemma-4-e2b_sample",
    "Baseline 2 (their Mac/MLX run)": "baseline_2_gemma-4-e2b_sample",
    "MADoc fixed order (their Mac/MLX run)": "madoc_writer_gemma-4-e2b_sample",
}


def main(argv: list[str]) -> int:
    if not 1 <= len(argv) <= 2:
        print(__doc__)
        return 2
    results = Path(argv[0])
    out = Path(argv[1]) if len(argv) == 2 else results / "docstrings"
    rows = [json.loads(line) for line in (results / "scored.jsonl").open(encoding="utf-8")]
    db = sqlite3.connect(f"file:{results / 'score.db'}?mode=ro", uri=True)

    systems = list(dict.fromkeys(row["system"] for row in rows))  # in the comparison's order
    errors: dict[tuple[str, str], str] = {}
    for label in systems:
        run_id = SAVED_RUNS.get(label, f"madoc_export:{label}")
        for component_id, error in db.execute(
                "select component_id, error from generated_docstrings where run_id = ?", (run_id,)):
            if error:
                errors[(label, component_id)] = error

    sources: dict[str, list[str]] = {}
    components: dict[str, dict] = {}
    for row in rows:
        c = row["component"]
        cid = c["component_id"]
        if cid not in components:
            file_id = cid.rsplit("::", 1)[0]
            if file_id not in sources:
                found = db.execute("select cleaned_source from files where file_id = ?", (file_id,)).fetchone()
                sources[file_id] = (found[0] if found else "").splitlines()
            lines = c["lines"]
            components[cid] = {
                "component_id": cid,
                "repository": cid.split("::", 1)[0],
                "path": file_id.split("::", 1)[1],
                "kind": c["kind"],
                "qualified_name": c["qualified_name"],
                "signature": c["signature"],
                "code": "\n".join(sources[file_id][lines["cleaned_start"] - 1:lines["cleaned_end"]]),
                "reference": c["docstring"],
                "systems": {},
            }
        docstring = row["docstring"] or None
        components[cid]["systems"][row["system"]] = {
            "docstring": docstring,
            "error": None if docstring else errors.get((row["system"], cid), "no usable docstring"),
        }

    out.mkdir(parents=True, exist_ok=True)
    with (out / "components.jsonl").open("w", encoding="utf-8") as f:
        for item in components.values():
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (out / "docstrings.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["component_id", "repository", "path", "kind", "qualified_name", "system", "usable",
                         "docstring", "error", "reference", "code"])
        for item in components.values():
            for label in systems:
                s = item["systems"].get(label)
                if s is None:
                    continue
                writer.writerow([item["component_id"], item["repository"], item["path"], item["kind"],
                                 item["qualified_name"], label, "yes" if s["docstring"] else "no",
                                 s["docstring"] or "", s["error"] or "", item["reference"], item["code"]])

    print(f"{len(components)} components, {len(systems)} systems -> {out}/components.jsonl, {out}/docstrings.csv")
    for label in systems:
        usable = sum(1 for item in components.values() if (item["systems"].get(label) or {}).get("docstring"))
        print(f"  {label}: {usable}/{len(components)} usable")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
