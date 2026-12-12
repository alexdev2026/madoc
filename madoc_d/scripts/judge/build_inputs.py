"""Build the LLM judge's input: per target component, its code, the code it uses, and every
candidate docstring (each system's, and the original one).

    python3 scripts/judge/build_inputs.py RESULTS_DIR [OUT_FILE] [--add LABEL=FILE.jsonl ...]

RESULTS_DIR is a scored results directory (scored.jsonl + score.db, e.g.
greatlakes-results/sample-final/work/results/sample). OUT_FILE defaults to
RESULTS_DIR/judge/judge_inputs.jsonl. --add adds another system's docstrings later (e.g.
MADoc-R): a JSONL file with one {"component_id", "docstring", "error"} per line.

Which code a target "uses" follows the teammates' writer (agents/writer.py
select_dependencies + agents/context.py referenced_components): references made inside the
target and its nested components, plus imports scoped to them; module-level code does not
count. Unlike the writer, the judge gets the *cleaned source* of those components (docstrings
removed), never MADoc's worker summaries, so no system grades itself. Components in other
files are the "dependencies" (what repository awareness is about); components of the target's
own file that it calls are given too, labelled as same-file context, because some of the
systems saw the whole file and could otherwise be marked down for true statements the judge
cannot check. The whole block is capped (MAX_CONTEXT_TOKENS, estimated); what is cut is
recorded.

Standard library only.
"""

import json
import sqlite3
import sys
from pathlib import Path

# The systems to grade, by their label in scored.jsonl -> the label the judge files use.
# Baselines: the teammates' Mac runs (the table already shared with them).
SYSTEMS = {
    "Baseline 1 (their Mac/MLX run)": "Baseline 1",
    "Baseline 2 (their Mac/MLX run)": "Baseline 2",
    "MADoc-D": "MADoc-D",
}
ORIGINAL = "Original docstring"
SAVED_RUNS = {  # run IDs of the saved Mac runs in score.db (for error messages)
    "Baseline 1 (their Mac/MLX run)": "baseline_1_gemma-4-e2b_sample",
    "Baseline 2 (their Mac/MLX run)": "baseline_2_gemma-4-e2b_sample",
}

CHARS_PER_TOKEN = 3.0        # rough estimate for code; the pilot measures the real count
MAX_CONTEXT_TOKENS = 6000    # all dependency + same-file code for one target
MAX_ONE_COMPONENT_TOKENS = 2000  # one large class must not crowd out everything else


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


class Repo:
    """Read-only access to score.db: sources, components and imports."""

    def __init__(self, db_path: Path):
        self.db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        self._sources: dict[str, list[str]] = {}
        self._components: dict[str, list[dict]] = {}

    def lines(self, file_id: str) -> list[str]:
        if file_id not in self._sources:
            row = self.db.execute("select cleaned_source from files where file_id = ?", (file_id,)).fetchone()
            # Only "\n" ends a line (as in the teammates' get_component_source).
            self._sources[file_id] = row[0].split("\n") if row else []
        return self._sources[file_id]

    def components(self, file_id: str) -> list[dict]:
        if file_id not in self._components:
            self._components[file_id] = [
                json.loads(m) for (m,) in self.db.execute(
                    "select metadata from components where file_id = ? order by position", (file_id,))]
        return self._components[file_id]

    def component(self, component_id: str) -> dict | None:
        file_id = component_id.rsplit("::", 1)[0]
        return next((c for c in self.components(file_id) if c["component_id"] == component_id), None)

    def source(self, component: dict) -> str:
        file_id = component["component_id"].rsplit("::", 1)[0]
        lines = component["lines"]
        return "\n".join(self.lines(file_id)[lines["cleaned_start"] - 1:lines["cleaned_end"]])

    def scoped_imports(self, file_id: str, scope_ids: set[str]) -> list[dict]:
        found = []
        for (m,) in self.db.execute("select metadata from imports where file_id = ? order by position", (file_id,)):
            item = json.loads(m)
            if item["scope_id"] in scope_ids and item.get("resolution"):
                found.append(item)
        return found


def used_components(repo: Repo, component_id: str) -> tuple[dict[str, bool], dict[str, bool]]:
    """Components the target uses: (other files, same file), each {component_id: called?}."""
    file_id = component_id.rsplit("::", 1)[0]
    own = [c for c in repo.components(file_id)
           if c["component_id"] == component_id or c["component_id"].startswith(component_id + ".")]
    own_ids = {c["component_id"] for c in own}
    targets: list[tuple[dict, bool]] = []
    for c in own:
        for ref in c["references"]:
            targets.extend((t, bool(ref.get("is_call"))) for t in ref["targets"])
    for item in repo.scoped_imports(file_id, own_ids):
        targets.extend((t, False) for t in item["resolution"]["targets"])

    other: dict[str, bool] = {}
    same: dict[str, bool] = {}
    for target, called in targets:
        dep = target.get("component_id")
        if not dep or not target.get("file_id") or dep in own_ids:
            continue
        if component_id.startswith(dep + "."):  # the class a method belongs to: too big, not "used"
            continue
        bucket = other if target["file_id"] != file_id else same
        bucket[dep] = bucket.get(dep, False) or called
    return other, same


def context_for(repo: Repo, component_id: str) -> dict:
    other, same = used_components(repo, component_id)
    # Order: other files before same file; called before only mentioned; then by stable ID.
    ordered = ([(d, "other_file", other[d]) for d in sorted(other, key=lambda d: (not other[d], d))]
               + [(d, "same_file", same[d]) for d in sorted(same, key=lambda d: (not same[d], d))])
    included, omitted, budget = [], [], MAX_CONTEXT_TOKENS
    for dep_id, where, called in ordered:
        comp = repo.component(dep_id)
        if comp is None:
            omitted.append(dep_id)
            continue
        source = repo.source(comp)
        truncated = False
        limit = min(MAX_ONE_COMPONENT_TOKENS, budget)
        if estimate_tokens(source) > limit:
            if limit < 200:  # not worth a stub: record it as cut
                omitted.append(dep_id)
                continue
            source = source[:int(limit * CHARS_PER_TOKEN)].rsplit("\n", 1)[0] + "\n    # ... [rest cut for length]"
            truncated = True
        budget -= estimate_tokens(source)
        included.append({
            "component_id": dep_id,
            "where": where,
            "path": dep_id.split("::")[1],
            "qualified_name": comp["qualified_name"],
            "kind": comp["kind"],
            "called": called,
            "truncated": truncated,
            "source": source,
        })
    return {
        "dependencies": included,
        "deps_other_file": len(other),
        "deps_other_files_n_files": len({d.split("::")[1] for d in other}),
        "deps_same_file": len(same),
        "deps_omitted": omitted,
        "deps_truncated": sum(1 for d in included if d["truncated"]),
        "context_tokens_est": MAX_CONTEXT_TOKENS - budget,
    }


def load_extra(spec: str) -> tuple[str, dict[str, dict]]:
    label, _, path = spec.partition("=")
    rows = {}
    for line in Path(path).open(encoding="utf-8"):
        item = json.loads(line)
        rows[item["component_id"]] = {"docstring": item.get("docstring") or None,
                                      "error": item.get("error") or (None if item.get("docstring") else "no usable docstring")}
    return label, rows


def build(results: Path, extras: list[str]) -> list[dict]:
    rows = [json.loads(line) for line in (results / "scored.jsonl").open(encoding="utf-8")]
    repo = Repo(results / "score.db")
    errors: dict[tuple[str, str], str] = {}
    for label in SYSTEMS:
        run_id = SAVED_RUNS.get(label, f"madoc_export:{label}")
        for cid, error in repo.db.execute(
                "select component_id, error from generated_docstrings where run_id = ?", (run_id,)):
            if error:
                errors[(label, cid)] = error
    extra = [load_extra(spec) for spec in extras]

    items: dict[str, dict] = {}
    for row in rows:
        if row["system"] not in SYSTEMS:
            continue
        c = row["component"]
        cid = c["component_id"]
        if cid not in items:
            code = repo.source(c)
            parent = repo.component(c["parent_id"]) if c.get("parent_id") else None
            items[cid] = {
                "component_id": cid,
                "repository": cid.split("::", 1)[0],
                "path": cid.split("::")[1],
                "kind": c["kind"],
                "qualified_name": c["qualified_name"],
                "parent_signature": parent["signature"] if parent else None,
                "code": code,
                "code_lines": code.count("\n") + 1,
                "code_tokens_est": estimate_tokens(code),
                **context_for(repo, cid),
                "candidates": {ORIGINAL: {"docstring": c["docstring"], "error": None}},
            }
            items[cid]["uses_other_files"] = items[cid]["deps_other_file"] > 0
        docstring = row["docstring"] or None
        items[cid]["candidates"][SYSTEMS[row["system"]]] = {
            "docstring": docstring,
            "error": None if docstring else errors.get((row["system"], cid), "no usable docstring"),
        }
    for label, by_id in extra:
        for cid, item in items.items():
            item["candidates"][label] = by_id.get(cid, {"docstring": None, "error": "missing from " + label})
    return sorted(items.values(), key=lambda item: item["component_id"])


def main(argv: list[str]) -> int:
    extras = [argv[i + 1] for i, a in enumerate(argv) if a == "--add"]
    positional = [a for i, a in enumerate(argv) if a != "--add" and (i == 0 or argv[i - 1] != "--add")]
    if not 1 <= len(positional) <= 2:
        print(__doc__)
        return 2
    results = Path(positional[0])
    out = Path(positional[1]) if len(positional) == 2 else results / "judge" / "judge_inputs.jsonl"
    items = build(results, extras)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    uses = sum(item["uses_other_files"] for item in items)
    print(f"{len(items)} components -> {out}")
    print(f"  use code from other files: {uses}; none: {len(items) - uses}")
    print(f"  dependency context cut for {sum(1 for i in items if i['deps_truncated'] or i['deps_omitted'])} targets")
    labels = list(items[0]["candidates"]) if items else []
    for label in labels:
        usable = sum(1 for item in items if item["candidates"][label]["docstring"])
        print(f"  {label}: {usable}/{len(items)} usable")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
