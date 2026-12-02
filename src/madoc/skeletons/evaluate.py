"""SKELETON evaluation over export directories (``madoc export`` output with
``components.jsonl`` and ``references.jsonl``). It exists to exercise the export
format end to end. The real metrics (ROUGE, METEOR, BLEU, LLM judge) belong to
the evaluation teammate.

    madoc evaluate runs/exports/b1 runs/exports/b2 runs/exports/madoc_d [--out report.json]

Per run:
  * completion   generated docstrings / eligible targets (over ALL targets)
  * cost         tokens, LLM calls, wall time (all sessions)
  * robustness   retries, reductions, context limits, policy decisions/fallbacks
  * retrieval    writers' final-context component refs (incl. reduced ones) vs the
                 parser ground truth ``madoc_d_tier1``: micro precision / recall,
                 at component level and at file level
  * quality      token F1 and ROUGE-L F1 (LCS) vs references, on the COMMON
                 successful subset of all runs given (fair comparison)
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def token_f1(candidate: str, reference: str) -> float:
    c, r = _tokens(candidate), _tokens(reference)
    if not c or not r:
        return 0.0
    rest = list(r)
    overlap = 0
    for t in c:
        if t in rest:
            rest.remove(t)
            overlap += 1
    if overlap == 0:
        return 0.0
    p, rc = overlap / len(c), overlap / len(r)
    return 2 * p * rc / (p + rc)


def rouge_l_f1(candidate: str, reference: str) -> float:
    c, r = _tokens(candidate), _tokens(reference)
    if not c or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for a in c:
        cur = [0]
        for j, b in enumerate(r):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rc = lcs / len(c), lcs / len(r)
    return 2 * p * rc / (p + rc)


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def _load(run_dir: Path) -> dict[str, Any]:
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    comps = {c["component_id"]: c for c in _jsonl(run_dir / "components.jsonl")}
    if not comps:
        raise ValueError(f"{run_dir}: no components.jsonl (export with the index: madoc export SPEC ...)")
    return {
        "dir": run_dir, "info": info, "components": comps,
        "docstrings": {d["component_id"]: d["docstring"] for d in _jsonl(run_dir / "docstrings.jsonl")},
        "references": {r["component_id"]: r["reference"] for r in _jsonl(run_dir / "references.jsonl")},
        "attempts": _jsonl(run_dir / "attempts.jsonl"),
    }


def _retrieval(run: dict[str, Any]) -> dict[str, Any]:
    comps = run["components"]
    last: dict[str, dict[str, Any]] = {}
    for a in run["attempts"]:  # ordered by (task_id, attempt, insertion)
        if a["task_id"].startswith("writer:") and a["manifest"]:
            last[a["task_id"]] = a
    tp = fp = fn = ftp = ffp = ffn = 0
    for tid, a in sorted(last.items()):
        target = tid[len("writer:"):]
        m = a["manifest"]
        items = [tuple(x[:2]) for x in m["included"]] + [tuple(x[:2]) for x in m.get("reduced_from", [])]
        got = {ref for kind, ref in items if kind == "component_semantics" and ref != target and ref in comps}
        gold = set(comps[target]["madoc_d_tier1"]) if target in comps else set()
        tp, fp, fn = tp + len(got & gold), fp + len(got - gold), fn + len(gold - got)
        own = comps[target]["file_id"] if target in comps else None
        got_f = {comps[r]["file_id"] for r in got} | {ref for kind, ref in items
                                                     if kind in ("file_purpose", "dependency_source")}
        gold_f = {comps[r]["file_id"] for r in gold if r in comps}
        got_f.discard(own)
        gold_f.discard(own)
        ftp, ffp, ffn = ftp + len(got_f & gold_f), ffp + len(got_f - gold_f), ffn + len(gold_f - got_f)
    return {"writers_scored": len(last),
            "component_precision": _ratio(tp, tp + fp), "component_recall": _ratio(tp, tp + fn),
            "file_precision": _ratio(ftp, ftp + ffp), "file_recall": _ratio(ftp, ftp + ffn)}


def evaluate(run_dirs: Sequence[str | Path]) -> dict[str, Any]:
    runs = [_load(Path(d)) for d in run_dirs]
    if not runs:
        raise ValueError("no run directories given")
    common = set.intersection(*(set(r["docstrings"]) for r in runs))
    refs = runs[0]["references"]
    scored = sorted(c for c in common if c in refs)
    report: dict[str, Any] = {"common_successful": len(common), "common_with_reference": len(scored), "runs": []}
    for r in runs:
        info, summary = r["info"], r["info"].get("summary") or {}
        totals, usage = info.get("totals", {}), info.get("usage", {})
        targets = sum(1 for c in r["components"].values() if c["eligible"])
        n_docs = len(r["docstrings"])
        report["runs"].append({
            "run_id": info["run_id"], "system": info.get("system", info["mode"]), "status": info["status"],
            "completion": _ratio(n_docs, targets), "docstrings": n_docs, "targets": targets,
            "cost": {"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0),
                     "llm_calls": usage.get("llm_calls", 0), "wall_time_s": round(totals.get("wall_time_s", 0.0), 3),
                     "input_tokens_per_docstring": _ratio(usage.get("input_tokens", 0), n_docs)},
            "robustness": {k: summary.get(k) for k in ("retries", "reductions", "context_limits",
                                                       "policy_decisions", "policy_fallbacks")},
            "retrieval": _retrieval(r),
            "quality_on_common_subset": {
                "n": len(scored),
                "token_f1": _ratio(sum(token_f1(r["docstrings"][c], refs[c]) for c in scored), len(scored)),
                "rouge_l_f1": _ratio(sum(rouge_l_f1(r["docstrings"][c], refs[c]) for c in scored), len(scored)),
            },
        })
    return report


def format_report(report: dict[str, Any]) -> str:
    cols = [("run", lambda r: r["run_id"]), ("system", lambda r: r["system"]),
            ("complete", lambda r: r["completion"]), ("ctx_limit", lambda r: r["robustness"]["context_limits"]),
            ("retries", lambda r: r["robustness"]["retries"]), ("in_tok", lambda r: r["cost"]["input_tokens"]),
            ("calls", lambda r: r["cost"]["llm_calls"]), ("ret_P", lambda r: r["retrieval"]["component_precision"]),
            ("ret_R", lambda r: r["retrieval"]["component_recall"]),
            ("tokF1", lambda r: r["quality_on_common_subset"]["token_f1"]),
            ("ROUGE-L", lambda r: r["quality_on_common_subset"]["rouge_l_f1"])]
    rows = [[h for h, _ in cols]] + [["-" if (v := f(r)) is None else str(v) for _, f in cols] for r in report["runs"]]
    widths = [max(len(row[i]) for row in rows) for i in range(len(cols))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in rows]
    lines.append(f"quality scored on {report['common_with_reference']} components "
                 f"(common successful: {report['common_successful']}). SKELETON metrics, not the real evaluation.")
    return "\n".join(lines)
