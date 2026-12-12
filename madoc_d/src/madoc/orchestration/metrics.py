"""Exports for the evaluation team. Read-only over the journal."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from madoc.contracts.repo import RepoIndex
from madoc.orchestration.core import TaskStatus
from madoc.orchestration.journal import RunJournal


EXPORT_FORMAT_VERSION = 1


def export_run(journal: RunJournal, run_id: str, out_dir: str | Path, *,
               index: RepoIndex | None = None, references: Mapping[str, str] | None = None) -> dict[str, Path]:
    """Write the evaluation files into ``out_dir`` (created if missing) and return
    their paths by key. Always:

      docstrings.jsonl  {"run_id", "mode", "config_hash", "component_id", "docstring"}
                        one line per generated docstring, sorted by component_id
      attempts.jsonl    one line per journaled attempt (journal.attempts(run_id))
      run.json          RunInfo fields + status counts + summed usage, plus the
                        system label, agents/policies/config, the last RunSummary,
                        every session and cross-session totals

    Optionally (evaluation tooling passes them; the run itself never sees references):
      components.jsonl  with ``index``: parser ground truth per component (relations
                        + the set MADoc-D's writer tier 1 derives) for retrieval scoring
      references.jsonl  with ``references``: {"component_id", "reference"} per eligible
                        component that has one
    See docs/integration.md for the full schema.
    """
    info = journal.get_run(run_id)
    if info is None:
        raise ValueError(f"run {run_id!r} is not in the journal")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"docstrings": out / "docstrings.jsonl", "attempts": out / "attempts.jsonl", "run": out / "run.json"}

    with paths["docstrings"].open("w", encoding="utf-8") as fh:
        for cid, doc in sorted(journal.docstrings(run_id).items()):
            fh.write(json.dumps({"run_id": run_id, "mode": info.mode, "config_hash": info.config_hash,
                                 "component_id": cid, "docstring": doc}, sort_keys=True) + "\n")

    attempts = journal.attempts(run_id)
    with paths["attempts"].open("w", encoding="utf-8") as fh:
        for a in attempts:
            fh.write(json.dumps(a, sort_keys=True) + "\n")

    counts = {s.value: 0 for s in TaskStatus}
    for st in journal.load_task_states(run_id).values():
        counts[st.status.value] += 1
    usage = {k: sum(a[k] for a in attempts) for k in ("input_tokens", "output_tokens", "llm_calls", "latency_s")}
    meta = journal.meta(run_id)
    sessions = journal.sessions(run_id)
    totals: dict[str, float] = {k: sum(x.get(k, 0) for x in sessions) for k in (
        "wall_time_s", "scheduling_decisions", "scheduling_fallbacks", "context_decisions", "context_fallbacks")}
    for key in ("scheduling_policy_usage", "context_policy_usage"):
        parts = [x[key] for x in sessions if key in x]
        if parts:
            totals[key] = {k: sum(p[k] for p in parts) for k in parts[0]}  # type: ignore[assignment]
    run_info = {
        "format_version": EXPORT_FORMAT_VERSION,
        **dataclasses.asdict(info),
        "system": meta.get("system", info.mode),
        "status_counts": counts,
        "usage": usage,
        "summary": meta.get("summary"),
        "agents": meta.get("agents"),
        "policies": meta.get("policies"),
        "config": meta.get("config"),
        "sessions": sessions,
        "totals": totals,
    }
    paths["run"].write_text(json.dumps(run_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if index is not None:
        if index.content_hash() != info.index_hash:
            raise ValueError(f"index hash {index.content_hash()[:12]} does not match run {run_id!r} "
                             f"({info.index_hash[:12]})")
        paths["components"] = _write_components(index, out / "components.jsonl")
    if references is not None:
        paths["references"] = out / "references.jsonl"
        with paths["references"].open("w", encoding="utf-8") as fh:
            for cid, text in sorted(references.items()):
                fh.write(json.dumps({"component_id": cid, "reference": text}, sort_keys=True) + "\n")
    return paths


def _write_components(index: RepoIndex, path: Path) -> Path:
    from madoc.orchestration.context import _maps, _writer_tier1

    maps = _maps(index)
    with path.open("w", encoding="utf-8") as fh:
        for c in sorted(index.components.values(), key=lambda c: c.component_id):
            children = [x.component_id for x in maps.children.get(c.component_id, [])]
            fh.write(json.dumps({
                "component_id": c.component_id, "file_id": c.file_id, "qualname": c.qualname, "kind": c.kind,
                "eligible": c.eligible, "has_reference": c.has_reference, "parent_id": c.parent_id,
                "bases": list(c.bases), "calls": list(c.calls), "children": sorted(children),
                "madoc_d_tier1": sorted(_writer_tier1(c, index, maps) - {c.component_id}),
            }, sort_keys=True) + "\n")
    return path


def common_successful_components(journal: RunJournal, run_ids: Sequence[str]) -> set[str]:
    """Component ids that have a docstring in EVERY given run: the common
    successful subset the spec asks us to compare quality on."""
    if not run_ids:
        return set()
    common = set(journal.docstrings(run_ids[0]))
    for rid in run_ids[1:]:
        common &= set(journal.docstrings(rid))
    return common
