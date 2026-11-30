"""Exports for the evaluation team. Read-only over the journal."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

from madoc.orchestration.core import TaskStatus
from madoc.orchestration.journal import RunJournal


def export_run(journal: RunJournal, run_id: str, out_dir: str | Path) -> dict[str, Path]:
    """Write three files into ``out_dir`` (created if missing) and return their paths
    keyed "docstrings", "attempts", "run":

      docstrings.jsonl  {"run_id", "mode", "config_hash", "component_id", "docstring"}
                        one line per generated docstring, sorted by component_id
      attempts.jsonl    one line per journaled attempt (journal.attempts(run_id))
      run.json          RunInfo fields + status counts + summed usage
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
    run_info = {**dataclasses.asdict(info), "status_counts": counts, "usage": usage}
    paths["run"].write_text(json.dumps(run_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return paths


def common_successful_components(journal: RunJournal, run_ids: Sequence[str]) -> set[str]:
    """Component ids that have a docstring in EVERY given run: the common
    successful subset the spec asks us to compare quality on."""
    if not run_ids:
        return set()
    common = set(journal.docstrings(run_ids[0]))
    for rid in run_ids[1:]:
        common &= set(journal.docstrings(rid))
    return common
