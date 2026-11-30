"""Exports for the evaluation team. Read-only over the journal."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from madoc.orchestration.journal import RunJournal


def export_run(journal: RunJournal, run_id: str, out_dir: str | Path) -> dict[str, Path]:
    """Write three files into ``out_dir`` (created if missing) and return their paths
    keyed "docstrings", "attempts", "run":

      docstrings.jsonl  {"run_id", "mode", "config_hash", "component_id", "docstring"}
                        one line per generated docstring, sorted by component_id
      attempts.jsonl    one line per journaled attempt (journal.attempts(run_id))
      run.json          RunInfo fields + status counts + summed usage
    """
    raise NotImplementedError


def common_successful_components(journal: RunJournal, run_ids: Sequence[str]) -> set[str]:
    """Component ids that have a docstring in EVERY given run: the common
    successful subset the spec asks us to compare quality on."""
    raise NotImplementedError
