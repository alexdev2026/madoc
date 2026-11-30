"""Write the results of a run as files."""

import json
import subprocess
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from config.paths import PROJECT_ROOT
from evaluation.report import ScoredDocstring
from storage.database import GeneratedDocstring

type Summaries = Mapping[str, Mapping[str, Any]]


class UncommittedChangesError(Exception):
    """The results could not be traced to one version of the code."""


def get_code_version() -> str:
    """Return the current Git commit, if there are no changes since then."""
    changes = _git("status", "--porcelain")
    if changes:
        raise UncommittedChangesError(f"commit these changes first:\n{changes}")
    return _git("rev-parse", "HEAD")


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def summarize_usage(results: Mapping[str, GeneratedDocstring]) -> dict[str, Any]:
    """Add up the tokens and time used, and count each kind of error."""
    items = list(results.values())
    inputs = [item.input_tokens for item in items if item.input_tokens is not None]
    return {
        "requests": len(items),
        "input_tokens": sum(inputs),
        "largest_input_tokens": max(inputs, default=None),
        "output_tokens": sum(item.output_tokens or 0 for item in items),
        "reasoning_tokens": sum(item.reasoning_tokens or 0 for item in items),
        # Requests overlap, so this is longer than the run took.
        "request_seconds": sum(item.seconds or 0 for item in items),
        "errors": dict(Counter(item.error for item in items if item.error)),
    }


def write_results(
    folder: Path,
    summaries: Summaries,
    scored: Mapping[str, list[ScoredDocstring]],
    details: Mapping[str, Any],
) -> None:
    """Write the summary, and the score of every docstring."""
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"details": details, "results": summaries}
    (folder / "summary.json").write_text(_to_json(summary, indent=2) + "\n")
    lines = [
        _to_json(
            {
                "repository": repository_id,
                "component_id": item.component.component_id,
                "kind": item.component.kind,
                "original": item.component.docstring,
                "generated": item.docstring,
                "code_preserved": item.code_preserved,
                "static": asdict(item.static),
                "reference": asdict(item.reference) if item.reference else None,
            }
        )
        for repository_id, items in scored.items()
        for item in items
    ]
    (folder / "docstrings.jsonl").write_text("".join(f"{line}\n" for line in lines))


def format_tables(summaries: Summaries) -> str:
    """Create Markdown tables of the main results."""
    static = [
        (
            name,
            f"{item['targets']:,}",
            _percent(item["static"]["coverage"]),
            _percent(item["static"]["code_preserved"]),
            _percent(item["static"]["google_style"]),
            _score(item["static"]["parameter_precision"]),
            _score(item["static"]["parameter_recall"]),
            f"{_score(item['static']['parameter_f1'])} "
            f"({item['static']['parameters_expected']:,})",
            f"{_percent(item['static']['exception_coverage'])} "
            f"({item['static']['exceptions_expected']:,})",
            f"{_percent(item['static']['returns_correct'])} "
            f"({item['static']['returns_checked']:,})",
        )
        for name, item in summaries.items()
    ]
    tables = [
        "## Static checks",
        "The numbers in brackets show how many items each score is based on.",
        _table(
            "Repository|Targets|Coverage|Code preserved|Google style|"
            "Parameter precision|Parameter recall|Parameter F1|"
            "Exception coverage|Returns/Yields correct",
            static,
        ),
    ]
    for key, title in (
        ("reference", "Similarity to the original docstrings"),
        (
            "reference_10_words_or_more",
            "Similarity to original docstrings with at least 10 words",
        ),
    ):
        rows = [
            (
                name,
                f"{item[key]['compared']:,}",
                _score(item[key]["rouge_l"]),
                _score(item[key]["meteor"]),
                _score(item[key]["bleu_4"]),
                _score(item[key]["corpus_bleu_4"]),
            )
            for name, item in summaries.items()
        ]
        header = "Repository|Compared|ROUGE-L|METEOR|BLEU-4 (average)|BLEU-4 (corpus)"
        tables.extend([f"## {title}", _table(header, rows)])
    return "\n\n".join(tables) + "\n"


def _table(header: str, rows: list[tuple[str, ...]]) -> str:
    columns = header.split("|")
    lines = [columns, ["---"] * len(columns), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _percent(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def _score(value: float | None) -> str:
    return "–" if value is None else f"{value:.3f}"


def _to_json(value: Any, indent: int | None = None) -> str:
    # Escape non-ASCII characters, because docstrings can contain some that
    # cannot be saved as UTF-8.
    return json.dumps(value, indent=indent)
