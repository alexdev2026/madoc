"""Write the results of a run as files."""

import json
import subprocess
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import mean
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


def record_session(folder: Path, started: datetime, generated: int) -> None:
    """Save how long one part of a run took, up to now.

    A run that is stopped and continued has one part for each time. The time
    between them is not counted. Nothing is saved if there were no new results.
    """
    if generated == 0:
        return
    finished = datetime.now(started.tzinfo)
    session = {
        "started": started.isoformat(timespec="seconds"),
        "finished": finished.isoformat(timespec="seconds"),
        "seconds": (finished - started).total_seconds(),
        "generated": generated,
    }
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "sessions.jsonl").open("a") as file:
        file.write(_to_json(session) + "\n")


def summarize_sessions(folder: Path) -> dict[str, Any]:
    """Add up the time of every recorded part of a run.

    Compare `generated` with the number of requests. If it is lower, some parts
    were not recorded, so the total time is too short.
    """
    path = folder / "sessions.jsonl"
    lines = path.read_text().splitlines() if path.is_file() else []
    sessions = [json.loads(line) for line in lines]
    return {
        "sessions": len(sessions),
        "generated": sum(session["generated"] for session in sessions),
        "seconds": sum(session["seconds"] for session in sessions),
    }


def summarize_usage(results: Mapping[str, GeneratedDocstring]) -> dict[str, Any]:
    """Add up the tokens and time used, and count each kind of error.

    The context used by a request is its input and output tokens together. Only
    requests that the model replied to are counted.
    """
    items = list(results.values())
    inputs = [item.input_tokens for item in items if item.input_tokens is not None]
    context = [
        item.input_tokens + (item.output_tokens or 0)
        for item in items
        if item.input_tokens is not None
    ]
    return {
        "context_tokens": {
            "requests": len(context),
            "average": mean(context) if context else None,
            "min": min(context, default=None),
            "max": max(context, default=None),
        },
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


def format_usage(usage: Mapping[str, Any], sessions: Mapping[str, Any]) -> str:
    """Create a Markdown table of the time and context that a run used."""
    context = usage["context_tokens"]
    time = "not recorded"
    if sessions["sessions"]:
        minutes, seconds = divmod(round(sessions["seconds"]), 60)
        hours, minutes = divmod(minutes, 60)
        time = f"{hours}h {minutes}m {seconds}s"
        if sessions["generated"] < usage["requests"]:
            time += " (incomplete, because some parts were not recorded)"
    average = "–" if context["average"] is None else f"{context['average']:,.1f}"
    rows = [
        ("Total generation time, without scoring", time),
        ("Average context used (input + output tokens)", average),
        ("Minimum context used", _number(context["min"])),
        ("Maximum context used", _number(context["max"])),
        ("Replies included in the context numbers", _number(context["requests"])),
    ]
    return f"## Time and context\n\n{_table('Measurement|Value', rows)}\n"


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
            _percent(item["static"]["returns_strict"]),
        )
        for name, item in summaries.items()
    ]
    tables = [
        "## Static checks",
        "The numbers in brackets show how many items each score is based on.",
        "Returns/Yields follows Google's guide. A summary that starts with "
        '"Return(s)" or "Yield(s)" can replace the section, and `Returns: None` '
        "is accepted if nothing is returned. Only how the summary starts is "
        "checked, not whether it explains the result. The strict rule only "
        "checks which sections are used. It was the main rule until both "
        "Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because "
        "the rule was changed after seeing those results. Section headings and "
        "`None` also stopped counting as made-up parameters at that point.",
        _table(
            "Repository|Targets|Coverage|Code preserved|Google style|"
            "Parameter precision|Parameter recall|Parameter F1|"
            "Exception coverage|Returns/Yields correct|Returns/Yields (strict rule)",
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


def format_comparison(comparison: Mapping[str, Summaries]) -> str:
    """Create a Markdown table that compares runs on the same components."""
    parts = [
        "Both rows in a table are for the same components. A docstring that "
        "could not be used counts as a failure."
    ]
    for group, summaries in comparison.items():
        rows = [
            (
                name,
                f"{item['targets']:,}",
                _percent(item["static"]["coverage"]),
                _percent(item["static"]["google_style"]),
                _score(item["static"]["parameter_precision"]),
                _score(item["static"]["parameter_recall"]),
                _score(item["static"]["parameter_f1"]),
                _percent(item["static"]["exception_coverage"]),
                _percent(item["static"]["returns_correct"]),
                _percent(item["static"]["returns_strict"]),
                _score(item["reference"]["rouge_l"]),
                _score(item["reference"]["meteor"]),
                _score(item["reference"]["bleu_4"]),
                _score(item["reference"]["corpus_bleu_4"]),
            )
            for name, item in summaries.items()
        ]
        header = (
            "Run|Targets|Coverage|Google style|Parameter precision|"
            "Parameter recall|Parameter F1|Exception coverage|"
            "Returns/Yields correct|Returns/Yields (strict rule)|"
            "ROUGE-L|METEOR|BLEU-4 (average)|BLEU-4 (corpus)"
        )
        parts.extend([f"## {group}", _table(header, rows)])
    return "\n\n".join(parts) + "\n"


def _table(header: str, rows: list[tuple[str, ...]]) -> str:
    columns = header.split("|")
    lines = [columns, ["---"] * len(columns), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _number(value: int | None) -> str:
    return "–" if value is None else f"{value:,}"


def _percent(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def _score(value: float | None) -> str:
    return "–" if value is None else f"{value:.3f}"


def _to_json(value: Any, indent: int | None = None) -> str:
    # Escape non-ASCII characters, because docstrings can contain some that
    # cannot be saved as UTF-8.
    return json.dumps(value, indent=indent)
