"""Score generated docstrings and combine the scores.

A missing docstring is scored as if it were empty. Leaving it out would make a
model look better for failing on difficult components.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from statistics import mean
from typing import Any

from evaluation.reference_metrics import (
    ReferenceScores,
    compare_to_reference,
    corpus_bleu_4,
)
from evaluation.static_checks import Counts, StaticResult, check_docstring
from preprocessing.metadata import ClassComponent, FunctionComponent
from writer.insertion import InsertionError, insert_docstring

# Shorter original docstrings often say less than a good generated one, which
# makes text similarity less useful.
DETAILED_REFERENCE_WORDS = 10


@dataclass(frozen=True)
class ScoredDocstring:
    component: ClassComponent | FunctionComponent
    docstring: str | None
    static: StaticResult
    # Whether adding it to the file only changed the docstring.
    code_preserved: bool
    reference: ReferenceScores | None  # None if it cannot be compared.


def score_docstring(
    component: ClassComponent | FunctionComponent,
    docstring: str | None,
    cleaned_source: str,
    *,
    compare: bool,
) -> ScoredDocstring:
    """Score one docstring. `compare` says if its original can be compared."""
    code_preserved = False
    if docstring:
        try:
            insert_docstring(cleaned_source, component, docstring)
            code_preserved = True
        except InsertionError:
            pass
    return ScoredDocstring(
        component=component,
        docstring=docstring,
        static=check_docstring(docstring or "", component),
        code_preserved=code_preserved,
        reference=(
            compare_to_reference(docstring or "", component.docstring or "")
            if compare
            else None
        ),
    )


def summarize(scored: Iterable[ScoredDocstring]) -> dict[str, Any]:
    """Combine scores. A value is None if nothing could be scored.

    Parameters and exceptions are added up before calculating their scores, so
    components with more of them count for more.
    """
    items = list(scored)
    generated = [item for item in items if item.docstring]
    parameters = sum(
        (item.static.parameters for item in items if item.static.parameters),
        Counts(),
    )
    expected_exceptions = sum(item.static.exceptions_expected for item in items)
    returns = [
        item.static.returns_correct
        for item in items
        if item.static.returns_correct is not None
    ]
    returns_strict = [
        item.static.returns_strict
        for item in items
        if item.static.returns_strict is not None
    ]
    compared = [item for item in items if item.reference is not None]
    detailed = [
        item
        for item in compared
        if _count_words(item.component.docstring) >= DETAILED_REFERENCE_WORDS
    ]
    problems = Counter(
        problem for item in generated for problem in item.static.problems
    )
    return {
        "targets": len(items),
        "static": {
            "coverage": _mean([bool(item.docstring) for item in items]),
            "code_preserved": _mean([item.code_preserved for item in items]),
            "google_style": _mean([item.static.is_google_style for item in items]),
            "parameter_precision": parameters.precision,
            "parameter_recall": parameters.recall,
            "parameter_f1": parameters.f1,
            "parameters_expected": parameters.correct + parameters.missing,
            "exception_coverage": (
                sum(item.static.exceptions_found for item in items)
                / expected_exceptions
                if expected_exceptions
                else None
            ),
            "exceptions_expected": expected_exceptions,
            "returns_correct": _mean(returns),
            "returns_strict": _mean(returns_strict),
            "returns_checked": len(returns),
            "format_problems": dict(problems.most_common()),
        },
        "reference": _summarize_reference(compared),
        "reference_10_words_or_more": _summarize_reference(detailed),
        "average_words": _mean([_count_words(item.docstring) for item in generated]),
        "average_reference_words": _mean(
            [_count_words(item.component.docstring) for item in compared]
        ),
    }


def summarize_by_repository(
    scored: Mapping[str, list[ScoredDocstring]],
) -> dict[str, dict[str, Any]]:
    """Summarize each repository, and all of their components together."""
    summaries = {name: summarize(items) for name, items in scored.items()}
    summaries["all"] = summarize(item for items in scored.values() for item in items)
    return summaries


def _summarize_reference(items: list[ScoredDocstring]) -> dict[str, Any]:
    scores = [item.reference for item in items if item.reference is not None]
    return {
        "compared": len(items),
        "rouge_l": _mean([score.rouge_l for score in scores]),
        "meteor": _mean([score.meteor for score in scores]),
        "bleu_4": _mean([score.bleu_4 for score in scores]),
        "corpus_bleu_4": corpus_bleu_4(
            [item.docstring or "" for item in items],
            [item.component.docstring or "" for item in items],
        ),
    }


def _mean(values: list[float] | list[bool] | list[int]) -> float | None:
    return mean(float(value) for value in values) if values else None


def _count_words(text: str | None) -> int:
    return len((text or "").split())
