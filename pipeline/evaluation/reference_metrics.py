"""Measure how similar a generated docstring is to the original one.

All scores are from 0 to 1. They measure shared words, not whether a docstring
is correct, so a good docstring that is worded differently can score low.

These choices affect the scores, so do not compare them with scores that were
calculated differently:
- ROUGE-L: rouge-score's F1, with stemming. It ignores case and punctuation.
- METEOR: NLTK's version, with its default settings and WordNet synonyms. Text is
  split into words and single punctuation marks, and case is ignored. NLTK
  stems words before it looks for synonyms, so it misses those that stemming
  changes. For example, "car" matches "auto" but not "automobile", which becomes
  "automobil". This is left as it is, so that others can get the same scores.
- BLEU-4: sacreBLEU, with its default "13a" tokenizer. Case matters. Scores for
  one docstring use its default smoothing. With fewer than four words, only the
  word sequences that fit are counted ("effective order").
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import nltk
from nltk.corpus import wordnet
from nltk.translate.meteor_score import meteor_score
from rouge_score.rouge_scorer import RougeScorer
from sacrebleu.metrics import BLEU

from config.paths import NLTK_DATA_DIR

WORDNET_URL = (
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/"
    "wordnet.zip"
)
# Words, including names such as `max_size`, or single punctuation marks.
TOKEN = re.compile(r"\w+|[^\w\s]")


class MissingDataError(Exception):
    """A file that the metrics need has not been downloaded."""


@dataclass(frozen=True)
class ReferenceScores:
    rouge_l: float
    meteor: float
    bleu_4: float


def compare_to_reference(generated: str, reference: str) -> ReferenceScores:
    """Score one docstring. An empty docstring scores 0."""
    if not generated.strip() or not reference.strip():
        return ReferenceScores(0.0, 0.0, 0.0)
    _load_wordnet()
    rouge = _rouge_scorer().score(target=reference, prediction=generated)
    bleu = _sentence_bleu().sentence_score(generated, [reference])
    return ReferenceScores(
        rouge_l=rouge["rougeL"].fmeasure,
        meteor=meteor_score([TOKEN.findall(reference)], TOKEN.findall(generated)),
        # Rounding can otherwise put a perfect score slightly above 1.
        bleu_4=min(bleu.score / 100, 1.0),
    )


def corpus_bleu_4(generated: Sequence[str], references: Sequence[str]) -> float | None:
    """Score many docstrings together, which is the usual way to report BLEU.

    This is not the average of their separate scores. Longer docstrings count
    for more.
    """
    if len(generated) != len(references):
        raise ValueError("each docstring needs one reference")
    if not generated:
        return None
    score = BLEU().corpus_score(list(generated), [list(references)]).score
    return min(score / 100, 1.0)


@cache
def _rouge_scorer() -> RougeScorer:
    return RougeScorer(["rougeL"], use_stemmer=True)


@cache
def _sentence_bleu() -> BLEU:
    return BLEU(effective_order=True)


@cache
def _load_wordnet() -> None:
    # Only use this folder, so that every computer uses the same data.
    nltk.data.path[:] = [str(NLTK_DATA_DIR)]
    try:
        wordnet.ensure_loaded()
    except LookupError as error:
        path = NLTK_DATA_DIR / "corpora" / "wordnet.zip"
        raise MissingDataError(
            f"METEOR needs WordNet. Download {WORDNET_URL} to {path}"
        ) from error
