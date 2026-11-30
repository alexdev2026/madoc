import math

import pytest

from config.paths import NLTK_DATA_DIR
from evaluation import reference_metrics
from evaluation.reference_metrics import (
    MissingDataError,
    compare_to_reference,
    corpus_bleu_4,
)

# data/ is not in Git, so WordNet may be missing.
needs_wordnet = pytest.mark.skipif(
    not (NLTK_DATA_DIR / "corpora" / "wordnet.zip").is_file(),
    reason="WordNet is not available",
)


@needs_wordnet
def test_identical_text():
    text = "Return the largest value in the list."
    scores = compare_to_reference(text, text)
    tokens = 8  # Seven words and a full stop.

    assert scores.rouge_l == 1
    assert scores.bleu_4 == pytest.approx(1)
    # METEOR has a small penalty, even when every word is in the same order.
    assert scores.meteor == pytest.approx(1 - 0.5 * (1 / tokens) ** 3)


@needs_wordnet
def test_text_with_nothing_in_common():
    scores = compare_to_reference("alpha beta gamma delta", "one two three four")

    assert scores.rouge_l == 0
    assert scores.meteor == 0
    assert scores.bleu_4 < 0.1  # Smoothing keeps it slightly above 0.


@needs_wordnet
def test_rouge_l_is_the_f1_of_the_longest_common_sequence():
    # "the cat on mat" appears in both, in this order.
    scores = compare_to_reference("the cat sat on mat", "the black cat on the mat")
    precision, recall = 4 / 5, 4 / 6

    assert scores.rouge_l == pytest.approx(
        2 * precision * recall / (precision + recall)
    )


@needs_wordnet
def test_rouge_l_ignores_case_punctuation_and_word_endings():
    assert compare_to_reference("Returns the VALUES!", "return the value").rouge_l == 1


@needs_wordnet
def test_meteor_uses_stems_and_synonyms():
    def meteor(generated, reference):
        return compare_to_reference(generated, reference).meteor

    assert meteor("loading files", "load file") > 0.4
    assert meteor("a car", "an auto") > 0  # Only matches as a synonym.
    assert meteor("a car", "an elephant") == 0
    # If NLTK starts to find this synonym, new scores cannot be compared with
    # old ones. See the notes in reference_metrics.py.
    assert meteor("a car", "an automobile") == 0


@needs_wordnet
def test_bleu_4_of_one_docstring():
    scores = compare_to_reference("a b c d e", "a b c d f")
    # Shared sequences of one, two, three and four words.
    precisions = [4 / 5, 3 / 4, 2 / 3, 1 / 2]

    assert scores.bleu_4 == pytest.approx(math.prod(precisions) ** (1 / 4))


@needs_wordnet
def test_bleu_4_has_a_penalty_for_short_text():
    scores = compare_to_reference("a b c d", "a b c d e f")

    assert scores.bleu_4 == pytest.approx(math.exp(1 - 6 / 4))


@needs_wordnet
def test_short_text_can_have_a_perfect_bleu_4():
    assert compare_to_reference("Run it", "Run it").bleu_4 == pytest.approx(1)


@pytest.mark.parametrize(("generated", "reference"), [("", "a"), (" \n", "a"), ("a", "")])
def test_empty_text_scores_zero(generated, reference):
    scores = compare_to_reference(generated, reference)

    assert (scores.rouge_l, scores.meteor, scores.bleu_4) == (0, 0, 0)


@needs_wordnet
def test_unusual_text_can_be_scored():
    for text in ("!!!", "é 🎉", "返回值", "x" * 5000, "a\n\n\nb"):
        scores = compare_to_reference(text, "Return the value.")
        for score in (scores.rouge_l, scores.meteor, scores.bleu_4):
            assert 0 <= score <= 1


def test_corpus_bleu_4_adds_up_the_counts_first():
    generated = ["a b c d e", "a b c d e f g h"]
    references = ["a b c d f", "a b c d e f g h"]
    precisions = [(4 + 8) / 13, (3 + 7) / 11, (2 + 6) / 9, (1 + 5) / 7]

    assert corpus_bleu_4(generated, references) == pytest.approx(
        math.prod(precisions) ** (1 / 4)
    )


def test_corpus_bleu_4_of_unusual_input():
    assert corpus_bleu_4([], []) is None
    with pytest.raises(ValueError, match="one reference"):
        corpus_bleu_4(["a"], [])


def test_missing_wordnet_is_explained(tmp_path, monkeypatch):
    class Missing:
        def ensure_loaded(self):
            raise LookupError

    monkeypatch.setattr(reference_metrics, "wordnet", Missing())
    monkeypatch.setattr(reference_metrics, "NLTK_DATA_DIR", tmp_path)
    monkeypatch.setattr(reference_metrics.nltk.data, "path", [])
    reference_metrics._load_wordnet.cache_clear()

    with pytest.raises(MissingDataError, match="wordnet.zip"):
        compare_to_reference("a", "a")

    reference_metrics._load_wordnet.cache_clear()
