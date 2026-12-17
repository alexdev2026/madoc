# madoc_r_gemma-4-e2b_itsdangerous_test1

Scored with commit `cd240a56c0d02803d4808bbdf923c71d9179d22e`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| itsdangerous | 48 | 97.9% | 97.9% | 66.7% | 1.000 | 0.820 | 0.901 (50) | 90.0% (10) | 86.7% (30) | 80.0% |
| all | 48 | 97.9% | 97.9% | 66.7% | 1.000 | 0.820 | 0.901 (50) | 90.0% (10) | 86.7% (30) | 80.0% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| itsdangerous | 48 | 0.198 | 0.227 | 0.029 | 0.037 |
| all | 48 | 0.198 | 0.227 | 0.029 | 0.037 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| itsdangerous | 34 | 0.218 | 0.224 | 0.030 | 0.045 |
| all | 34 | 0.218 | 0.224 | 0.030 | 0.045 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 0h 5m 26s |
| Average context used (input + output tokens) | 2,809.1 |
| Minimum context used | 667 |
| Maximum context used | 8,623 |
| Replies included in the context numbers | 48 |

## Model calls

Minutes add up each call's own time. Calls run at the same time, so the total is more than the run took.

| Role | Calls | Failed | Input tokens | Output tokens | Minutes |
| --- | --- | --- | --- | --- | --- |
| orchestrator | 4 | 0 | 2,156 | 233 | 0.2 |
| worker | 10 | 0 | 24,093 | 12,613 | 5.5 |
| writer | 48 | 0 | 129,148 | 5,689 | 4.0 |

## Orchestrator decisions

Decisions are only made where there was a real choice. "model" means the first reply was used, "model_retry" the second, and "fallback" that the fixed rule decided.

| Kind | Count by source |
| --- | --- |
| schedule | model: 4 |

Worker records: 6 files, 0 components left without a record.
