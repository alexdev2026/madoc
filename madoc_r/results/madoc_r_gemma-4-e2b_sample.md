# madoc_r_gemma-4-e2b_sample

Scored with commit `15208236b764719d2f3c39f66b5353308a2f9dde`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 10 | 100.0% | 100.0% | 80.0% | 1.000 | 0.833 | 0.909 (12) | 100.0% (2) | 90.0% (10) | 90.0% |
| MemGPT | 10 | 90.0% | 90.0% | 50.0% | 1.000 | 0.583 | 0.737 (12) | 100.0% (2) | 87.5% (8) | 87.5% |
| ChatDev | 48 | 100.0% | 100.0% | 64.6% | 1.000 | 0.914 | 0.955 (93) | 63.6% (11) | 87.5% (32) | 78.1% |
| MetaGPT | 115 | 95.7% | 95.7% | 52.2% | 1.000 | 0.842 | 0.914 (139) | 71.4% (7) | 91.9% (86) | 83.7% |
| autogen | 117 | 97.4% | 97.4% | 53.8% | 0.989 | 0.795 | 0.881 (112) | 78.9% (19) | 86.4% (81) | 75.3% |
| all | 300 | 97.0% | 97.0% | 55.7% | 0.997 | 0.837 | 0.910 (368) | 75.6% (41) | 88.9% (217) | 80.2% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 10 | 0.244 | 0.282 | 0.044 | 0.048 |
| MemGPT | 10 | 0.201 | 0.180 | 0.023 | 0.006 |
| ChatDev | 48 | 0.163 | 0.251 | 0.030 | 0.021 |
| MetaGPT | 111 | 0.244 | 0.277 | 0.064 | 0.080 |
| autogen | 117 | 0.252 | 0.290 | 0.064 | 0.084 |
| all | 296 | 0.233 | 0.275 | 0.057 | 0.070 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 8 | 0.196 | 0.240 | 0.044 | 0.049 |
| MemGPT | 5 | 0.183 | 0.155 | 0.015 | 0.009 |
| ChatDev | 14 | 0.277 | 0.336 | 0.069 | 0.072 |
| MetaGPT | 66 | 0.299 | 0.312 | 0.095 | 0.115 |
| autogen | 70 | 0.265 | 0.270 | 0.075 | 0.075 |
| all | 163 | 0.274 | 0.288 | 0.079 | 0.103 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 3h 6m 14s |
| Average context used (input + output tokens) | 4,540.2 |
| Minimum context used | 421 |
| Maximum context used | 22,401 |
| Replies included in the context numbers | 300 |

## Model calls

Minutes add up each call's own time. Calls run at the same time, so the total is more than the run took.

| Role | Calls | Failed | Input tokens | Output tokens | Minutes |
| --- | --- | --- | --- | --- | --- |
| orchestrator | 390 | 0 | 951,842 | 22,645 | 33.8 |
| worker | 642 | 0 | 2,899,533 | 991,019 | 702.1 |
| writer | 300 | 0 | 1,334,455 | 27,602 | 43.3 |

## Orchestrator decisions

Decisions are only made where there was a real choice. "model" means the first reply was used, "model_retry" the second, and "fallback" that the fixed rule decided.

| Kind | Count by source |
| --- | --- |
| failure | model: 6 |
| failure_action | retry: 6 |
| schedule | model: 384 |

Worker records: 388 files, 4 components left without a record.

# Compared with the other runs

All rows in a table are for the same components. A docstring that could not be used counts as a failure.

## All components

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 300 | 90.7% | 31.3% | 1.000 | 0.880 | 0.936 | 80.5% | 90.3% | 78.3% | 0.199 | 0.246 | 0.049 | 0.063 |
| Baseline 2 | 300 | 91.3% | 58.3% | 0.996 | 0.712 | 0.830 | 61.0% | 73.7% | 69.6% | 0.205 | 0.233 | 0.043 | 0.056 |
| MADoc, fixed order | 300 | 97.3% | 56.7% | 0.997 | 0.837 | 0.910 | 75.6% | 88.5% | 79.3% | 0.231 | 0.279 | 0.058 | 0.068 |
| MADoc-R | 300 | 97.0% | 55.7% | 0.997 | 0.837 | 0.910 | 75.6% | 88.9% | 80.2% | 0.233 | 0.275 | 0.057 | 0.070 |

## Every run gave a usable docstring

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 248 | 100.0% | 35.5% | 1.000 | 0.968 | 0.984 | 94.1% | 95.2% | 82.9% | 0.222 | 0.275 | 0.055 | 0.064 |
| Baseline 2 | 248 | 100.0% | 63.3% | 0.996 | 0.749 | 0.855 | 64.7% | 76.5% | 71.7% | 0.228 | 0.259 | 0.048 | 0.056 |
| MADoc, fixed order | 248 | 100.0% | 59.7% | 1.000 | 0.844 | 0.916 | 79.4% | 89.8% | 81.3% | 0.243 | 0.294 | 0.060 | 0.071 |
| MADoc-R | 248 | 100.0% | 57.7% | 1.000 | 0.844 | 0.916 | 79.4% | 90.9% | 82.9% | 0.243 | 0.288 | 0.059 | 0.070 |

## Components whose files have dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 262 | 89.3% | 30.5% | 1.000 | 0.878 | 0.935 | 81.1% | 90.2% | 78.8% | 0.197 | 0.244 | 0.049 | 0.065 |
| Baseline 2 | 262 | 90.5% | 61.5% | 0.996 | 0.693 | 0.817 | 59.5% | 71.5% | 68.9% | 0.205 | 0.230 | 0.043 | 0.055 |
| MADoc, fixed order | 262 | 96.9% | 58.4% | 0.996 | 0.839 | 0.911 | 75.7% | 89.1% | 79.8% | 0.229 | 0.277 | 0.057 | 0.067 |
| MADoc-R | 262 | 96.6% | 57.6% | 0.996 | 0.839 | 0.911 | 75.7% | 89.6% | 80.8% | 0.232 | 0.275 | 0.058 | 0.071 |

## Components whose files have no dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 38 | 100.0% | 36.8% | 1.000 | 0.909 | 0.952 | 75.0% | 91.7% | 75.0% | 0.211 | 0.265 | 0.047 | 0.047 |
| Baseline 2 | 38 | 97.4% | 36.8% | 1.000 | 0.909 | 0.952 | 75.0% | 91.7% | 75.0% | 0.207 | 0.259 | 0.046 | 0.058 |
| MADoc, fixed order | 38 | 100.0% | 44.7% | 1.000 | 0.818 | 0.900 | 75.0% | 83.3% | 75.0% | 0.248 | 0.288 | 0.061 | 0.074 |
| MADoc-R | 38 | 100.0% | 42.1% | 1.000 | 0.818 | 0.900 | 75.0% | 83.3% | 75.0% | 0.239 | 0.275 | 0.047 | 0.066 |
