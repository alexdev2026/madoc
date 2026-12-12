# MADoc's writer with gemma-4-e2b (300-component sample)

Worker records from `madoc_workers_gemma-4-e4b_sample`. Reducer calls: 0. Scored with commit `965ea26ab7607da1351fcc714ecfc7f47858a5b3`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 10 | 100.0% | 100.0% | 80.0% | 1.000 | 0.833 | 0.909 (12) | 100.0% (2) | 90.0% (10) | 90.0% |
| MemGPT | 10 | 90.0% | 90.0% | 50.0% | 1.000 | 0.583 | 0.737 (12) | 100.0% (2) | 87.5% (8) | 87.5% |
| ChatDev | 48 | 100.0% | 100.0% | 56.2% | 1.000 | 0.914 | 0.955 (93) | 63.6% (11) | 87.5% (32) | 75.0% |
| MetaGPT | 115 | 96.5% | 96.5% | 55.7% | 1.000 | 0.842 | 0.914 (139) | 71.4% (7) | 90.7% (86) | 81.4% |
| autogen | 117 | 97.4% | 97.4% | 56.4% | 0.989 | 0.795 | 0.881 (112) | 78.9% (19) | 86.4% (81) | 76.5% |
| all | 300 | 97.3% | 97.3% | 56.7% | 0.997 | 0.837 | 0.910 (368) | 75.6% (41) | 88.5% (217) | 79.3% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 10 | 0.224 | 0.281 | 0.043 | 0.046 |
| MemGPT | 10 | 0.209 | 0.176 | 0.025 | 0.008 |
| ChatDev | 48 | 0.167 | 0.252 | 0.032 | 0.021 |
| MetaGPT | 111 | 0.241 | 0.274 | 0.062 | 0.077 |
| autogen | 117 | 0.251 | 0.303 | 0.068 | 0.079 |
| all | 296 | 0.231 | 0.279 | 0.058 | 0.068 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 8 | 0.182 | 0.238 | 0.042 | 0.047 |
| MemGPT | 5 | 0.192 | 0.142 | 0.017 | 0.010 |
| ChatDev | 14 | 0.290 | 0.338 | 0.077 | 0.075 |
| MetaGPT | 66 | 0.297 | 0.311 | 0.091 | 0.109 |
| autogen | 70 | 0.260 | 0.276 | 0.073 | 0.069 |
| all | 163 | 0.272 | 0.290 | 0.077 | 0.101 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 0h 6m 10s |
| Average context used (input + output tokens) | 4,524.0 |
| Minimum context used | 421 |
| Maximum context used | 22,428 |
| Replies included in the context numbers | 300 |
