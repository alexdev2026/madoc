# Baseline 1 with gemma-4-e4b

Scored with commit `678ebcc220a66c2fae1953e21c7c60d3ff77bada`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma and Bonsai had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 100.0% | 100.0% | 98.3% | 1.000 | 0.982 | 0.991 (167) | 80.0% (10) | 96.6% (116) | 81.9% |
| MemGPT | 122 | 100.0% | 100.0% | 100.0% | 1.000 | 0.974 | 0.987 (191) | 91.2% (34) | 94.7% (94) | 89.4% |
| ChatDev | 591 | 100.0% | 100.0% | 95.8% | 0.998 | 0.975 | 0.986 (870) | 92.0% (87) | 94.3% (437) | 87.6% |
| MetaGPT | 1,416 | 99.2% | 99.2% | 97.7% | 0.999 | 0.972 | 0.985 (1,830) | 81.6% (103) | 91.1% (1,080) | 86.6% |
| autogen | 1,420 | 99.9% | 99.9% | 96.0% | 1.000 | 0.956 | 0.978 (1,596) | 82.9% (263) | 94.1% (994) | 88.2% |
| all | 3,669 | 99.6% | 99.6% | 96.8% | 0.999 | 0.967 | 0.983 (4,654) | 84.7% (497) | 93.1% (2,721) | 87.2% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 0.212 | 0.231 | 0.045 | 0.051 |
| MemGPT | 122 | 0.156 | 0.200 | 0.019 | 0.009 |
| ChatDev | 591 | 0.209 | 0.296 | 0.044 | 0.033 |
| MetaGPT | 1,365 | 0.262 | 0.290 | 0.080 | 0.106 |
| autogen | 1,420 | 0.273 | 0.310 | 0.071 | 0.076 |
| all | 3,618 | 0.252 | 0.294 | 0.068 | 0.082 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 103 | 0.221 | 0.236 | 0.049 | 0.054 |
| MemGPT | 55 | 0.148 | 0.181 | 0.019 | 0.015 |
| ChatDev | 174 | 0.280 | 0.347 | 0.077 | 0.073 |
| MetaGPT | 855 | 0.321 | 0.328 | 0.112 | 0.149 |
| autogen | 813 | 0.299 | 0.309 | 0.086 | 0.064 |
| all | 2,000 | 0.299 | 0.313 | 0.093 | 0.103 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | not recorded |
| Average context used (input + output tokens) | 469.8 |
| Minimum context used | 113 |
| Maximum context used | 12,596 |
| Replies included in the context numbers | 3,669 |
