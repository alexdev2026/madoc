# Baseline 1 with bonsai-27b

Scored with commit `678ebcc220a66c2fae1953e21c7c60d3ff77bada`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma and Bonsai had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 100.0% | 100.0% | 90.0% | 1.000 | 0.976 | 0.988 (167) | 100.0% (10) | 96.6% (116) | 81.0% |
| MemGPT | 122 | 100.0% | 100.0% | 93.4% | 1.000 | 0.995 | 0.997 (191) | 97.1% (34) | 97.9% (94) | 87.2% |
| ChatDev | 591 | 100.0% | 100.0% | 89.5% | 1.000 | 0.982 | 0.991 (870) | 96.6% (87) | 98.2% (437) | 87.6% |
| MetaGPT | 1,416 | 100.0% | 100.0% | 93.3% | 0.998 | 0.966 | 0.982 (1,830) | 93.2% (103) | 97.2% (1,080) | 89.8% |
| autogen | 1,420 | 99.9% | 99.9% | 90.6% | 1.000 | 0.964 | 0.981 (1,596) | 89.0% (263) | 97.8% (994) | 88.7% |
| all | 3,669 | 100.0% | 100.0% | 91.6% | 0.999 | 0.970 | 0.984 (4,654) | 92.0% (497) | 97.6% (2,721) | 88.6% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 0.218 | 0.228 | 0.036 | 0.037 |
| MemGPT | 122 | 0.150 | 0.202 | 0.023 | 0.011 |
| ChatDev | 591 | 0.189 | 0.288 | 0.043 | 0.027 |
| MetaGPT | 1,365 | 0.263 | 0.299 | 0.085 | 0.100 |
| autogen | 1,420 | 0.263 | 0.314 | 0.076 | 0.089 |
| all | 3,618 | 0.246 | 0.298 | 0.071 | 0.076 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 103 | 0.229 | 0.229 | 0.038 | 0.041 |
| MemGPT | 55 | 0.154 | 0.191 | 0.026 | 0.016 |
| ChatDev | 174 | 0.252 | 0.335 | 0.072 | 0.060 |
| MetaGPT | 855 | 0.321 | 0.344 | 0.118 | 0.143 |
| autogen | 813 | 0.290 | 0.321 | 0.092 | 0.111 |
| all | 2,000 | 0.293 | 0.324 | 0.097 | 0.115 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 5h 59m 53s |
| Average context used (input + output tokens) | 457.5 |
| Minimum context used | 112 |
| Maximum context used | 10,629 |
| Replies included in the context numbers | 3,669 |
