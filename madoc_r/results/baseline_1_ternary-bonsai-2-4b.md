# Baseline 1 with ternary-bonsai-2-4b

Scored with commit `edf04b8db615b169fe356d7d330e0e8f80d0ed02`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 90.0% | 90.0% | 86.7% | 1.000 | 0.042 | 0.080 (167) | 0.0% (10) | 35.3% (116) | 12.9% |
| MemGPT | 122 | 70.5% | 70.5% | 57.4% | 1.000 | 0.073 | 0.137 (191) | 5.9% (34) | 35.1% (94) | 29.8% |
| ChatDev | 591 | 78.7% | 78.7% | 61.4% | 1.000 | 0.144 | 0.251 (870) | 4.6% (87) | 43.2% (437) | 35.7% |
| MetaGPT | 1,416 | 73.7% | 73.7% | 63.0% | 1.000 | 0.134 | 0.236 (1,830) | 6.8% (103) | 42.2% (1,080) | 34.6% |
| autogen | 1,420 | 66.1% | 66.1% | 59.4% | 1.000 | 0.117 | 0.209 (1,596) | 6.1% (263) | 50.7% (994) | 44.1% |
| all | 3,669 | 72.0% | 72.0% | 62.0% | 1.000 | 0.124 | 0.221 (4,654) | 5.8% (497) | 44.9% (2,721) | 37.2% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 0.179 | 0.151 | 0.026 | 0.029 |
| MemGPT | 122 | 0.131 | 0.145 | 0.017 | 0.017 |
| ChatDev | 591 | 0.173 | 0.244 | 0.031 | 0.027 |
| MetaGPT | 1,365 | 0.177 | 0.188 | 0.038 | 0.074 |
| autogen | 1,420 | 0.178 | 0.199 | 0.037 | 0.016 |
| all | 3,618 | 0.175 | 0.199 | 0.035 | 0.045 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 103 | 0.183 | 0.146 | 0.027 | 0.029 |
| MemGPT | 55 | 0.112 | 0.084 | 0.015 | 0.018 |
| ChatDev | 174 | 0.196 | 0.233 | 0.038 | 0.048 |
| MetaGPT | 855 | 0.198 | 0.191 | 0.045 | 0.071 |
| autogen | 813 | 0.164 | 0.164 | 0.033 | 0.006 |
| all | 2,000 | 0.181 | 0.179 | 0.038 | 0.031 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 1h 8m 26s |
| Average context used (input + output tokens) | 460.7 |
| Minimum context used | 114 |
| Maximum context used | 11,434 |
| Replies included in the context numbers | 3,669 |
