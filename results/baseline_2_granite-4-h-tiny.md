# Baseline 2 with granite-4-h-tiny

Scored with commit `d0cf90ab40bb8ad6df77dcc7a029c7d8f755b148`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 58.3% | 58.3% | 51.7% | 1.000 | 0.180 | 0.305 (167) | 10.0% (10) | 42.2% (116) | 26.7% |
| MemGPT | 122 | 65.6% | 65.6% | 36.1% | 1.000 | 0.314 | 0.478 (191) | 11.8% (34) | 39.4% (94) | 35.1% |
| ChatDev | 591 | 73.3% | 73.3% | 43.1% | 1.000 | 0.480 | 0.649 (870) | 11.5% (87) | 60.0% (437) | 48.7% |
| MetaGPT | 1,416 | 71.7% | 71.7% | 35.8% | 0.991 | 0.381 | 0.550 (1,830) | 20.4% (103) | 58.6% (1,080) | 54.4% |
| autogen | 1,420 | 70.8% | 70.8% | 37.7% | 0.998 | 0.399 | 0.570 (1,596) | 19.0% (263) | 64.5% (994) | 58.8% |
| all | 3,669 | 70.9% | 70.9% | 38.2% | 0.996 | 0.396 | 0.567 (4,654) | 17.3% (497) | 59.6% (2,721) | 53.3% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 0.109 | 0.122 | 0.015 | 0.016 |
| MemGPT | 122 | 0.093 | 0.109 | 0.009 | 0.006 |
| ChatDev | 591 | 0.115 | 0.180 | 0.022 | 0.018 |
| MetaGPT | 1,365 | 0.156 | 0.194 | 0.050 | 0.068 |
| autogen | 1,420 | 0.153 | 0.201 | 0.037 | 0.066 |
| all | 3,618 | 0.144 | 0.189 | 0.038 | 0.055 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 103 | 0.101 | 0.107 | 0.014 | 0.014 |
| MemGPT | 55 | 0.113 | 0.122 | 0.008 | 0.007 |
| ChatDev | 174 | 0.156 | 0.209 | 0.038 | 0.039 |
| MetaGPT | 855 | 0.197 | 0.230 | 0.071 | 0.103 |
| autogen | 813 | 0.172 | 0.208 | 0.048 | 0.074 |
| all | 2,000 | 0.176 | 0.210 | 0.054 | 0.087 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 10h 42m 16s |
| Average context used (input + output tokens) | 43,054.5 |
| Minimum context used | 110 |
| Maximum context used | 193,182 |
| Replies included in the context numbers | 3,669 |
