# Baseline 1 with granite-4-h-tiny

Scored with commit `edf04b8db615b169fe356d7d330e0e8f80d0ed02`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 78.3% | 78.3% | 66.7% | 1.000 | 0.491 | 0.659 (167) | 40.0% (10) | 57.8% (116) | 40.5% |
| MemGPT | 122 | 73.8% | 73.8% | 59.0% | 1.000 | 0.702 | 0.825 (191) | 32.4% (34) | 74.5% (94) | 67.0% |
| ChatDev | 591 | 89.2% | 89.2% | 72.4% | 0.998 | 0.749 | 0.856 (870) | 52.9% (87) | 78.3% (437) | 62.2% |
| MetaGPT | 1,416 | 84.3% | 84.3% | 65.6% | 0.997 | 0.638 | 0.778 (1,830) | 42.7% (103) | 77.1% (1,080) | 68.1% |
| autogen | 1,420 | 88.9% | 88.9% | 72.2% | 1.000 | 0.682 | 0.811 (1,596) | 47.1% (263) | 80.3% (994) | 68.4% |
| all | 3,669 | 86.3% | 86.3% | 69.1% | 0.999 | 0.671 | 0.803 (4,654) | 46.1% (497) | 77.5% (2,721) | 66.0% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 0.132 | 0.156 | 0.022 | 0.026 |
| MemGPT | 122 | 0.111 | 0.148 | 0.015 | 0.009 |
| ChatDev | 591 | 0.150 | 0.224 | 0.027 | 0.020 |
| MetaGPT | 1,365 | 0.200 | 0.242 | 0.067 | 0.086 |
| autogen | 1,420 | 0.206 | 0.262 | 0.056 | 0.074 |
| all | 3,618 | 0.189 | 0.241 | 0.053 | 0.066 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 103 | 0.137 | 0.158 | 0.024 | 0.029 |
| MemGPT | 55 | 0.124 | 0.147 | 0.012 | 0.012 |
| ChatDev | 174 | 0.212 | 0.266 | 0.045 | 0.044 |
| MetaGPT | 855 | 0.256 | 0.291 | 0.098 | 0.127 |
| autogen | 813 | 0.238 | 0.280 | 0.074 | 0.083 |
| all | 2,000 | 0.235 | 0.274 | 0.077 | 0.103 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 1h 35m 8s |
| Average context used (input + output tokens) | 447.8 |
| Minimum context used | 105 |
| Maximum context used | 9,799 |
| Replies included in the context numbers | 3,669 |
