# Baseline 1 with gemma-4-e4b

Scored with commit `dec7d795c5bdc2a81d79cba7740df7069959077d`.

## Static checks

The numbers in brackets show how many items each score is based on.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 120 | 100.0% | 100.0% | 98.3% | 1.000 | 0.982 | 0.991 (167) | 80.0% (10) | 81.9% (116) |
| MemGPT | 122 | 100.0% | 100.0% | 100.0% | 0.995 | 0.974 | 0.984 (191) | 91.2% (34) | 89.4% (94) |
| ChatDev | 591 | 100.0% | 100.0% | 95.8% | 0.993 | 0.975 | 0.984 (870) | 92.0% (87) | 87.6% (437) |
| MetaGPT | 1,416 | 99.2% | 99.2% | 97.7% | 0.998 | 0.972 | 0.985 (1,830) | 81.6% (103) | 86.6% (1,080) |
| autogen | 1,420 | 99.9% | 99.9% | 96.0% | 0.998 | 0.956 | 0.977 (1,596) | 82.9% (263) | 88.2% (994) |
| all | 3,669 | 99.6% | 99.6% | 96.8% | 0.997 | 0.967 | 0.982 (4,654) | 84.7% (497) | 87.2% (2,721) |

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
