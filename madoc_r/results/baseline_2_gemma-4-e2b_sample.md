# Baseline 2 with gemma-4-e2b (300-component sample)

Scored with commit `305d7a450bcfde878d508af5329b0a87861678d3`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 10 | 100.0% | 100.0% | 40.0% | 1.000 | 0.917 | 0.957 (12) | 100.0% (2) | 90.0% (10) | 80.0% |
| MemGPT | 10 | 100.0% | 100.0% | 60.0% | 1.000 | 0.917 | 0.957 (12) | 100.0% (2) | 100.0% (8) | 100.0% |
| ChatDev | 48 | 95.8% | 95.8% | 56.2% | 0.988 | 0.892 | 0.938 (93) | 81.8% (11) | 87.5% (32) | 84.4% |
| MetaGPT | 115 | 90.4% | 90.4% | 61.7% | 1.000 | 0.691 | 0.817 (139) | 42.9% (7) | 73.3% (86) | 70.9% |
| autogen | 117 | 88.9% | 88.9% | 57.3% | 1.000 | 0.545 | 0.705 (112) | 47.4% (19) | 64.2% (81) | 58.0% |
| all | 300 | 91.3% | 91.3% | 58.3% | 0.996 | 0.712 | 0.830 (368) | 61.0% (41) | 73.7% (217) | 69.6% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 10 | 0.205 | 0.286 | 0.033 | 0.035 |
| MemGPT | 10 | 0.171 | 0.184 | 0.023 | 0.011 |
| ChatDev | 48 | 0.176 | 0.238 | 0.033 | 0.021 |
| MetaGPT | 111 | 0.225 | 0.230 | 0.053 | 0.080 |
| autogen | 117 | 0.201 | 0.234 | 0.042 | 0.046 |
| all | 296 | 0.205 | 0.233 | 0.043 | 0.056 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 8 | 0.161 | 0.226 | 0.031 | 0.038 |
| MemGPT | 5 | 0.185 | 0.185 | 0.027 | 0.017 |
| ChatDev | 14 | 0.282 | 0.331 | 0.070 | 0.073 |
| MetaGPT | 66 | 0.271 | 0.252 | 0.073 | 0.114 |
| autogen | 70 | 0.213 | 0.219 | 0.046 | 0.035 |
| all | 163 | 0.239 | 0.241 | 0.058 | 0.067 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 0h 55m 18s |
| Average context used (input + output tokens) | 46,806.6 |
| Minimum context used | 321 |
| Maximum context used | 130,872 |
| Replies included in the context numbers | 282 |
