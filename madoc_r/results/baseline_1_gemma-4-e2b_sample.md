# Baseline 1 with gemma-4-e2b (300-component sample)

Scored with commit `0170274d187952f68bfc21c8713ea8b04e721f8c`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 10 | 100.0% | 100.0% | 50.0% | 1.000 | 1.000 | 1.000 (12) | 100.0% (2) | 100.0% (10) | 90.0% |
| MemGPT | 10 | 80.0% | 80.0% | 20.0% | 1.000 | 0.583 | 0.737 (12) | 100.0% (2) | 75.0% (8) | 75.0% |
| ChatDev | 48 | 97.9% | 97.9% | 33.3% | 1.000 | 1.000 | 1.000 (93) | 100.0% (11) | 96.9% (32) | 78.1% |
| MetaGPT | 115 | 89.6% | 89.6% | 27.8% | 1.000 | 0.914 | 0.955 (139) | 71.4% (7) | 93.0% (86) | 86.0% |
| autogen | 117 | 88.9% | 88.9% | 33.3% | 1.000 | 0.759 | 0.863 (112) | 68.4% (19) | 85.2% (81) | 69.1% |
| all | 300 | 90.7% | 90.7% | 31.3% | 1.000 | 0.880 | 0.936 (368) | 80.5% (41) | 90.3% (217) | 78.3% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 10 | 0.216 | 0.292 | 0.042 | 0.045 |
| MemGPT | 10 | 0.127 | 0.149 | 0.017 | 0.013 |
| ChatDev | 48 | 0.158 | 0.243 | 0.032 | 0.021 |
| MetaGPT | 111 | 0.221 | 0.260 | 0.065 | 0.081 |
| autogen | 117 | 0.199 | 0.239 | 0.045 | 0.063 |
| all | 296 | 0.199 | 0.246 | 0.049 | 0.063 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 8 | 0.171 | 0.230 | 0.042 | 0.049 |
| MemGPT | 5 | 0.120 | 0.142 | 0.017 | 0.020 |
| ChatDev | 14 | 0.271 | 0.338 | 0.074 | 0.062 |
| MetaGPT | 66 | 0.287 | 0.314 | 0.098 | 0.117 |
| autogen | 70 | 0.222 | 0.227 | 0.053 | 0.049 |
| all | 163 | 0.247 | 0.269 | 0.071 | 0.088 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 0h 2m 26s |
| Average context used (input + output tokens) | 705.5 |
| Minimum context used | 321 |
| Maximum context used | 7,558 |
| Replies included in the context numbers | 300 |
