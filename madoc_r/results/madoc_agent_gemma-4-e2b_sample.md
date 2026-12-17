# madoc_agent_gemma-4-e2b_sample

Scored with commit `50ab0189699b2022f47041a50636c5c4bde35058`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code2flow | 10 | 100.0% | 100.0% | 80.0% | 1.000 | 0.833 | 0.909 (12) | 100.0% (2) | 90.0% (10) | 90.0% |
| MemGPT | 10 | 100.0% | 100.0% | 60.0% | 1.000 | 0.750 | 0.857 (12) | 100.0% (2) | 100.0% (8) | 100.0% |
| ChatDev | 48 | 100.0% | 100.0% | 54.2% | 1.000 | 0.914 | 0.955 (93) | 63.6% (11) | 87.5% (32) | 75.0% |
| MetaGPT | 115 | 99.1% | 99.1% | 57.4% | 1.000 | 0.892 | 0.943 (139) | 100.0% (7) | 93.0% (86) | 81.4% |
| autogen | 117 | 100.0% | 100.0% | 54.7% | 1.000 | 0.812 | 0.897 (112) | 78.9% (19) | 88.9% (81) | 77.8% |
| all | 300 | 99.7% | 99.7% | 56.7% | 1.000 | 0.867 | 0.929 (368) | 80.5% (41) | 90.8% (217) | 80.2% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 10 | 0.238 | 0.282 | 0.043 | 0.045 |
| MemGPT | 10 | 0.214 | 0.200 | 0.024 | 0.005 |
| ChatDev | 48 | 0.163 | 0.252 | 0.029 | 0.021 |
| MetaGPT | 111 | 0.250 | 0.284 | 0.066 | 0.078 |
| autogen | 117 | 0.253 | 0.301 | 0.065 | 0.078 |
| all | 296 | 0.236 | 0.283 | 0.058 | 0.064 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| code2flow | 8 | 0.189 | 0.240 | 0.042 | 0.046 |
| MemGPT | 5 | 0.181 | 0.155 | 0.015 | 0.009 |
| ChatDev | 14 | 0.272 | 0.336 | 0.068 | 0.071 |
| MetaGPT | 66 | 0.307 | 0.322 | 0.097 | 0.111 |
| autogen | 70 | 0.267 | 0.287 | 0.077 | 0.074 |
| all | 163 | 0.277 | 0.299 | 0.081 | 0.097 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 3h 35m 47s |
| Average context used (input + output tokens) | 4,426.4 |
| Minimum context used | 421 |
| Maximum context used | 21,899 |
| Replies included in the context numbers | 300 |

## Model calls

Minutes add up each call's own time. Calls run at the same time, so the total is more than the run took.

| Role | Calls | Failed | Input tokens | Output tokens | Minutes |
| --- | --- | --- | --- | --- | --- |
| orchestrator | 1,822 | 0 | 3,436,253 | 205,634 | 107.7 |
| worker | 617 | 0 | 2,781,843 | 959,397 | 736.8 |
| writer | 312 | 0 | 1,381,155 | 34,158 | 45.0 |

## Orchestrator decisions

Decisions are only made where there was a real choice. "model" means the first reply was used, "model_retry" the second, and "fallback" that the fixed rule decided.

| Kind | Count by source |
| --- | --- |
| wake | model: 425 |

Worker records: 388 files, 1 components left without a record.

## The agent orchestrator

Each wake-up is a short conversation in which Qwen uses tools. "model" means Qwen did everything, "model+guardian" that the guardian corrected something it left undone, and "guardian" that Qwen could not act (a model error), so the guardian did it all.

| Measurement | Value |
| --- | --- |
| Wake-ups | 425 |
| Wake-ups by source | model: 425 |
| Qwen turns | 1,822 (4.3 per wake-up) |
| Tool calls | 2,360 |
| Tool calls refused | 118 |
| Reminders | 0 |
| Replies without a tool call | 19 |
| Wake-ups with a model error | 0 |
| Guardian corrections | none |
| Time in wake-ups | 107.8 minutes |
| Writers run again with less context | 11 |
| Context of each docstring's last attempt | full: 289, records: 10, target: 1 |

Tools used: decide_missing 2, get_status 433, list_ready 950, start_workers 376, start_writers 176, wait 423

Why tool calls were refused:

- start_workers: no worker slot: 84
- start_workers: already running: 19
- start_writers: no writer slot: 12
- start_writers: must be: 3

# Compared with the other runs

All rows in a table are for the same components. A docstring that could not be used counts as a failure.

## All components

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 300 | 90.7% | 31.3% | 1.000 | 0.880 | 0.936 | 80.5% | 90.3% | 78.3% | 0.199 | 0.246 | 0.049 | 0.063 |
| Baseline 2 | 300 | 91.3% | 58.3% | 0.996 | 0.712 | 0.830 | 61.0% | 73.7% | 69.6% | 0.205 | 0.233 | 0.043 | 0.056 |
| MADoc, fixed order | 300 | 97.3% | 56.7% | 0.997 | 0.837 | 0.910 | 75.6% | 88.5% | 79.3% | 0.231 | 0.279 | 0.058 | 0.068 |
| MADoc-R, scheduler | 300 | 97.0% | 55.7% | 0.997 | 0.837 | 0.910 | 75.6% | 88.9% | 80.2% | 0.233 | 0.275 | 0.057 | 0.070 |
| MADoc-R, agent | 300 | 99.7% | 56.7% | 1.000 | 0.867 | 0.929 | 80.5% | 90.8% | 80.2% | 0.236 | 0.283 | 0.058 | 0.064 |

## Every run gave a usable docstring

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 248 | 100.0% | 35.5% | 1.000 | 0.968 | 0.984 | 94.1% | 95.2% | 82.9% | 0.222 | 0.275 | 0.055 | 0.064 |
| Baseline 2 | 248 | 100.0% | 63.3% | 0.996 | 0.749 | 0.855 | 64.7% | 76.5% | 71.7% | 0.228 | 0.259 | 0.048 | 0.056 |
| MADoc, fixed order | 248 | 100.0% | 59.7% | 1.000 | 0.844 | 0.916 | 79.4% | 89.8% | 81.3% | 0.243 | 0.294 | 0.060 | 0.071 |
| MADoc-R, scheduler | 248 | 100.0% | 57.7% | 1.000 | 0.844 | 0.916 | 79.4% | 90.9% | 82.9% | 0.243 | 0.288 | 0.059 | 0.070 |
| MADoc-R, agent | 248 | 100.0% | 58.5% | 1.000 | 0.844 | 0.916 | 79.4% | 90.4% | 81.3% | 0.243 | 0.291 | 0.060 | 0.070 |

## Components whose files have dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 262 | 89.3% | 30.5% | 1.000 | 0.878 | 0.935 | 81.1% | 90.2% | 78.8% | 0.197 | 0.244 | 0.049 | 0.065 |
| Baseline 2 | 262 | 90.5% | 61.5% | 0.996 | 0.693 | 0.817 | 59.5% | 71.5% | 68.9% | 0.205 | 0.230 | 0.043 | 0.055 |
| MADoc, fixed order | 262 | 96.9% | 58.4% | 0.996 | 0.839 | 0.911 | 75.7% | 89.1% | 79.8% | 0.229 | 0.277 | 0.057 | 0.067 |
| MADoc-R, scheduler | 262 | 96.6% | 57.6% | 0.996 | 0.839 | 0.911 | 75.7% | 89.6% | 80.8% | 0.232 | 0.275 | 0.058 | 0.071 |
| MADoc-R, agent | 262 | 99.6% | 58.4% | 1.000 | 0.872 | 0.931 | 81.1% | 91.7% | 80.8% | 0.235 | 0.283 | 0.059 | 0.064 |

## Components whose files have no dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 38 | 100.0% | 36.8% | 1.000 | 0.909 | 0.952 | 75.0% | 91.7% | 75.0% | 0.211 | 0.265 | 0.047 | 0.047 |
| Baseline 2 | 38 | 97.4% | 36.8% | 1.000 | 0.909 | 0.952 | 75.0% | 91.7% | 75.0% | 0.207 | 0.259 | 0.046 | 0.058 |
| MADoc, fixed order | 38 | 100.0% | 44.7% | 1.000 | 0.818 | 0.900 | 75.0% | 83.3% | 75.0% | 0.248 | 0.288 | 0.061 | 0.074 |
| MADoc-R, scheduler | 38 | 100.0% | 42.1% | 1.000 | 0.818 | 0.900 | 75.0% | 83.3% | 75.0% | 0.239 | 0.275 | 0.047 | 0.066 |
| MADoc-R, agent | 38 | 100.0% | 44.7% | 1.000 | 0.818 | 0.900 | 75.0% | 83.3% | 75.0% | 0.242 | 0.277 | 0.047 | 0.067 |
