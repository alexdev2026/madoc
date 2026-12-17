# madoc_agent_gemma-4-e2b_itsdangerous_2

Scored with commit `84b7766c50c2330df8995f4ddd091d935e74ab72`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| itsdangerous | 48 | 100.0% | 100.0% | 64.6% | 1.000 | 0.840 | 0.913 (50) | 90.0% (10) | 90.0% (30) | 83.3% |
| all | 48 | 100.0% | 100.0% | 64.6% | 1.000 | 0.840 | 0.913 (50) | 90.0% (10) | 90.0% (30) | 83.3% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| itsdangerous | 48 | 0.202 | 0.228 | 0.027 | 0.038 |
| all | 48 | 0.202 | 0.228 | 0.027 | 0.038 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| itsdangerous | 34 | 0.229 | 0.229 | 0.030 | 0.048 |
| all | 34 | 0.229 | 0.229 | 0.030 | 0.048 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 0h 7m 0s |
| Average context used (input + output tokens) | 2,746.1 |
| Minimum context used | 667 |
| Maximum context used | 8,085 |
| Replies included in the context numbers | 48 |

## Model calls

Minutes add up each call's own time. Calls run at the same time, so the total is more than the run took.

| Role | Calls | Failed | Input tokens | Output tokens | Minutes |
| --- | --- | --- | --- | --- | --- |
| orchestrator | 80 | 0 | 131,429 | 7,277 | 3.4 |
| worker | 9 | 0 | 20,365 | 13,165 | 6.9 |
| writer | 49 | 0 | 132,250 | 4,632 | 4.1 |

## Orchestrator decisions

Decisions are only made where there was a real choice. "model" means the first reply was used, "model_retry" the second, and "fallback" that the fixed rule decided.

| Kind | Count by source |
| --- | --- |
| wake | model: 19 |

Worker records: 6 files, 0 components left without a record.

## The agent orchestrator

Each wake-up is a short conversation in which Qwen uses tools. "model" means Qwen did everything, "model+guardian" that the guardian corrected something it left undone, and "guardian" that Qwen could not act (a model error), so the guardian did it all.

| Measurement | Value |
| --- | --- |
| Wake-ups | 19 |
| Wake-ups by source | model: 19 |
| Qwen turns | 80 (4.2 per wake-up) |
| Tool calls | 111 |
| Tool calls refused | 41 |
| Reminders | 0 |
| Replies without a tool call | 0 |
| Wake-ups with a model error | 0 |
| Guardian corrections | none |
| Time in wake-ups | 3.4 minutes |
| Writers run again with less context | 1 |
| Context of each docstring's last attempt | full: 47, records: 1 |

Tools used: get_status 23, list_ready 43, start_workers 5, start_writers 21, wait 19

Why tool calls were refused:

- start_writers: no writer slot: 29
- start_writers: not been listed: 6
- start_writers: already running: 4
- start_writers: is not ready: 2

# Compared with the other runs

All rows in a table are for the same components. A docstring that could not be used counts as a failure.

## All components

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MADoc-R, scheduler | 48 | 97.9% | 66.7% | 1.000 | 0.820 | 0.901 | 90.0% | 86.7% | 80.0% | 0.198 | 0.227 | 0.029 | 0.037 |
| MADoc-R, agent | 48 | 100.0% | 64.6% | 1.000 | 0.840 | 0.913 | 90.0% | 90.0% | 83.3% | 0.202 | 0.228 | 0.027 | 0.038 |

## Every run gave a usable docstring

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MADoc-R, scheduler | 47 | 100.0% | 68.1% | 1.000 | 0.820 | 0.901 | 90.0% | 86.7% | 80.0% | 0.202 | 0.231 | 0.029 | 0.037 |
| MADoc-R, agent | 47 | 100.0% | 63.8% | 1.000 | 0.840 | 0.913 | 90.0% | 90.0% | 83.3% | 0.203 | 0.226 | 0.027 | 0.040 |

## Components whose files have dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MADoc-R, scheduler | 41 | 97.6% | 73.2% | 1.000 | 0.820 | 0.901 | 90.0% | 86.7% | 80.0% | 0.204 | 0.230 | 0.030 | 0.039 |
| MADoc-R, agent | 41 | 100.0% | 73.2% | 1.000 | 0.840 | 0.913 | 90.0% | 90.0% | 83.3% | 0.209 | 0.231 | 0.028 | 0.041 |

## Components whose files have no dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MADoc-R, scheduler | 7 | 100.0% | 28.6% | – | – | – | – | – | – | 0.162 | 0.208 | 0.023 | 0.023 |
| MADoc-R, agent | 7 | 100.0% | 14.3% | – | – | – | – | – | – | 0.160 | 0.215 | 0.021 | 0.021 |
