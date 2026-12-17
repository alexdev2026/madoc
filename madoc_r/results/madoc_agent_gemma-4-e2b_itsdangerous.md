# madoc_agent_gemma-4-e2b_itsdangerous

Scored with commit `789e8eab20d974253fc72eaa76573038a9be2a7e`.

## Static checks

The numbers in brackets show how many items each score is based on.

Returns/Yields follows Google's guide. A summary that starts with "Return(s)" or "Yield(s)" can replace the section, and `Returns: None` is accepted if nothing is returned. Only how the summary starts is checked, not whether it explains the result. The strict rule only checks which sections are used. It was the main rule until both Gemma 4 E4B and Bonsai 27B had run Baseline 1, and is included because the rule was changed after seeing those results. Section headings and `None` also stopped counting as made-up parameters at that point.

| Repository | Targets | Coverage | Code preserved | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| itsdangerous | 48 | 97.9% | 97.9% | 62.5% | 1.000 | 0.860 | 0.925 (50) | 80.0% (10) | 93.3% (30) | 86.7% |
| all | 48 | 97.9% | 97.9% | 62.5% | 1.000 | 0.860 | 0.925 (50) | 80.0% (10) | 93.3% (30) | 86.7% |

## Similarity to the original docstrings

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| itsdangerous | 48 | 0.198 | 0.224 | 0.028 | 0.040 |
| all | 48 | 0.198 | 0.224 | 0.028 | 0.040 |

## Similarity to original docstrings with at least 10 words

| Repository | Compared | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- |
| itsdangerous | 34 | 0.219 | 0.225 | 0.030 | 0.051 |
| all | 34 | 0.219 | 0.225 | 0.030 | 0.051 |

## Time and context

| Measurement | Value |
| --- | --- |
| Total generation time, without scoring | 0h 7m 29s |
| Average context used (input + output tokens) | 2,705.6 |
| Minimum context used | 667 |
| Maximum context used | 8,190 |
| Replies included in the context numbers | 48 |

## Model calls

Minutes add up each call's own time. Calls run at the same time, so the total is more than the run took.

| Role | Calls | Failed | Input tokens | Output tokens | Minutes |
| --- | --- | --- | --- | --- | --- |
| orchestrator | 86 | 0 | 137,403 | 7,693 | 3.7 |
| worker | 9 | 0 | 20,609 | 13,085 | 7.4 |
| writer | 50 | 0 | 133,638 | 6,458 | 5.2 |

## Orchestrator decisions

Decisions are only made where there was a real choice. "model" means the first reply was used, "model_retry" the second, and "fallback" that the fixed rule decided.

| Kind | Count by source |
| --- | --- |
| wake | model: 21 |

Worker records: 6 files, 0 components left without a record.

## The agent orchestrator

Each wake-up is a short conversation in which Qwen uses tools. "model" means Qwen did everything, "model+guardian" that the guardian corrected something it left undone, and "guardian" that Qwen could not act (a model error), so the guardian did it all.

| Measurement | Value |
| --- | --- |
| Wake-ups | 21 |
| Wake-ups by source | model: 21 |
| Qwen turns | 86 (4.1 per wake-up) |
| Tool calls | 122 |
| Tool calls refused | 27 |
| Reminders | 0 |
| Replies without a tool call | 0 |
| Wake-ups with a model error | 0 |
| Guardian corrections | none |
| Time in wake-ups | 3.7 minutes |
| Writers run again with less context | 1 |
| Context of each docstring's last attempt | full: 47, target: 1 |

Tools used: get_status 22, list_ready 52, start_workers 5, start_writers 22, wait 21

Why tool calls were refused:

- start_writers: no writer slot: 18
- start_writers: not been listed: 6
- start_writers: is not ready: 2
- start_writers: already running: 1

# Compared with the other runs

All rows in a table are for the same components. A docstring that could not be used counts as a failure.

## All components

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MADoc-R, scheduler | 48 | 97.9% | 66.7% | 1.000 | 0.820 | 0.901 | 90.0% | 86.7% | 80.0% | 0.198 | 0.227 | 0.029 | 0.037 |
| MADoc-R, agent | 48 | 97.9% | 62.5% | 1.000 | 0.860 | 0.925 | 80.0% | 93.3% | 86.7% | 0.198 | 0.224 | 0.028 | 0.040 |

## Every run gave a usable docstring

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MADoc-R, scheduler | 47 | 100.0% | 68.1% | 1.000 | 0.820 | 0.901 | 90.0% | 86.7% | 80.0% | 0.202 | 0.231 | 0.029 | 0.037 |
| MADoc-R, agent | 47 | 100.0% | 63.8% | 1.000 | 0.860 | 0.925 | 80.0% | 93.3% | 86.7% | 0.202 | 0.229 | 0.029 | 0.040 |

## Components whose files have dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MADoc-R, scheduler | 41 | 97.6% | 73.2% | 1.000 | 0.820 | 0.901 | 90.0% | 86.7% | 80.0% | 0.204 | 0.230 | 0.030 | 0.039 |
| MADoc-R, agent | 41 | 97.6% | 70.7% | 1.000 | 0.860 | 0.925 | 80.0% | 93.3% | 86.7% | 0.204 | 0.226 | 0.029 | 0.042 |

## Components whose files have no dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MADoc-R, scheduler | 7 | 100.0% | 28.6% | – | – | – | – | – | – | 0.162 | 0.208 | 0.023 | 0.023 |
| MADoc-R, agent | 7 | 100.0% | 14.3% | – | – | – | – | – | – | 0.161 | 0.210 | 0.022 | 0.021 |
