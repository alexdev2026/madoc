# Baseline 1 and Baseline 2 with granite-4-h-tiny

Scored with commit `edf04b8db615b169fe356d7d330e0e8f80d0ed02`.

Both rows in a table are for the same components. A docstring that could not be used counts as a failure.

## All components

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 3,669 | 86.3% | 69.1% | 0.999 | 0.671 | 0.803 | 46.1% | 77.5% | 66.0% | 0.189 | 0.241 | 0.053 | 0.066 |
| Baseline 2 | 3,669 | 70.9% | 38.2% | 0.996 | 0.396 | 0.567 | 17.3% | 59.6% | 53.3% | 0.144 | 0.189 | 0.038 | 0.055 |

## Both baselines gave a usable docstring

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 2,343 | 100.0% | 80.6% | 0.999 | 0.765 | 0.866 | 51.1% | 81.8% | 68.3% | 0.218 | 0.277 | 0.059 | 0.065 |
| Baseline 2 | 2,343 | 100.0% | 55.7% | 0.996 | 0.634 | 0.775 | 27.2% | 71.9% | 62.6% | 0.205 | 0.268 | 0.053 | 0.057 |

## Components whose files have dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 3,203 | 85.5% | 68.6% | 0.999 | 0.667 | 0.800 | 45.7% | 77.5% | 66.6% | 0.190 | 0.241 | 0.055 | 0.069 |
| Baseline 2 | 3,203 | 67.9% | 33.3% | 0.996 | 0.367 | 0.537 | 13.6% | 57.1% | 52.1% | 0.139 | 0.181 | 0.037 | 0.057 |

## Components whose files have no dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 466 | 91.8% | 72.3% | 1.000 | 0.720 | 0.837 | 49.1% | 78.0% | 61.4% | 0.178 | 0.243 | 0.042 | 0.043 |
| Baseline 2 | 466 | 91.8% | 72.5% | 1.000 | 0.731 | 0.844 | 45.6% | 80.0% | 63.1% | 0.177 | 0.244 | 0.042 | 0.041 |
