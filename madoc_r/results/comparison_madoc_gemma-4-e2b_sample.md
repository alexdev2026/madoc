# MADoc and the baselines with gemma-4-e2b (300-component sample)

Scored with commit `965ea26ab7607da1351fcc714ecfc7f47858a5b3`.

Both rows in a table are for the same components. A docstring that could not be used counts as a failure.

## All components

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 300 | 90.7% | 31.3% | 1.000 | 0.880 | 0.936 | 80.5% | 90.3% | 78.3% | 0.199 | 0.246 | 0.049 | 0.063 |
| Baseline 2 | 300 | 91.3% | 58.3% | 0.996 | 0.712 | 0.830 | 61.0% | 73.7% | 69.6% | 0.205 | 0.233 | 0.043 | 0.056 |
| MADoc | 300 | 97.3% | 56.7% | 0.997 | 0.837 | 0.910 | 75.6% | 88.5% | 79.3% | 0.231 | 0.279 | 0.058 | 0.068 |

## All three gave a usable docstring

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 249 | 100.0% | 35.3% | 1.000 | 0.968 | 0.984 | 94.1% | 95.2% | 82.4% | 0.222 | 0.275 | 0.055 | 0.065 |
| Baseline 2 | 249 | 100.0% | 63.1% | 0.996 | 0.744 | 0.852 | 64.7% | 76.6% | 71.8% | 0.227 | 0.259 | 0.048 | 0.056 |
| MADoc | 249 | 100.0% | 59.8% | 1.000 | 0.845 | 0.916 | 79.4% | 89.9% | 80.9% | 0.243 | 0.294 | 0.060 | 0.071 |

## Components whose files have dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 262 | 89.3% | 30.5% | 1.000 | 0.878 | 0.935 | 81.1% | 90.2% | 78.8% | 0.197 | 0.244 | 0.049 | 0.065 |
| Baseline 2 | 262 | 90.5% | 61.5% | 0.996 | 0.693 | 0.817 | 59.5% | 71.5% | 68.9% | 0.205 | 0.230 | 0.043 | 0.055 |
| MADoc | 262 | 96.9% | 58.4% | 0.996 | 0.839 | 0.911 | 75.7% | 89.1% | 79.8% | 0.229 | 0.277 | 0.057 | 0.067 |

## Components whose files have no dependencies

| Run | Targets | Coverage | Google style | Parameter precision | Parameter recall | Parameter F1 | Exception coverage | Returns/Yields correct | Returns/Yields (strict rule) | ROUGE-L | METEOR | BLEU-4 (average) | BLEU-4 (corpus) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 1 | 38 | 100.0% | 36.8% | 1.000 | 0.909 | 0.952 | 75.0% | 91.7% | 75.0% | 0.211 | 0.265 | 0.047 | 0.047 |
| Baseline 2 | 38 | 97.4% | 36.8% | 1.000 | 0.909 | 0.952 | 75.0% | 91.7% | 75.0% | 0.207 | 0.259 | 0.046 | 0.058 |
| MADoc | 38 | 100.0% | 44.7% | 1.000 | 0.818 | 0.900 | 75.0% | 83.3% | 75.0% | 0.248 | 0.288 | 0.061 | 0.074 |
