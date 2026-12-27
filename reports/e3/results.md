# E3: how should rare classes be treated?

Learning project. Not a medical device. Not for diagnosis.

Written by `heartbeat train`. Model M3, five folds by patient inside DS1, 3 seeds. These are training patients, not the test.
Intervals are 95%, from 2,000 resamples of patients.

| Measure | Plain loss | Class weights | Balanced sampling |
|---|---|---|---|
| Recall N | 91.4% (82.3% to 99.2%) | 91.5% (83.2% to 98.5%) | 91.9% (84.0% to 98.5%) |
| Precision N | 97.5% (95.3% to 99.4%) | 98.2% (96.6% to 99.5%) | 98.3% (96.8% to 99.5%) |
| Recall S | 28.3% (13.8% to 49.8%) | 35.3% (20.3% to 55.7%) | 42.1% (22.8% to 75.5%) |
| Precision S | 31.0% (8.1% to 72.3%) | 32.3% (9.9% to 68.4%) | 30.9% (9.3% to 61.9%) |
| Recall V | 84.9% (72.1% to 94.2%) | 87.2% (71.3% to 96.9%) | 85.6% (71.5% to 95.5%) |
| Precision V | 47.0% (23.5% to 87.6%) | 50.1% (26.4% to 86.3%) | 52.7% (28.9% to 86.1%) |
| Recall F | 1.9% (0.0% to 38.0%) | 11.4% (4.4% to 39.1%) | 11.0% (2.4% to 45.7%) |
| Precision F | 2.4% (0.0% to 11.8%) | 7.4% (0.1% to 30.1%) | 6.5% (0.1% to 26.4%) |
| Macro F1 | 0.467 (0.381 to 0.566) | 0.503 (0.398 to 0.603) | 0.510 (0.405 to 0.618) |
| Macro F1 by seed | 0.464, 0.454, 0.483 | 0.505, 0.524, 0.482 | 0.521, 0.512, 0.504 |
| Accuracy | 89.0% | 89.5% | 89.8% |
| Shared epoch | 11 | 7 | 12 |

**Chosen: Balanced sampling**, the highest macro F1. The rule was fixed before the run.

Difference in macro F1 from the chosen method, on the same draws of patients. An interval that includes 0 means these folds cannot tell the two apart.

| Chosen minus | Interval |
|---|---|
| Plain loss | +0.004 to +0.074 |
| Class weights | -0.013 to +0.034 |

## M2 (shape only) with balanced sampling, same folds

| Class | M2 recall | M2 precision | M3 recall | M3 precision |
|---|---|---|---|---|
| N | 66.2% | 98.5% | 91.9% | 98.3% |
| S | 43.6% | 6.2% | 42.1% | 30.9% |
| V | 93.2% | 30.6% | 85.6% | 52.7% |
| F | 21.0% | 4.2% | 11.0% | 6.5% |

Macro F1: M2 0.358, M3 0.510. M2's shared epoch: 5.
