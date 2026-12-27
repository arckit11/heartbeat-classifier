# Version 1 against version 2

Learning project. Not a medical device. Not for diagnosis.

Written by `heartbeat improve evaluate`.

**Version 2 was designed after version 1's test results had been seen.** Its choices were made on the DS1 folds only, but its test numbers are still less clean than version 1's. Quote them with that said.

Version 2: balanced, shared epoch, 3 models; M1 with balanced weights. Repeated 5 times.

## Targets (M3 on DS2)

| Target | Measure | Goal | Version 1 | Version 2 |
|---|---|---|---|---|
| T1 | V recall | at least 88% | 86.3% (MISSED) | 87.4% (MISSED) |
| T1 | V precision | at least 88% | 66.5% (MISSED) | 63.4% (MISSED) |
| T2 | S recall | at least 50% | 53.9% (met) | 52.9% (met) |
| T2 | S precision | at least 40% | 40.6% (met) | 41.4% (met) |
| T3 | Macro F1 | above 0.60 | 0.534 (MISSED) | 0.532 (MISSED) |
| T4 | M3 parameters | under 1,000,000 | 253,860 (met) | 761,580 (met) |

## DS2 (unseen patients)

| Run | Recall N | Precision N | Recall S | Precision S | Recall V | Precision V | Recall F | Precision F | Macro F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 LightGBM, version 1 | 99.3% | 95.8% | 11.8% | 61.9% | 95.8% | 90.8% | 2.1% | 22.9% | 0.536 | 95.1% |
| M1 LightGBM, version 2 | 98.4% | 96.3% | 17.0% | 44.4% | 96.5% | 86.7% | 19.9% | 41.4% | 0.600 | 94.7% |
| M2 CNN, shape only, version 1 | 64.9% | 96.0% | 11.1% | 6.2% | 90.1% | 47.7% | 9.2% | 0.3% | 0.367 | 64.1% |
| M2 CNN, shape only, version 2 | 65.5% | 95.4% | 12.8% | 6.5% | 90.4% | 48.3% | 8.6% | 0.4% | 0.374 | 64.8% |
| M3 CNN, version 1 | 86.9% | 97.1% | 53.9% | 40.6% | 86.3% | 66.5% | 5.9% | 0.6% | 0.534 | 85.0% |
| M3 CNN, version 2 | 87.8% | 97.0% | 52.9% | 41.4% | 87.4% | 63.4% | 4.3% | 0.7% | 0.532 | 85.9% |

### CNN, version 2 minus version 1

| Measure | Difference | 95% interval |
|---|---|---|
| Recall N | +0.9 points | +0.1 to +1.8 |
| Precision N | -0.1 points | -0.3 to +0.1 |
| Recall S | -1.0 points | -2.2 to +4.8 |
| Precision S | +0.8 points | -3.2 to +4.8 |
| Recall V | +1.1 points | +0.3 to +2.6 |
| Precision V | -3.1 points | -5.5 to +1.3 |
| Recall F | -1.6 points | -3.0 to +1.4 |
| Precision F | +0.1 points | +0.0 to +0.9 |
| Macro F1 | -0.002 | -0.011 to +0.010 |

### CNN minus LightGBM, both version 2

| Measure | Difference | 95% interval |
|---|---|---|
| Recall N | -10.6 points | -21.4 to -2.5 |
| Precision N | +0.7 points | -0.9 to +3.1 |
| Recall S | +35.8 points | +3.7 to +41.1 |
| Precision S | -3.0 points | -38.7 to +14.9 |
| Recall V | -9.1 points | -19.9 to -1.6 |
| Precision V | -23.3 points | -39.3 to +4.7 |
| Recall F | -15.5 points | -17.5 to +25.2 |
| Precision F | -40.8 points | -57.7 to +0.0 |
| Macro F1 | -0.068 | -0.199 to +0.049 |

## INCART

| Run | Recall N | Precision N | Recall S | Precision S | Recall V | Precision V | Recall F | Precision F | Macro F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 LightGBM, version 1 | 98.3% | 98.8% | 80.9% | 36.6% | 88.3% | 98.2% | 30.6% | 10.5% | 0.644 | 96.9% |
| M1 LightGBM, version 2 | 97.8% | 99.0% | 87.8% | 32.5% | 89.1% | 97.0% | 27.9% | 15.0% | 0.645 | 96.6% |
| M3 CNN, version 1 | 94.0% | 99.3% | 95.2% | 26.0% | 88.0% | 86.2% | 42.5% | 4.0% | 0.579 | 93.3% |
| M3 CNN, version 2 | 95.2% | 99.4% | 95.7% | 27.8% | 89.1% | 87.2% | 40.8% | 6.9% | 0.600 | 94.4% |

### CNN, version 2 minus version 1

| Measure | Difference | 95% interval |
|---|---|---|
| Recall N | +1.2 points | +0.6 to +1.9 |
| Precision N | +0.1 points | +0.0 to +0.2 |
| Recall S | +0.5 points | +0.2 to +3.0 |
| Precision S | +1.8 points | +0.4 to +3.4 |
| Recall V | +1.1 points | +0.1 to +2.1 |
| Precision V | +0.9 points | -1.1 to +2.8 |
| Recall F | -1.6 points | -7.2 to +1.6 |
| Precision F | +2.9 points | +0.4 to +6.4 |
| Macro F1 | +0.021 | +0.009 to +0.033 |

### CNN minus LightGBM, both version 2

| Measure | Difference | 95% interval |
|---|---|---|
| Recall N | -2.6 points | -4.7 to -0.7 |
| Precision N | +0.4 points | +0.2 to +0.6 |
| Recall S | +7.9 points | +3.8 to +19.7 |
| Precision S | -4.7 points | -22.2 to +4.5 |
| Recall V | +0.0 points | -3.3 to +3.8 |
| Precision V | -9.9 points | -16.6 to -1.0 |
| Recall F | +13.0 points | +3.0 to +26.8 |
| Precision F | -8.1 points | -16.9 to -1.4 |
| Macro F1 | -0.045 | -0.091 to -0.003 |

## SVDB

| Run | Recall N | Precision N | Recall S | Precision S | Recall V | Precision V | Recall F | Precision F | Macro F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 LightGBM, version 1 | 94.5% | 95.2% | 22.9% | 32.4% | 88.3% | 60.8% | 4.3% | 0.3% | 0.486 | 89.4% |
| M1 LightGBM, version 2 | 93.5% | 96.3% | 32.5% | 37.0% | 90.2% | 57.2% | 4.3% | 0.2% | 0.500 | 89.3% |
| M3 CNN, version 1 | 89.2% | 96.1% | 42.1% | 35.0% | 85.6% | 61.5% | 10.4% | 0.1% | 0.506 | 85.9% |
| M3 CNN, version 2 | 90.2% | 96.2% | 44.6% | 36.3% | 86.1% | 63.0% | 9.6% | 0.1% | 0.515 | 87.0% |

### CNN, version 2 minus version 1

| Measure | Difference | 95% interval |
|---|---|---|
| Recall N | +1.0 points | +0.4 to +1.6 |
| Precision N | +0.1 points | +0.1 to +0.2 |
| Recall S | +2.5 points | +1.3 to +4.2 |
| Precision S | +1.3 points | -0.6 to +3.5 |
| Recall V | +0.5 points | -1.1 to +1.7 |
| Precision V | +1.5 points | -0.4 to +3.6 |
| Recall F | -0.9 points | -10.0 to +0.0 |
| Precision F | +0.0 points | -0.0 to +0.1 |
| Macro F1 | +0.009 | +0.004 to +0.015 |

### CNN minus LightGBM, both version 2

| Measure | Difference | 95% interval |
|---|---|---|
| Recall N | -3.3 points | -7.1 to +1.0 |
| Precision N | -0.0 points | -0.5 to +0.5 |
| Recall S | +12.1 points | +4.6 to +20.8 |
| Precision S | -0.7 points | -27.8 to +14.1 |
| Recall V | -4.1 points | -10.0 to -0.2 |
| Precision V | +5.8 points | -6.7 to +17.4 |
| Recall F | +5.2 points | +0.0 to +50.0 |
| Precision F | -0.2 points | -1.9 to +0.1 |
| Macro F1 | +0.015 | -0.028 to +0.053 |
