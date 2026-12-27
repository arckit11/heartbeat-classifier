# E1: random split against patient split

Learning project. Not a medical device. Not for diagnosis.

Written by `heartbeat evaluate e1`. Intervals are 95%, from 2,000 resamples of patients.

| Run | Recall N | Precision N | Recall S | Precision S | Recall V | Precision V | Recall F | Precision F | Macro F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 LightGBM, beats shuffled at random (WRONG: patients leak) | 99.9% | 99.5% | 90.2% | 97.6% | 98.1% | 98.3% | 69.0% | 90.8% | 0.925 | 99.3% |
| M1 LightGBM, unseen patients (DS2) | 99.3% | 95.8% | 11.8% | 61.9% | 95.8% | 90.8% | 2.1% | 22.9% | 0.536 | 95.1% |
| M1 LightGBM, DS2 without record 202 | 99.3% | 95.6% | 10.9% | 59.5% | 95.8% | 91.0% | 2.1% | 26.7% | 0.533 | 95.0% |
| M0 always answers normal, unseen patients (DS2) | 100.0% | 89.0% | 0.0% | undefined | 0.0% | undefined | 0.0% | undefined | 0.235 | 89.0% |

## M1 LightGBM, beats shuffled at random (WRONG: patients leak)

49,684 beats from 43 patients.

| Class | Beats | Most from one patient | Recall | Precision | F1 |
|---|---|---|---|---|---|
| N | 44,405 | 4.2% | 99.9% (99.8% to 100.0%) | 99.5% (99.2% to 99.7%) | 99.7% (99.5% to 99.8%) |
| S | 1,392 | 49.2% | 90.2% (75.0% to 94.9%) | 97.6% (91.1% to 99.3%) | 93.7% (82.5% to 97.0%) |
| V | 3,503 | 14.1% | 98.1% (96.7% to 99.0%) | 98.3% (96.9% to 99.2%) | 98.2% (96.8% to 99.1%) |
| F | 384 | 47.9% | 69.0% (0.0% to 77.2%) | 90.8% (0.0% to 96.1%) | 78.4% (0.0% to 85.5%) |

Macro F1: 0.925 (0.716 to 0.946). Accuracy: 99.3% (98.9% to 99.6%).

| True \ predicted | N | S | V | F |
|---|---|---|---|---|
| **N** | 44,369 (99.9%) | 23 (0.1%) | 9 (0.0%) | 4 (0.0%) |
| **S** | 123 (8.8%) | 1,255 (90.2%) | 14 (1.0%) | 0 (0.0%) |
| **V** | 35 (1.0%) | 8 (0.2%) | 3,437 (98.1%) | 23 (0.7%) |
| **F** | 83 (21.6%) | 0 (0.0%) | 36 (9.4%) | 265 (69.0%) |

In training, the most from one patient: N 4.0%, S 50.2%, V 14.2%, F 46.4%.

## M1 LightGBM, unseen patients (DS2)

49,684 beats from 22 patients.

| Class | Beats | Most from one patient | Recall | Precision | F1 |
|---|---|---|---|---|---|
| N | 44,239 | 6.2% | 99.3% (98.6% to 99.9%) | 95.8% (89.5% to 99.5%) | 97.5% (94.1% to 99.5%) |
| S | 1,837 | 75.2% | 11.8% (6.2% to 45.5%) | 61.9% (30.9% to 90.7%) | 19.8% (11.4% to 52.9%) |
| V | 3,220 | 25.8% | 95.8% (92.0% to 98.2%) | 90.8% (74.4% to 96.8%) | 93.2% (83.4% to 96.8%) |
| F | 388 | 93.3% | 2.1% (0.0% to 2.2%) | 22.9% (0.0% to 60.0%) | 3.8% (0.0% to 4.2%) |

Macro F1: 0.536 (0.494 to 0.623). Accuracy: 95.1% (88.9% to 98.9%).

| True \ predicted | N | S | V | F |
|---|---|---|---|---|
| **N** | 43,949 (99.3%) | 112 (0.3%) | 163 (0.4%) | 15 (0.0%) |
| **S** | 1,496 (81.4%) | 216 (11.8%) | 118 (6.4%) | 7 (0.4%) |
| **V** | 109 (3.4%) | 21 (0.7%) | 3,085 (95.8%) | 5 (0.2%) |
| **F** | 348 (89.7%) | 0 (0.0%) | 32 (8.2%) | 8 (2.1%) |

In training, the most from one patient: N 7.0%, S 40.6%, V 26.2%, F 89.9%.

## M1 LightGBM, DS2 without record 202

47,549 beats from 21 patients.

| Class | Beats | Most from one patient | Recall | Precision | F1 |
|---|---|---|---|---|---|
| N | 42,179 | 6.5% | 99.3% (98.6% to 99.9%) | 95.6% (89.1% to 99.5%) | 97.4% (93.9% to 99.6%) |
| S | 1,782 | 77.5% | 10.9% (5.8% to 46.5%) | 59.5% (26.1% to 90.3%) | 18.5% (10.4% to 52.5%) |
| V | 3,201 | 25.9% | 95.8% (92.1% to 98.0%) | 91.0% (74.2% to 97.3%) | 93.3% (82.9% to 96.9%) |
| F | 387 | 93.5% | 2.1% (0.0% to 2.2%) | 26.7% (0.0% to 66.7%) | 3.8% (0.0% to 4.2%) |

Macro F1: 0.533 (0.492 to 0.623). Accuracy: 95.0% (88.9% to 99.0%).

| True \ predicted | N | S | V | F |
|---|---|---|---|---|
| **N** | 41,894 (99.3%) | 112 (0.3%) | 163 (0.4%) | 10 (0.0%) |
| **S** | 1,472 (82.6%) | 195 (10.9%) | 108 (6.1%) | 7 (0.4%) |
| **V** | 108 (3.4%) | 21 (0.7%) | 3,067 (95.8%) | 5 (0.2%) |
| **F** | 347 (89.7%) | 0 (0.0%) | 32 (8.3%) | 8 (2.1%) |

## M0 always answers normal, unseen patients (DS2)

49,684 beats from 22 patients.

| Class | Beats | Most from one patient | Recall | Precision | F1 |
|---|---|---|---|---|---|
| N | 44,239 | 6.2% | 100.0% (100.0% to 100.0%) | 89.0% (82.2% to 94.8%) | 94.2% (90.2% to 97.3%) |
| S | 1,837 | 75.2% | 0.0% (0.0% to 0.0%) | undefined | 0.0% (0.0% to 0.0%) |
| V | 3,220 | 25.8% | 0.0% (0.0% to 0.0%) | undefined | 0.0% (0.0% to 0.0%) |
| F | 388 | 93.3% | 0.0% (0.0% to 0.0%) | undefined | 0.0% (0.0% to 0.0%) |

Macro F1: 0.235 (0.226 to 0.243). Accuracy: 89.0% (82.2% to 94.8%).

| True \ predicted | N | S | V | F |
|---|---|---|---|---|
| **N** | 44,239 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **S** | 1,837 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **V** | 3,220 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **F** | 388 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
