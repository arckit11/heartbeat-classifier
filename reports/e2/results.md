# E2: does context and timing help?

Learning project. Not a medical device. Not for diagnosis.

Written by `heartbeat evaluate`.

Unseen patients (DS2). M3 differs from M2 in three ways, so no one of them gets the credit alone: it sees how the beat differs from nearby beats, it sees the timing, and it trained for a different number of epochs (each chosen on DS1).

| Run | Recall N | Precision N | Recall S | Precision S | Recall V | Precision V | Recall F | Precision F | Macro F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| M2, beat shape only | 64.9% | 96.0% | 11.1% | 6.2% | 90.1% | 47.7% | 9.2% | 0.3% | 0.367 | 64.1% |
| M3, with nearby beats and timing | 86.9% | 97.1% | 53.9% | 40.6% | 86.3% | 66.5% | 5.9% | 0.6% | 0.534 | 85.0% |

## Difference

Both are scored on the same draws of patients. An interval that includes 0 means this test cannot tell them apart.

| Measure | M3 minus M2 | Interval |
|---|---|---|
| Recall N | +22.0 points | +12.4 to +32.7 |
| Precision N | +1.1 points | -0.1 to +3.2 |
| Recall S | +42.8 points | +9.4 to +50.4 |
| Precision S | +34.4 points | +3.8 to +62.9 |
| Recall V | -3.8 points | -12.4 to +4.7 |
| Precision V | +18.8 points | -4.3 to +42.3 |
| Recall F | -3.3 points | -33.6 to -1.9 |
| Precision F | +0.2 points | -0.1 to +2.4 |
| Macro F1 | +0.167 | +0.059 to +0.248 |

## M2, beat shape only

49,684 beats from 22 patients.
Average of 5 seeds. Intervals are for that average.

| Class | Beats | Most from one patient | Recall | Precision | F1 |
|---|---|---|---|---|---|
| N | 44,239 | 6.2% | 64.9% (50.6% to 79.7%) | 96.0% (90.3% to 99.5%) | 77.3% (65.4% to 87.2%) |
| S | 1,837 | 75.2% | 11.1% (2.1% to 51.7%) | 6.2% (1.8% to 11.2%) | 7.9% (2.1% to 15.6%) |
| V | 3,220 | 25.8% | 90.1% (80.5% to 94.8%) | 47.7% (22.8% to 75.3%) | 61.1% (34.4% to 81.8%) |
| F | 388 | 93.3% | 9.2% (6.8% to 60.0%) | 0.3% (0.0% to 1.2%) | 0.7% (0.1% to 2.0%) |

Lowest to highest seed:

| Class | Recall | Precision | F1 |
|---|---|---|---|
| N | 55.7% to 70.8% | 94.4% to 98.2% | 70.8% to 81.2% |
| S | 9.8% to 12.2% | 4.0% to 9.1% | 5.9% to 10.3% |
| V | 84.5% to 96.2% | 30.2% to 66.2% | 46.0% to 75.5% |
| F | 3.4% to 20.4% | 0.1% to 0.6% | 0.2% to 1.2% |

Macro F1 across seeds: 0.327 to 0.418.

Macro F1: 0.367 (0.287 to 0.443). Accuracy: 64.1% (50.8% to 77.6%).

| True \ predicted | N | S | V | F |
|---|---|---|---|---|
| **N** | 28,716 (64.9%) | 3,228 (7.3%) | 3,129 (7.1%) | 9,166 (20.7%) |
| **S** | 846 (46.0%) | 204 (11.1%) | 560 (30.5%) | 227 (12.3%) |
| **V** | 104 (3.2%) | 69 (2.1%) | 2,902 (90.1%) | 145 (4.5%) |
| **F** | 291 (75.1%) | 5 (1.4%) | 56 (14.4%) | 36 (9.2%) |

## M3, with nearby beats and timing

49,684 beats from 22 patients.
Average of 5 seeds. Intervals are for that average.

| Class | Beats | Most from one patient | Recall | Precision | F1 |
|---|---|---|---|---|---|
| N | 44,239 | 6.2% | 86.9% (76.1% to 95.5%) | 97.1% (92.9% to 99.8%) | 91.7% (85.0% to 96.5%) |
| S | 1,837 | 75.2% | 53.9% (44.3% to 69.6%) | 40.6% (7.2% to 69.6%) | 46.1% (12.5% to 59.5%) |
| V | 3,220 | 25.8% | 86.3% (72.2% to 94.6%) | 66.5% (45.1% to 89.5%) | 74.8% (57.1% to 89.3%) |
| F | 388 | 93.3% | 5.9% (3.1% to 40.0%) | 0.6% (0.0% to 3.3%) | 1.1% (0.0% to 3.8%) |

Lowest to highest seed:

| Class | Recall | Precision | F1 |
|---|---|---|---|
| N | 84.8% to 87.7% | 96.1% to 97.9% | 90.9% to 92.1% |
| S | 35.9% to 69.3% | 30.5% to 52.9% | 33.0% to 60.1% |
| V | 81.6% to 91.2% | 54.7% to 72.4% | 68.4% to 78.6% |
| F | 0.5% to 16.0% | 0.1% to 1.4% | 0.2% to 2.6% |

Macro F1 across seeds: 0.497 to 0.571.

Macro F1: 0.534 (0.438 to 0.591). Accuracy: 85.0% (75.5% to 93.2%).

| True \ predicted | N | S | V | F |
|---|---|---|---|---|
| **N** | 38,461 (86.9%) | 1,394 (3.2%) | 1,309 (3.0%) | 3,074 (6.9%) |
| **S** | 714 (38.9%) | 990 (53.9%) | 129 (7.0%) | 4 (0.2%) |
| **V** | 112 (3.5%) | 45 (1.4%) | 2,778 (86.3%) | 286 (8.9%) |
| **F** | 345 (89.0%) | 2 (0.5%) | 18 (4.7%) | 23 (5.9%) |
