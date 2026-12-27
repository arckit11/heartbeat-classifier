# Round two, on the DS1 folds

Learning project. Not a medical device. Not for diagnosis.

Written by `heartbeat improve compare`. Training patients only. Five folds by patient, 3 seeds. Version 1 is "balanced, shared epoch, 1 model".

## M3 variants

| Run | Recall N | Precision N | Recall S | Precision S | Recall V | Precision V | Recall F | Precision F | Macro F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| balanced, shared epoch, 1 model | 91.9% | 98.3% | 42.1% | 31.2% | 85.6% | 53.9% | 11.0% | 7.3% | 0.513 | 89.8% |
| balanced, shared epoch, 3 models | 91.7% | 98.5% | 42.5% | 32.9% | 86.4% | 49.3% | 10.4% | 10.2% | 0.513 | 89.8% |
| balanced, last epochs averaged, 1 model | 92.2% | 98.0% | 42.4% | 33.0% | 83.4% | 50.9% | 7.6% | 6.9% | 0.506 | 89.9% |
| balanced, last epochs averaged, 3 models | 92.1% | 98.1% | 43.1% | 34.6% | 84.1% | 49.5% | 6.5% | 7.6% | 0.507 | 89.9% |
| halfway balanced, shared epoch, 1 model | 92.0% | 98.1% | 34.7% | 26.1% | 84.6% | 62.6% | 11.2% | 3.0% | 0.501 | 89.7% |
| halfway balanced, shared epoch, 3 models | 92.6% | 98.1% | 34.1% | 27.6% | 84.4% | 58.6% | 8.0% | 2.9% | 0.498 | 90.2% |
| halfway balanced, last epochs averaged, 1 model | 91.5% | 97.8% | 34.8% | 30.4% | 82.3% | 49.8% | 7.1% | 3.6% | 0.484 | 89.0% |
| halfway balanced, last epochs averaged, 3 models | 91.7% | 97.8% | 33.5% | 30.6% | 82.4% | 49.6% | 7.2% | 4.4% | 0.485 | 89.2% |

**Chosen: balanced, shared epoch, 3 models**, the highest macro F1. The rule was fixed before the run.

## M2 with the chosen settings, and M1 with each kind of balancing

| Run | Recall N | Precision N | Recall S | Precision S | Recall V | Precision V | Recall F | Precision F | Macro F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| M2 CNN, shape only | 69.2% | 98.6% | 46.1% | 7.2% | 94.7% | 30.3% | 15.5% | 6.9% | 0.373 | 70.2% |
| M1 LightGBM, no balancing | 93.5% | 97.1% | 21.9% | 39.5% | 83.6% | 51.5% | 4.1% | 9.6% | 0.483 | 90.8% |
| M1 LightGBM, balanced | 93.0% | 97.5% | 26.4% | 27.0% | 85.1% | 52.2% | 0.2% | 0.7% | 0.468 | 90.5% |
| M1 LightGBM, halfway balanced | 93.4% | 97.2% | 21.9% | 29.4% | 85.5% | 52.6% | 0.0% | 0.0% | 0.464 | 90.8% |

M1 in version 2 takes the same balancing as the CNN, so the two compare fairly.
