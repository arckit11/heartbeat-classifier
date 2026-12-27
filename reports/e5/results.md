# E5: where does it fail?

Learning project. Not a medical device. Not for diagnosis.

Written by `heartbeat evaluate`.

M3 on unseen patients (DS2): the 5 records with the most missed and false S and V beats. Counts are averages over the seeds.

| Record | Beats | S beats | Missed S | False S | V beats | Missed V | False V | All beats wrong |
|---|---|---|---|---|---|---|---|---|
| 232 | 1,780 | 1,382 | 658.6 | 1.4 | 0 | 0.0 | 33.0 | 37.1% |
| 233 | 3,077 | 7 | 6.8 | 13.0 | 830 | 105.6 | 538.4 | 62.3% |
| 214 | 2,258 | 0 | 0.0 | 52.0 | 256 | 31.8 | 477.6 | 70.3% |
| 222 | 2,481 | 209 | 79.6 | 209.2 | 0 | 0.0 | 227.6 | 21.3% |
| 219 | 2,154 | 7 | 2.8 | 358.2 | 64 | 2.2 | 24.2 | 20.2% |

These records hold 67.4% of all such errors.

![Beats the model got wrong](worst_patients.png)

The plot shows seed 0 only, up to 8 beats in each panel.
