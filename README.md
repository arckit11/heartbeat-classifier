# Heartbeat Classifier

A small PyTorch model that reads ECG recordings and labels each heartbeat as one of four types,
tested on patients it has never seen.

**Learning project. Not a medical device. Not for diagnosis.**

## Shuffled beats against unseen patients

Many heartbeat classifiers cut recordings into beats and shuffle them all, so one patient's beats
land in both training and test. The model then partly recognises the person. The rows marked
**wrong** do this on purpose, to show how much it flatters the result. Each cell is
recall / precision.

<!-- table: split -->
| Model and test | N recall / precision | S recall / precision | V recall / precision | F recall / precision | Macro F1 | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM, beats shuffled (**wrong**) | 99.9% / 99.5% | 90.2% / 97.6% | 98.1% / 98.3% | 69.0% / 90.8% | 0.925 | 99.3% |
| LightGBM, unseen patients | 99.3% / 95.8% | 11.8% / 61.9% | 95.8% / 90.8% | 2.1% / 22.9% | 0.536 | 95.1% |
| CNN, beats shuffled (**wrong**) | 98.8% / 99.9% | 97.5% / 82.8% | 98.4% / 96.8% | 91.1% / 64.9% | 0.903 | 98.7% |
| CNN, unseen patients | 86.9% / 97.1% | 53.9% / 40.6% | 86.3% / 66.5% | 5.9% / 0.6% | 0.534 | 85.0% |
| Always answers normal, unseen patients | 100.0% / 89.0% | 0.0% / none | 0.0% / none | 0.0% / none | 0.235 | 89.0% |
<!-- end table -->

With unseen patients, LightGBM finds 11.8%<!--e1/results#lgbm_patient_split.classes.S.recall--> of
S beats, against 90.2%<!--e1/results#lgbm_random_split_wrong.classes.S.recall--> when beats are
shuffled. Always answering "normal" looks accurate only because most beats are normal.

![Recall for each class, shuffled beats against unseen patients](reports/e1/recall.png)

## The task

The input is a recording and the position of each beat. The output is a class for each beat:

- **N**: normal, including bundle branch block
- **S**: early beat from the upper heart (supraventricular)
- **V**: early beat from the lower heart (ventricular)
- **F**: a fusion of a normal and a ventricular beat

Training and test use the standard patient split of the MIT-BIH Arrhythmia Database. Patients with
pacemakers are left out.

<!-- table: data -->
| Set | N | S | V | F |
| --- | --- | --- | --- | --- |
| DS1, training | 45,847 | 944 | 3,788 | 414 |
| DS2, test | 44,239 | 1,837 | 3,220 | 388 |
<!-- end table -->

One flaw of the standard split: records 201 and 202 are the same person, on opposite sides.
Without record 202 the CNN's macro F1 is
0.533<!--e1/results#cnn_patient_split_without_202.macro_f1-->, against
0.534<!--e1/results#cnn_patient_split.macro_f1--> with it.

## How it works

Each recording is filtered (0.5 to 40 Hz), resampled to 128 Hz with the exact ratio, and scaled by
its median beat height. A short window is cut around each beat.

The main model is a 1D CNN with residual blocks and
253,860<!--targets#5.measured--> parameters. It sees the beat, how the beat differs from the average
of the beats around it, and eight numbers about its timing. The timing matters because an S beat
often has a normal shape and only comes early. Because it looks at later beats too, it suits
recorded files, not a live monitor.

All choices were made on the training patients, with cross-validation by patient. The test sets were
scored after the settings were committed. CNN results are the average of
5<!--e1/results#cnn_patient_split.seeds--> training runs.

## Results on unseen patients

The CNN on
49,684<!--e1/results#cnn_patient_split.beats--> beats from
22<!--e1/results#cnn_patient_split.patients--> patients. The intervals come from resampling patients,
not beats, and they are wide because there are few patients.

<!-- table: classes -->
| Class | Beats | Recall (95% interval) | Precision (95% interval) | F1 |
| --- | --- | --- | --- | --- |
| N | 44,239 | 86.9% (76.1% to 95.5%) | 97.1% (92.9% to 99.8%) | 91.7% |
| S | 1,837 | 53.9% (44.3% to 69.6%) | 40.6% (7.2% to 69.6%) | 46.1% |
| V | 3,220 | 86.3% (72.2% to 94.6%) | 66.5% (45.1% to 89.5%) | 74.8% |
| F | 388 | 5.9% (3.1% to 40.0%) | 0.6% (0.0% to 3.3%) | 1.1% |
<!-- end table -->

Its accuracy, 85.0%<!--e1/results#cnn_patient_split.accuracy-->, is **lower** than always answering
"normal", 89.0%<!--e1/results#always_normal.accuracy-->. It finds most V beats and about half the S
beats, and pays for that with false alarms. F is close to unusable.

### Targets, set before testing

<!-- table: targets -->
| Measure | Goal | Measured | Result |
| --- | --- | --- | --- |
| V recall | at least 88% | 86.3% | **missed** |
| V precision | at least 88% | 66.5% | **missed** |
| S recall | at least 50% | 53.9% | met |
| S precision | at least 40% | 40.6% | met |
| Macro F1 | above 0.60 | 0.534 | **missed** |
| M3 parameters | under 1,000,000 | 253,860 | met |
<!-- end table -->

### Do nearby beats and timing help?

<!-- table: context -->
| CNN | N recall / precision | S recall / precision | V recall / precision | F recall / precision | Macro F1 | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Beat shape only | 64.9% / 96.0% | 11.1% / 6.2% | 90.1% / 47.7% | 9.2% / 0.3% | 0.367 | 64.1% |
| Shape, nearby beats and timing | 86.9% / 97.1% | 53.9% / 40.6% | 86.3% / 66.5% | 5.9% / 0.6% | 0.534 | 85.0% |
<!-- end table -->

S recall rises by 42.8 points<!--e2/results#m3_minus_m2.S.recall.value--> and macro F1 by
+0.167<!--e2/results#m3_minus_m2.macro_f1.value-->. V recall does not improve. The two models also
trained for different numbers of epochs, so context may not deserve all the credit.

The CNN does not beat the simpler LightGBM model on macro F1
(0.534<!--e1/results#cnn_patient_split.macro_f1--> against
0.536<!--e1/results#lgbm_patient_split.macro_f1-->). It finds many more S beats and raises many more
false alarms.

### Other hospitals' data

Trained on MIT-BIH only, with no retraining or adjusting.

<!-- table: outside -->
| Model and database | N recall / precision | S recall / precision | V recall / precision | F recall / precision | Macro F1 | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM, INCART | 98.3% / 98.8% | 80.9% / 36.6% | 88.3% / 98.2% | 30.6% / 10.5% | 0.644 | 96.9% |
| CNN, INCART | 94.0% / 99.3% | 95.2% / 26.0% | 88.0% / 86.2% | 42.5% / 4.0% | 0.579 | 93.3% |
| LightGBM, SVDB | 94.5% / 95.2% | 22.9% / 32.4% | 88.3% / 60.8% | 4.3% / 0.3% | 0.486 | 89.4% |
| CNN, SVDB | 89.2% / 96.1% | 42.1% / 35.0% | 85.6% / 61.5% | 10.4% / 0.1% | 0.506 | 85.9% |
<!-- end table -->

### Where it fails

The five test records with the most missed and false S and V beats hold
67.4%<!--e5/results#s_v_errors_share_of_worst--> of all such errors. Counts are averages over the
training runs.

<!-- table: worst -->
| Record | Beats | Missed S | False S | Missed V | False V |
| --- | --- | --- | --- | --- | --- |
| 232 | 1,780 | 659 | 1 | 0 | 33 |
| 233 | 3,077 | 7 | 13 | 106 | 538 |
| 214 | 2,258 | 0 | 52 | 32 | 478 |
| 222 | 2,481 | 80 | 209 | 0 | 228 |
| 219 | 2,154 | 3 | 358 | 2 | 24 |
<!-- end table -->

In record 232<!--e5/results#worst.0.record--> most beats are S, so the nearby beats are S too and an
early beat looks ordinary. That is a likely reason, not a tested one.

### A second round of changes

After the first test results, one more round was run, with its selection rule fixed first and every
choice made on training patients. On the test patients its CNN scored macro F1
0.532<!--v2/results#ds2.m3_v2.macro_f1-->, against
0.534<!--v2/results#ds2.m3_v1.macro_f1--> before, so the first version stays the main result.
Because it was designed after the test had been seen, its numbers are less clean.
[Full comparison](reports/v2/results.md).

## Demo

A web page runs the model in the browser on half-minute clips from test patients, chosen by written
rules. Two of them show it failing. It takes no uploads. The page is not published online; run it
with [Node 24](https://nodejs.org/):

```
make demo      # then open http://localhost:4173
```

On 1,000<!--onnx/agreement#beats--> test beats, the exported model's probabilities are within
0.000001<!--onnx/agreement#m3--> of PyTorch's. The browser tests fail if the compressed site passes
5 MB.

## Run it from scratch

Needs [uv](https://docs.astral.sh/uv/), which installs Python 3.12, and about 0.9 GB for the
recordings. A GPU makes training much faster but is not required.

```
git clone https://github.com/arckit11/heartbeat-classifier.git
cd heartbeat-classifier
uv sync
uv run heartbeat download          # fetch the three databases and check them
uv run heartbeat prepare           # filter, resample, label
uv run heartbeat train cv          # choose settings on training patients (slow)
uv run heartbeat train final       # train the final models
uv run heartbeat evaluate          # score the test sets and write reports/
uv run heartbeat export            # write the demo's models and clips
```

The second round, after `evaluate`:

```
uv run heartbeat improve compare
uv run heartbeat improve final
uv run heartbeat improve evaluate
```

## Check it

No download needed:

```
make verify                                        # lint, types and tests
make check-claims                                  # README numbers against reports/
(cd web && npm ci && npx playwright install chromium)
make verify-web                                    # build the page and test it in a browser
```

`make check-claims` rebuilds every table above from `reports/` and checks each number in the text
against the value it names. A number with no source fails too. Training again on other hardware can
move the results a little; `uv run python scripts/check_claims.py --write` then updates the numbers,
and the sentences around them need reading again.

## Limits

- Few patients, and old recordings from one hospital for training.
- Beat positions come from the dataset. A real system must find the beats first and would make more
  mistakes.
- One lead only.
- Not checked by a doctor. Not a medical device.

## Data and licences

The recordings come from PhysioNet. Sources, citations and licences:
[docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
