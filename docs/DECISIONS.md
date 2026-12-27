# Decisions

Design choices, newest last.

## Phase 0

- Python libraries are pinned to fixed minor versions. They all resolved together, so none
  was stepped down. JavaScript packages are added in Phase 5.
- `make check-claims` and `make demo` exit with an error until they are built.

## Phase 1

- Filter: third-order Butterworth band-pass, run forwards and backwards so peaks do not shift.
  Applied at the original rate, before resampling. It uses later samples, so it suits recorded
  files, not a live monitor.
- Window: 36 samples before the beat position and 54 after, 90 in all at 128 Hz.
- Beat height, used for scaling: the median over a record's beats of the range within 0.1 s
  either side. It uses beat positions only, never labels.
- Edge rule: a beat is used only if its whole window is inside the recording. This gives 45,847
  normal beats in DS1, two more than an earlier estimate of 45,845. The other classes match.
- Beats outside the four classes stay in the prepared files, marked -1, so timing can be worked
  out from every beat.
- Channel 0 is V5, not lead II, in records 102, 104 and 114. Only 114 is used (102 and 104 are
  paced). It is kept on channel 0, not swapped.
- INCART patient numbers come from the record headers. SVDB publishes none, so each record is
  treated as one patient.
- The beat plot shows DS1 only, so test beats are not inspected.
- `wfdb` 7 also deprecates `rdrecord` and `rdheader`, so `read_record` and `read_header` are used.

## Phase 2

- "Nearby beats" are up to 8 before and 8 after, not the beat itself. The local average gap and its
  variation use the 8 gaps each side. Both look ahead, so they suit recorded files.
- A gap that does not exist (first or last beat) is filled with the local average.
- M1 is LightGBM with 120 trees and default settings: no class weights, nothing tuned.
- The random split (the wrong one) pools DS1 and DS2 and draws a test set the size of DS2,
  without stratifying.
- Intervals come from 2,000 resamples of patients. A draw with no beats of a class, or no
  predictions of it, is skipped for that class.
- Precision is undefined for a class never predicted. Its F1 counts as 0.

### M1 is below the earlier estimate for macro F1

On DS2, M1 has macro F1 0.536, where an earlier exploratory run gave 0.58. That is 4.4 points,
more than the 3 allowed without an explanation. V recall agrees (95.8% against 95.4%), and S recall
is close (11.8% against 12.7%), though S precision is higher (61.9% against 41.5%).

- The gap is in class F: recall 2.1% against 14.4%. N, S and V together average 0.702.
- F is nearly one person on each side: 90% of DS1's F beats are in record 208, and 93% of DS2's are
  in record 213. So the F score rests on how alike two people's beats are.
- The likely cause is that the earlier run's features were defined a little differently. They were
  not recorded. This is not proven: trying variants against DS2 would be tuning on the test set.
- The 95% interval for macro F1 (0.494 to 0.623) includes 0.58.

## Phase 3

Fixed before cross-validation was run:

- Each residual block halves the length. The first convolution is 15 samples wide. The timing
  inputs are standardised with the training beats' mean and spread, saved inside the model.
- Augmentation: noise and a slow wave on the beat only; height (up to 20%) and position (up to
  4 samples) on the beat and the nearby average together.
- Five folds by patient, listed in `config/train.yaml`. Three seeds for every method and fold.
- All 40 epochs are run, and each fold's best epoch is the one with the highest macro F1.
- The method chosen is the one with the highest macro F1 over all held-out DS1 beats, scored at
  one shared epoch: the median of the best epochs. This avoids each fold picking its own lucky
  epoch, and matches how the final models are trained.
- Final models follow the same 40-epoch learning-rate curve and stop at the shared epoch.

Seen after the run (nothing was changed because of it):

- Balanced sampling was chosen (macro F1 0.510). The folds cannot tell it apart from class weights
  (0.503). It is ahead of plain loss (0.467).
- A fold's best epoch ranged from 1 to 32 for the same method. With rare classes held by one or
  two patients, validation macro F1 is a noisy guide, so the shared epoch is a rough choice.
- V precision is 53%. Most false V calls are in fold 4, on normal beats of records 203, 207, 114
  and 108 (checked with seed 0), whose shapes are unusual. The other four folds are 86% to 100%.

## Phase 4

Fixed before DS2, INCART or SVDB were scored with these models:

- Scores for M2 and M3 are the average over 5 seeds, with the lowest and highest seed. Intervals
  resample patients and are for that average.
- Targets T1 to T3 are judged on M3's average on DS2.
- The demo will use seed 0, whatever it scores.
- E1 trains M3 on the random split with the settings chosen on patient folds, for the same epochs.
- "Worst patients" in E5 are the DS2 records with the most missed and false S and V beats.
- DS2 had already been scored once with M1 in Phase 2. M1 is unchanged.

Seen after scoring (no model or setting was changed because of it). Tables: `reports/`.

- Missed: V recall 86.3% and V precision 66.5% (both at least 88%), macro F1 0.534 (above 0.60).
- M3 does not beat M1 on macro F1 (0.534 against 0.536). It finds far more S beats (53.9% against
  11.8%) and raises many more false alarms. The two differ in model and in how rare classes are
  treated, so this does not show which of those causes the difference.
- F precision is 0.6%: about 3,074 normal beats are called F. Balanced sampling repeats F beats that
  come almost entirely from one patient; that is the likely cause.
- E2: M2 stopped after 5 epochs and finds only 64.9% of normal beats, so part of the gap to M3 may
  be M2 training less, not the added context.
- Seeds differ a lot on single patients: false V calls on record 233 run from 234 to 1,425. Seed 0,
  fixed for the demo beforehand, is the highest there.
- E4, M1 against the earlier estimate (recall / precision): INCART S 80.9 / 36.6 against
  78.2 / 27.3, V 88.3 / 98.2 against 91.6 / 97.3. SVDB S 22.9 / 32.4 against 26.1 / 32.2,
  V 88.3 / 60.8 against 90.7 / 62.5.
- E5: in record 232, 1,382 of 1,780 beats are S, and about half are missed. The likely reason is
  that context compares a beat with its neighbours, which here are mostly S beats too. Not tested.

## Round two (version 2)

Fixed before any round-two run. Version 1 had already been scored on the test sets, so version 2's
test numbers are less clean. Both versions stay in `reports/`.

- One round only. No variant is added after seeing a result.
- Sampling: balanced (version 1), or halfway (classes drawn by the square root of their size).
- Stopping: the shared median epoch (version 1), or all 40 epochs with the last 10 sets of weights
  averaged and batch-norm statistics measured again.
- Models: one, or the average of three models' probabilities (761,580 parameters).
- All 8 combinations are compared on the DS1 folds. The highest macro F1 wins.
- M2 takes the winning settings. M1 takes the same kind of balancing, as weights per beat.
- The test is DS2, INCART and SVDB. The random split (E1) is not repeated.
- The winner is trained 5 times over, to show the spread.

Seen after the run (tables: `reports/v2/`):

- On the DS1 folds no variant beat version 1 by more than 0.0002 of macro F1. The rule picked
  version 1's settings with three models averaged.
- On DS2, version 2's CNN is no better: macro F1 0.532 against 0.534. The same targets are missed.
  On INCART (0.600 against 0.579) and SVDB (0.515 against 0.506) it is slightly better.
- LightGBM with balanced weights scored 0.600 on DS2, up from 0.536. On the DS1 folds the same change
  made it worse (0.468 against 0.483). The DS1 folds would not have chosen it, so it is not adopted
  on the strength of its test score.
- Version 1 stays the headline result and the demo model. It was scored first, is one small model,
  and version 2 does not beat it on DS2. No further rounds.

## Phase 5

- The demo uses version 1, seed 0, as fixed in Phase 4. Its table shows the average of 5 seeds, so
  the clips can be better or worse than the table.
- Clips are picked by rules written in `heartbeat/export.py`, not by hand. In two of the five
  ("Where the model fails" and "A noisy trace") the model gets most beats wrong. They stay.
- S clip: S beats must be fewer than half, so there are normal beats to compare them with. Without
  this the rule picks a stretch of record 234 with 47 S beats and 9 normal ones.
- Beat positions come from the dataset. The nearby average and timing are worked out beforehand from
  the whole recording, because they need beats outside the half minute. The model itself runs in the
  browser.
- The 5 MB limit is counted as the compressed (gzip) download. Unpacked, the site is about 13.5 MB,
  mostly ONNX Runtime. This relies on GitHub Pages compressing `.wasm` files: not checked until the
  page is live.
- ONNX Runtime Web is held at 1.22.0. Newer versions have a larger `.wasm` file and go over 5 MB.
- Storing the weights in half precision would save more, but answers moved by up to 0.003, over the
  0.001 limit. Not used.
- The shape-only model is downloaded only when the switch is used.
- Heights are scaled per recording, so the paper's squares measure time, not millivolts. The page
  says so.
- Browser tests are `make verify-web`, apart from `make verify`, so the Python checks need no Node.
