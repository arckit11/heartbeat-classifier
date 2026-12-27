# Progress

| Phase | What | Status |
|---|---|---|
| 0 | Preflight and skeleton | DONE |
| 1 | Data | DONE |
| 2 | Baselines | DONE |
| 3 | CNN | DONE |
| 4 | Final test | DONE |
| 5 | Demo | DONE |
| 6 | Write-up | TODO |

## Phase 0 (2026-12-27)

- `make preflight`: 11 checks, all OK.
- `make verify`: exit 0 (Ruff lint and format, mypy strict, 5 tests).
- PyTorch 2.16.0 sees the RTX 4050.
- CI passed on GitHub for the Phase 0 commit.

## Phase 1 (2026-12-27)

- Downloaded `mitdb`, `incartdb` and `svdb`; every file matched PhysioNet's SHA-256.
- Beat totals match the published numbers: 109,494, 175,907 and 184,583.
- Usable DS1 beats: 45,847 N, 944 S, 3,788 V, 414 F. All counts: `reports/data/counts.json`.
- Tests show no record is in both DS1 and DS2, and that the last beat of every recording is still
  on its peak after resampling. The peak test fails if 128/257 is rounded to 1/2.
- Looked at 20 DS1 beats per class: `reports/data/beats_ds1.png`.
- `make verify`: exit 0, 39 tests (7 need the downloaded data and are skipped without it).

## Phase 2 (2026-12-27)

- Scoring is tested on a ten-beat case worked out by hand. Intervals resample patients.
- E1 for M1, in `reports/e1/results.md`. Settings were committed before DS2 was scored.
- Unseen patients: macro F1 0.536, V recall 95.8%, S recall 11.8%.
- Random split (wrong): macro F1 0.925, S recall 90.2%.
- Missed: macro F1 is 4.4 points under the earlier 0.58 estimate, mostly class F. See
  `docs/DECISIONS.md`.
- `make verify`: exit 0, 54 tests.

## Phase 3 (2026-12-27)

- M2 and M3 (253,860 parameters). M3 memorises 100 beats perfectly, random labels and real.
- E3 on DS1 folds, in `reports/e3/`: balanced sampling chosen. Every run is in `folds.json`.
- M3 on held-out training patients: macro F1 0.510, S recall 42.1% at 30.9% precision, V recall
  85.6% at 52.7% precision. M2 (shape only) macro F1 0.358.
- Settings for the final models are in `config/final.yaml`: M2 stops at epoch 5, M3 at epoch 12.
- DS2, INCART and SVDB were not used.
- `make verify`: exit 0, 69 tests.

## Phase 4 (2026-12-27)

- Final models: 5 seeds each of M2 and M3. Settings and code committed before scoring
  (`reports/run.json` names the commit).
- DS2, INCART and SVDB scored once with the CNNs. M1 had been scored on DS2 in Phase 2, and gave
  identical numbers here.
- Reports: E1 (with the main chart), E2, E4, E5 and `reports/targets.md`.
- **Missed targets:** V recall 86.3% and V precision 66.5% (goal 88%), macro F1 0.534 (goal
  above 0.60). Met: S recall 53.9%, S precision 40.6%, 253,860 parameters.
- `make verify`: exit 0, 73 tests.

## Round two (2026-12-27)

- Compared 8 CNN variants on the DS1 folds, with the rule committed first: no real difference.
- Scored version 2 on DS2, INCART and SVDB (the second look at the test sets). DS2 macro F1 0.532
  against version 1's 0.534. See `reports/v2/`.
- Version 1 stays the headline and the demo model.
- `make verify`: exit 0, 80 tests.

## Phase 5 (2026-12-27)

- M2 and M3 exported to ONNX. On 1,000 DS2 beats the largest difference from PyTorch is under
  0.00001 (limit 0.001): `reports/onnx/agreement.json`.
- One page in `web/`: five half-minute clips from DS2, the model running in the browser, a switch
  between shape only and shape with timing.
- Playwright at 375 and 1440 px opens each clip, clicks a beat, flips the switch, and checks every
  score in the browser against ONNX Runtime in Python. Also: keyboard use, mistakes marked by more
  than colour, no sideways scrolling, under 5 MB compressed.
- Looked at the screenshots at both widths. Fixed: the page jumped away from the trace on every
  click (now a bar stays in view), uneven labels, cramped spacing, footer width.
- `make verify`: exit 0, 88 tests. `make verify-web`: exit 0, 20 tests.
- Not done: the page is not published. That needs a push, and Pages switched on in the repository.
