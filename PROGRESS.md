# Progress

| Phase | What | Status |
|---|---|---|
| 0 | Preflight and skeleton | DONE |
| 1 | Data | DONE |
| 2 | Baselines | DONE |
| 3 | CNN | TODO |
| 4 | Final test | TODO |
| 5 | Demo | TODO |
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
