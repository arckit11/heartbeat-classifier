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
