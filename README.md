# Heartbeat Classifier

A small PyTorch model that labels heartbeats in ECG recordings, tested on patients it has never seen.

**Learning project. Not a medical device. Not for diagnosis.**

Work in progress: see [PROGRESS.md](PROGRESS.md). The models are trained and tested; the demo and
full write-up are not done. Results: [targets met and missed](reports/targets.md),
[random split against patient split](reports/e1/results.md),
[does context help](reports/e2/results.md), [other hospitals](reports/e4/results.md),
[where it fails](reports/e5/results.md),
[a second round of changes](reports/v2/results.md), which did not improve the main result.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and about 0.9 GB for the recordings.

```
uv sync
uv run heartbeat download
uv run heartbeat prepare
uv run heartbeat train cv     # choose settings on training patients, about 40 minutes on a GPU
uv run heartbeat train final  # train the final models
uv run heartbeat evaluate     # score the test sets and write reports/
```

Sources and licences: [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
