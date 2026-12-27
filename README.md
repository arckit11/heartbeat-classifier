# Heartbeat Classifier

A small PyTorch model that labels heartbeats in ECG recordings, tested on patients it has never seen.

**Learning project. Not a medical device. Not for diagnosis.**

Work in progress: see [PROGRESS.md](PROGRESS.md). The data pipeline and the
baselines are built: see [reports/e1/results.md](reports/e1/results.md).

## Run it

Needs [uv](https://docs.astral.sh/uv/) and about 0.9 GB for the recordings.

```
uv sync
uv run heartbeat download
uv run heartbeat prepare
uv run heartbeat evaluate e1
```

Sources and licences: [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
