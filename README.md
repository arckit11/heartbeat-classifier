# Heartbeat Classifier

A small PyTorch model that labels heartbeats in ECG recordings, tested on patients it has never seen.

**Learning project. Not a medical device. Not for diagnosis.**

Work in progress: see [PROGRESS.md](PROGRESS.md). The data pipeline, the
baselines and the CNN are built. So far: [baselines](reports/e1/results.md) and
[cross-validation on training patients](reports/e3/results.md). The CNN is not tested yet.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and about 0.9 GB for the recordings.

```
uv sync
uv run heartbeat download
uv run heartbeat prepare
uv run heartbeat evaluate e1
uv run heartbeat train       # cross-validation, about 40 minutes on an RTX 4050
```

Sources and licences: [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
