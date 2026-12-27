# Heartbeat Classifier

A small PyTorch model that labels heartbeats in ECG recordings, tested on patients it has never seen.

**Learning project. Not a medical device. Not for diagnosis.**

Work in progress: see [PROGRESS.md](PROGRESS.md). The data pipeline is built. No model has been
scored yet.

## Get the data

Needs [uv](https://docs.astral.sh/uv/) and about 0.9 GB for the recordings.

```
uv sync
uv run heartbeat download
uv run heartbeat prepare
```

Sources and licences: [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
