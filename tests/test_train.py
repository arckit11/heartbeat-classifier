import dataclasses

import numpy as np
import pytest
import torch

from heartbeat.data.prepare import load_config
from heartbeat.data.splits import DS1
from heartbeat.models.features import BeatSet, load_beats
from heartbeat.settings import load_settings
from heartbeat.train import augment, class_weights, default_device, epoch_order, fit, predict

SETTINGS = load_settings()
# The real loop and settings, run long enough to memorise 100 beats.
OVERFIT = dataclasses.replace(SETTINGS.cnn, epochs=150, learning_rate=0.003)
CPU = torch.device("cpu")


def random_beats(n: int) -> BeatSet:
    """Noise with random labels: there is nothing to learn, only to memorise."""
    rng = np.random.default_rng(0)
    return BeatSet(
        shape=rng.normal(size=(n, 90)).astype(np.float32),
        nearby=rng.normal(size=(n, 90)).astype(np.float32),
        timing=rng.normal(size=(n, 8)).astype(np.float32),
        labels=rng.integers(0, 4, n),
        patients=np.full(n, "p"),
        records=np.full(n, "r"),
    )


@pytest.mark.parametrize("use_context", [False, True])
def test_the_model_can_overfit_100_beats(use_context: bool) -> None:
    beats = random_beats(100)
    model = fit(beats, OVERFIT, "plain", 0, use_context, CPU, augmented=False)
    np.testing.assert_array_equal(predict(model, beats, CPU), beats.labels)


@pytest.mark.skipif(not load_config().processed_dir.exists(), reason="no data downloaded")
def test_the_model_can_overfit_100_real_beats() -> None:
    every = load_beats(load_config(), SETTINGS, DS1)
    keep = np.zeros(len(every), dtype=bool)
    for label in range(4):  # 25 of each class
        keep[np.random.default_rng(0).permutation(np.flatnonzero(every.labels == label))[:25]] = 1
    beats = every.take(keep)
    device = default_device()
    model = fit(beats, OVERFIT, "plain", 0, True, device, augmented=False)
    np.testing.assert_array_equal(predict(model, beats, device), beats.labels)


def test_the_same_seed_gives_the_same_model() -> None:
    beats = random_beats(64)
    short = dataclasses.replace(SETTINGS.cnn, epochs=2, batch_size=32)
    first, second = (fit(beats, short, "balanced", 1, True, CPU) for _ in range(2))
    for a, b in zip(first.state_dict().values(), second.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_class_weights_are_the_square_root_of_inverse_frequency() -> None:
    labels = torch.tensor([0] * 12 + [1] * 3 + [2])
    np.testing.assert_allclose(class_weights(labels), [(16 / 12) ** 0.5, (16 / 3) ** 0.5, 4.0, 0])


def test_balanced_order_draws_classes_equally_often() -> None:
    torch.manual_seed(0)
    labels = torch.tensor([0] * 9000 + [1] * 900 + [2] * 90 + [3] * 10)
    drawn = torch.bincount(labels[epoch_order(labels, "balanced")], minlength=4)
    assert drawn.sum() == 10_000
    assert (drawn > 2300).all() and (drawn < 2700).all()
    plain = epoch_order(labels, "plain")
    assert torch.equal(plain.sort().values, torch.arange(10_000))  # every beat once


def test_augmentation_keeps_the_shape_and_can_be_turned_off() -> None:
    beat, nearby = torch.randn(5, 90), torch.randn(5, 90)
    off = dataclasses.replace(SETTINGS.cnn, noise=0.0, wander=0.0, scale=0.0, shift=0)
    for got, given in zip(augment(beat, nearby, off), (beat, nearby), strict=True):
        assert torch.allclose(got, given)
    changed, _ = augment(beat, nearby, SETTINGS.cnn)
    assert changed.shape == beat.shape and not torch.allclose(changed, beat)


def test_unknown_method_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown"):
        fit(random_beats(8), SETTINGS.cnn, "focal", 0, True, CPU)


def test_halfway_balancing_sits_between_plain_and_balanced() -> None:
    torch.manual_seed(0)
    labels = torch.tensor([0] * 9000 + [1] * 1000)
    drawn = torch.bincount(labels[epoch_order(labels, "sqrt_balanced")], minlength=4)
    # Square roots are 94.9 and 31.6, so class 0 should be three quarters of the draws.
    assert 7200 < drawn[0] < 7800 and drawn.sum() == 10_000
