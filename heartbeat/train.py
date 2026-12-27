"""Train the CNN. A plain PyTorch loop."""

import os
from collections.abc import Callable
from dataclasses import dataclass

# Needed before the GPU starts, so that the same seed gives the same result.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from heartbeat.data.labels import CLASS_NAMES
from heartbeat.models.cnn import BeatNet
from heartbeat.models.features import BeatSet
from heartbeat.settings import CnnSettings

# Three ways to treat rare classes, compared in E3.
METHODS = ("plain", "class_weights", "balanced")
# Round two adds a gentler sampling, halfway between plain and balanced.
ALL_METHODS = (*METHODS, "sqrt_balanced")


@dataclass(frozen=True)
class Tensors:
    beat: Tensor
    nearby: Tensor
    timing: Tensor
    labels: Tensor


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensors(beats: BeatSet, device: torch.device) -> Tensors:
    return Tensors(
        beat=torch.from_numpy(beats.shape).to(device),
        nearby=torch.from_numpy(beats.nearby).to(device),
        timing=torch.from_numpy(beats.timing).to(device),
        labels=torch.from_numpy(beats.labels).to(device),
    )


def augment(beat: Tensor, nearby: Tensor, settings: CnnSettings) -> tuple[Tensor, Tensor]:
    """Make each training beat a little different every time it is seen."""
    n, length = beat.shape
    device = beat.device

    def uniform(low: float, high: float) -> Tensor:
        return torch.empty(n, 1, device=device).uniform_(low, high)

    # A slow wave and noise, on the beat only: the nearby average has them averaged away.
    seconds = torch.arange(length, device=device) / 128
    wave = torch.sin(2 * torch.pi * uniform(0.05, 0.5) * seconds + uniform(0, 2 * torch.pi))
    beat = beat + uniform(0, settings.wander) * wave
    beat = beat + uniform(0, settings.noise) * torch.randn_like(beat)

    # Height and position, the same for both, as if the whole recording differed.
    factor = uniform(1 - settings.scale, 1 + settings.scale)
    shift = torch.randint(-settings.shift, settings.shift + 1, (n, 1), device=device)
    index = (torch.arange(length, device=device) + shift).clamp(0, length - 1)
    return (beat * factor).gather(1, index), (nearby * factor).gather(1, index)


def class_weights(labels: Tensor) -> Tensor:
    """Square root of the inverse frequency: rare classes count more, but not fully more."""
    counts = torch.bincount(labels, minlength=len(CLASS_NAMES)).float()
    weights = torch.sqrt(len(labels) / counts.clamp(min=1))
    return torch.where(counts > 0, weights, torch.zeros_like(weights))


def epoch_order(labels: Tensor, method: str) -> Tensor:
    """Which beats, in what order.

    "balanced" draws every class equally often, with repeats. "sqrt_balanced" draws a class in
    proportion to the square root of its size, so rare beats repeat less.
    """
    if method not in ("balanced", "sqrt_balanced"):
        return torch.randperm(len(labels), device=labels.device)
    counts = torch.bincount(labels, minlength=len(CLASS_NAMES)).float()
    chance = 1 / counts[labels] if method == "balanced" else 1 / counts[labels].sqrt()
    return torch.multinomial(chance, len(labels), replacement=True)


def fit(
    beats: BeatSet,
    settings: CnnSettings,
    method: str,
    seed: int,
    use_context: bool,
    device: torch.device,
    augmented: bool = True,
    epochs: int | None = None,
    after_epoch: Callable[[int, BeatNet], None] | None = None,
) -> BeatNet:
    """Train on every beat given.

    The learning rate falls along a cosine over settings.epochs. Passing a smaller `epochs`
    stops early on that same curve, which is how the final models repeat a cross-validation run.
    """
    if method not in ALL_METHODS:
        raise ValueError(f"unknown method: {method}")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    data = to_tensors(beats, device)
    model = BeatNet(use_context, settings.dropout).to(device)
    if use_context:
        model.timing_mean.copy_(data.timing.mean(dim=0))
        model.timing_std.copy_(data.timing.std(dim=0).clamp(min=1e-6))

    weights = class_weights(data.labels) if method == "class_weights" else None
    loss_function = nn.CrossEntropyLoss(weight=weights)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    steps = -(-len(beats) // settings.batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, settings.epochs * steps)
    mixed = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=mixed)

    for epoch in range(1, (epochs or settings.epochs) + 1):
        model.train()
        for batch in torch.split(epoch_order(data.labels, method), settings.batch_size):
            beat, nearby = data.beat[batch], data.nearby[batch]
            if augmented:
                beat, nearby = augment(beat, nearby, settings)
            with torch.autocast(device.type, enabled=mixed):
                loss = loss_function(model(beat, nearby, data.timing[batch]), data.labels[batch])
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
        if after_epoch is not None:
            after_epoch(epoch, model)
    return model


@torch.no_grad()
def probabilities(model: BeatNet, beats: BeatSet, device: torch.device) -> NDArray[np.float32]:
    """The model's probability for each class, one row per beat."""
    model.eval()
    data = to_tensors(beats, device)
    scores = [
        model(data.beat[at], data.nearby[at], data.timing[at]).softmax(dim=1)
        for at in torch.split(torch.arange(len(beats), device=device), 4096)
    ]
    result: NDArray[np.float32] = torch.cat(scores).cpu().numpy()
    return result


@torch.no_grad()
def predict(model: BeatNet, beats: BeatSet, device: torch.device) -> NDArray[np.int64]:
    model.eval()
    data = to_tensors(beats, device)
    scores = [
        model(data.beat[at], data.nearby[at], data.timing[at])
        for at in torch.split(torch.arange(len(beats), device=device), 4096)
    ]
    predicted: NDArray[np.int64] = torch.cat(scores).argmax(dim=1).cpu().numpy()
    return predicted
