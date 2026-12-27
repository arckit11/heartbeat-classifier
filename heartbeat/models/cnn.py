"""M2 and M3: a small 1D convolutional network over one beat.

M2 sees only the beat's shape. M3 (use_context=True) also sees how the beat differs from the
beats around it, and its timing.
"""

import torch
from torch import Tensor, nn

from heartbeat.data.labels import CLASS_NAMES
from heartbeat.models.features import TIMING_NAMES


class ResidualBlock(nn.Module):
    """Two convolutions, with the input added back on. Halves the length."""

    def __init__(self, inputs: int, outputs: int, dropout: float) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(inputs, outputs, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(outputs),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(outputs, outputs, 7, padding=3, bias=False),
            nn.BatchNorm1d(outputs),
        )
        self.skip = nn.Sequential(
            nn.Conv1d(inputs, outputs, 1, stride=2, bias=False),
            nn.BatchNorm1d(outputs),
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.relu(self.body(x) + self.skip(x))


class BeatNet(nn.Module):
    timing_mean: Tensor
    timing_std: Tensor

    def __init__(self, use_context: bool, dropout: float) -> None:
        super().__init__()
        self.use_context = use_context
        self.shape = nn.Sequential(
            nn.Conv1d(2 if use_context else 1, 32, 15, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            ResidualBlock(32, 32, dropout),
            ResidualBlock(32, 64, dropout),
            ResidualBlock(64, 128, dropout),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        joined = 128
        if use_context:
            # Set from the training beats, and saved with the model.
            self.register_buffer("timing_mean", torch.zeros(len(TIMING_NAMES)))
            self.register_buffer("timing_std", torch.ones(len(TIMING_NAMES)))
            self.timing = nn.Sequential(nn.Linear(len(TIMING_NAMES), 32), nn.ReLU())
            joined += 32
        self.head = nn.Sequential(
            nn.Linear(joined, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, len(CLASS_NAMES))
        )

    def forward(self, beat: Tensor, nearby: Tensor, timing: Tensor) -> Tensor:
        """beat and nearby are (beats, samples), timing is (beats, 8). Returns class scores."""
        if not self.use_context:
            shape_only: Tensor = self.head(self.shape(beat[:, None, :]))
            return shape_only
        channels = torch.stack([beat, beat - nearby], dim=1)
        timing = (timing - self.timing_mean) / self.timing_std
        scores: Tensor = self.head(torch.cat([self.shape(channels), self.timing(timing)], dim=1))
        return scores
