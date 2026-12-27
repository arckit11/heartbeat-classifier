import pytest
import torch

from heartbeat.models.cnn import BeatNet


@pytest.mark.parametrize("use_context", [False, True])
def test_four_scores_per_beat_and_under_a_million_parameters(use_context: bool) -> None:
    model = BeatNet(use_context, dropout=0.2)
    scores = model(torch.zeros(3, 90), torch.zeros(3, 90), torch.zeros(3, 8))
    assert scores.shape == (3, 4)
    assert sum(p.numel() for p in model.parameters()) < 1_000_000


def test_only_m3_looks_at_nearby_beats_and_timing() -> None:
    torch.manual_seed(0)
    beat, nearby, timing = torch.randn(3, 90), torch.randn(3, 90), torch.randn(3, 8)
    for use_context in (False, True):
        model = BeatNet(use_context, dropout=0.2).eval()
        base = model(beat, nearby, timing)
        assert torch.equal(base, model(beat, nearby + 1, timing)) is not use_context
        assert torch.equal(base, model(beat, nearby, timing + 1)) is not use_context
