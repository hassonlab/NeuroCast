"""Tests of the Universal Brain Model wrapper and preprocessor with a stand-in encoder.

The real encoder needs the ``universal_brain`` package (Python >= 3.12) and its weights,
so these tests check only the benchmark-side logic: scaling, positions, types, pooling.
"""

import numpy as np
import pytest
import torch

from models.universal_brain import integration
from models.universal_brain.integration import (
    DEFAULT_POSITION_FACTOR,
    UniversalBrainFeatureExtractor,
)
from models.universal_brain.preprocessing import universal_brain_robust_scale


class RecordingEncoder(torch.nn.Module):
    """Return two tokens of width 3 per channel and record the keyword inputs."""

    def forward(self, x, channel_positions, channel_types=None):
        self.channel_positions = channel_positions
        self.channel_types = channel_types
        per_channel = x.mean(dim=-1, keepdim=True).expand(-1, -1, 6)
        return per_channel.reshape(x.shape[0], x.shape[1] * 2, 3)


def test_robust_scale_gives_unit_iqr_and_clips():
    rng = np.random.default_rng(0)
    data = rng.normal(5.0, 3.0, size=(40, 3, 100)).astype(np.float32)
    data[:, 1, :] *= 1000.0
    data[0, 2, 0] = 1e9

    scaled = universal_brain_robust_scale(data, {"clamp": 20.0})

    assert scaled.shape == data.shape and scaled.dtype == np.float32
    for channel in range(3):
        q25, median, q75 = np.percentile(scaled[:, channel, :], [25, 50, 75])
        assert abs(median) < 1e-3
        assert q75 - q25 == pytest.approx(1.0, abs=1e-3)
    assert scaled.max() == pytest.approx(20.0)


def test_robust_scale_keeps_constant_channel_finite():
    data = np.zeros((4, 2, 10), dtype=np.float32)
    assert np.isfinite(universal_brain_robust_scale(data, None)).all()


def test_positions_are_scaled_from_mm_and_unknown_becomes_zero():
    encoder = RecordingEncoder()
    model = UniversalBrainFeatureExtractor(encoder, channel_type_index=2)
    x = torch.randn(2, 3, 500)
    xyz = torch.tensor([[10.0, -20.0, 30.0], [0.0, 0.0, 0.0], [float("nan")] * 3])
    xyz = xyz.unsqueeze(0).expand(2, -1, -1)

    model.encode_features(x, xyz_id=xyz)

    expected = torch.tensor([10.0, -20.0, 30.0]) * 1e-3 * DEFAULT_POSITION_FACTOR
    assert torch.allclose(encoder.channel_positions[0, 0], expected)
    assert torch.equal(encoder.channel_positions[0, 2], torch.zeros(3))
    assert encoder.channel_types.shape == (2, 3, 1)
    assert (encoder.channel_types == 2).all()


def test_unknown_channel_type_passes_none():
    encoder = RecordingEncoder()
    model = UniversalBrainFeatureExtractor(encoder, channel_type_index=None)
    model.encode_features(torch.randn(1, 2, 500), xyz_id=torch.zeros(1, 2, 3))
    assert encoder.channel_types is None


@pytest.mark.parametrize("pooling, width", [("flatten", 4 * 2 * 3), ("mean", 3)])
def test_pooling_shapes(pooling, width):
    model = UniversalBrainFeatureExtractor(RecordingEncoder(), pooling=pooling)
    features = model.encode_features(torch.randn(5, 4, 500), xyz_id=torch.zeros(5, 4, 3))
    assert features.shape == (5, width)


def test_missing_coordinates_and_bad_options_raise():
    model = UniversalBrainFeatureExtractor(RecordingEncoder())
    with pytest.raises(ValueError, match="xyz_id"):
        model.encode_features(torch.randn(1, 2, 500))
    with pytest.raises(ValueError, match="does not match"):
        model.encode_features(torch.randn(1, 2, 500), xyz_id=torch.zeros(1, 3, 3))
    with pytest.raises(ValueError, match="pooling"):
        UniversalBrainFeatureExtractor(RecordingEncoder(), pooling="max")
    with pytest.raises(ValueError, match="coordinate_unit"):
        UniversalBrainFeatureExtractor(RecordingEncoder(), coordinate_unit="inch")


def test_size_name_resolves_to_local_release_when_present(tmp_path, monkeypatch):
    monkeypatch.setattr(integration, "LOCAL_RELEASE_DIR", str(tmp_path))
    assert integration._resolve_model("base") == "base"
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "config.json").write_text("{}")
    assert integration._resolve_model("base") == str(tmp_path / "base")
    assert integration._resolve_model("/some/other/path") == "/some/other/path"


def test_repo_datasets_package_is_hidden_then_restored():
    import sys

    import datasets as ours

    with integration._third_party_datasets_importable():
        assert "datasets" not in sys.modules
        assert not any(integration._is_repo_path(entry) for entry in sys.path)
    assert sys.modules["datasets"] is ours
    assert any(integration._is_repo_path(entry) for entry in sys.path)
