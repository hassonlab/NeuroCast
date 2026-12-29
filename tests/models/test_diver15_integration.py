"""Tests for the DIVER-1.5 integration, with a stand-in model (no release needed)."""

import pytest
import torch

from models.diver15 import integration


class RecordingModel(torch.nn.Module):
    """Stand-in: returns a summary token and one token per 50-sample patch."""

    width = 4

    def forward(self, x, read_depth=None):
        self.seen, self.read_depth = x, read_depth
        batch, channels, samples = x.shape
        org = x.reshape(batch, channels, samples // 50, 50).mean(-1, keepdim=True)
        org = org.expand(-1, -1, -1, self.width)
        return {"n": org.mean(dim=2, keepdim=True), "org": org}


def test_encode_features_scales_input_and_flattens_tokens():
    model = RecordingModel()
    extractor = integration.Diver15FeatureExtractor(model, input_scale=200.0)
    x = torch.full((2, 3, 500), 400.0)
    features = extractor.encode_features(x, xyz_id=None)
    assert torch.allclose(model.seen, torch.full((2, 3, 500), 2.0))
    assert model.read_depth == 1
    assert features.shape == (2, 3 * (10 + 1) * 4)


@pytest.mark.parametrize("tap,tokens", [("org", 10), ("n_token", 1)])
def test_tap_selects_tokens(tap, tokens):
    extractor = integration.Diver15FeatureExtractor(RecordingModel(), tap=tap)
    assert extractor.encode_features(torch.zeros(1, 2, 500)).shape == (1, 2 * tokens * 4)


class ContextModel(RecordingModel):
    """Stand-in whose tokens also depend on the next channel and the next patch."""

    def forward(self, x, read_depth=None):
        out = super().forward(x, read_depth)
        org = out["org"]
        org = org + 10 * org.roll(-1, dims=1) + 100 * org.roll(-1, dims=2)
        return {"n": org.mean(dim=2, keepdim=True), "org": org}


@pytest.mark.parametrize("shuffle", ["time_patch", "channel"])
def test_input_shuffle_keeps_feature_layout_when_model_ignores_context(shuffle):
    """The tokens go back to the original order, so a context-free model is unchanged."""
    x = torch.randn(3, 5, 500)
    plain = integration.Diver15FeatureExtractor(RecordingModel(), tap="org")
    shuffled_model = RecordingModel()
    shuffled = integration.Diver15FeatureExtractor(shuffled_model, tap="org", input_shuffle=shuffle)
    assert torch.allclose(shuffled.encode_features(x), plain.encode_features(x), atol=1e-6)
    assert not torch.allclose(shuffled_model.seen, x / 200.0)


@pytest.mark.parametrize("shuffle", ["time_patch", "channel"])
def test_input_shuffle_changes_features_when_model_uses_context(shuffle):
    x = torch.randn(3, 5, 500)
    plain = integration.Diver15FeatureExtractor(ContextModel())
    shuffled = integration.Diver15FeatureExtractor(ContextModel(), input_shuffle=shuffle)
    assert not torch.allclose(shuffled.encode_features(x), plain.encode_features(x), atol=1e-4)


def test_input_shuffle_is_seeded_and_leaves_global_random_state():
    x = torch.randn(4, 5, 500)
    first = integration.Diver15FeatureExtractor(ContextModel(), input_shuffle="channel", shuffle_seed=3)
    second = integration.Diver15FeatureExtractor(ContextModel(), input_shuffle="channel", shuffle_seed=3)
    torch.manual_seed(0)
    expected = torch.rand(1)
    torch.manual_seed(0)
    features = first.encode_features(x)
    assert torch.equal(torch.rand(1), expected)
    assert torch.equal(features, second.encode_features(x))


def test_rejects_bad_tap_shape_and_length():
    with pytest.raises(ValueError):
        integration.Diver15FeatureExtractor(RecordingModel(), tap="mean")
    with pytest.raises(ValueError):
        integration.Diver15FeatureExtractor(RecordingModel(), input_shuffle="sample")
    extractor = integration.Diver15FeatureExtractor(RecordingModel())
    with pytest.raises(ValueError):
        extractor.encode_features(torch.zeros(2, 480))
    with pytest.raises(ValueError):
        extractor.encode_features(torch.zeros(1, 2, 480))


def test_weight_paths_resolve_names_and_report_missing_files(tmp_path):
    (tmp_path / "weights").mkdir()
    for suffix in (".pt", ".yaml"):
        (tmp_path / "weights" / f"m{suffix}").write_text("")
    expected = (str(tmp_path / "weights" / "m.pt"), str(tmp_path / "weights" / "m.yaml"))
    assert integration._weight_paths(str(tmp_path), "m") == expected
    assert integration._weight_paths(str(tmp_path), expected[0]) == expected
    with pytest.raises(FileNotFoundError):
        integration._weight_paths(str(tmp_path), "absent")


def test_release_dir_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv(integration.RELEASE_DIR_ENV, str(tmp_path / "env"))
    assert integration._release_dir({}) == str(tmp_path / "env")
    assert integration._release_dir({"release_dir": str(tmp_path / "cfg")}) == str(tmp_path / "cfg")
    monkeypatch.delenv(integration.RELEASE_DIR_ENV)
    assert integration._release_dir({}) == integration.LOCAL_RELEASE_DIR
