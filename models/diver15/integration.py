"""Integration of the DIVER-1.5 paper model (BTB-64) as a frozen feature extractor.

The model is loaded with its standalone inference package (``puppet``), which is not
part of this repository. The package and the weights are read from a release folder:

    <release_dir>/puppet/                    the inference package
    <release_dir>/weights/<name>.pt + .yaml  one exported checkpoint and its config

The package is imported only when the model is built.
"""

import os
import sys

import torch
import torch.nn as nn

from core import registry

LOCAL_RELEASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "release")
RELEASE_DIR_ENV = "DIVER15_RELEASE_DIR"
DEFAULT_WEIGHTS = "puppet_BTB64_s42"
TAPS = ("n_plus_org", "org", "n_token")


def _release_dir(model_params):
    """Release folder from the config, else the environment, else models/diver15/release."""
    return os.path.abspath(
        model_params.get("release_dir")
        or os.environ.get(RELEASE_DIR_ENV)
        or LOCAL_RELEASE_DIR
    )


def _weight_paths(release_dir, weights):
    """Return (.pt, .yaml) for a checkpoint name in <release_dir>/weights or a .pt path."""
    stem = weights[:-3] if weights.endswith(".pt") else weights
    if not os.path.isabs(stem):
        stem = os.path.join(release_dir, "weights", stem)
    paths = (stem + ".pt", stem + ".yaml")
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"DIVER-1.5 release file not found: {path}")
    return paths


def _import_package(release_dir):
    """Import the ``puppet`` inference package from the release folder."""
    if not os.path.isfile(os.path.join(release_dir, "puppet", "__init__.py")):
        raise FileNotFoundError(f"No puppet/ package in {release_dir}")
    if release_dir not in sys.path:
        sys.path.append(release_dir)
    import puppet

    return puppet


class Diver15FeatureExtractor(nn.Module):
    """Wrap a DIVER-1.5 model behind ``encode_features(x)``.

    Input ``x`` is [batch, channels, samples] in microvolts at 500 Hz; ``samples`` must
    be a multiple of ``patch_len`` (50 samples = 0.1 s). The model needs no electrode
    coordinates. Output is [batch, features], channel-major, with the tokens of the
    chosen ``tap`` flattened ("n_plus_org": 1 summary + 1 per patch, for each channel).
    """

    def __init__(self, model, input_scale=200.0, patch_len=50, read_depth=1, tap="n_plus_org"):
        super().__init__()
        if tap not in TAPS:
            raise ValueError(f"tap must be one of {TAPS}, got {tap!r}")
        self.model = model
        self.input_scale = float(input_scale)
        self.patch_len = int(patch_len)
        self.read_depth = read_depth
        self.tap = tap

    @torch.no_grad()
    def encode_features(self, x, **_kwargs):
        """Return [batch, channels * tokens * width] for windows in microvolts."""
        if x.ndim != 3:
            raise ValueError(f"expected [batch, channels, samples], got {tuple(x.shape)}")
        if x.shape[-1] % self.patch_len:
            raise ValueError(
                f"{x.shape[-1]} samples is not a multiple of the {self.patch_len}-sample patch"
            )
        out = self.model(x.float() / self.input_scale, read_depth=self.read_depth)
        if self.tap == "n_plus_org":
            tokens = torch.cat([out["n"], out["org"]], dim=2)
        else:
            tokens = out["org"] if self.tap == "org" else out["n"]
        return tokens.reshape(tokens.shape[0], -1)

    def forward(self, x, **kwargs):
        return self.encode_features(x, **kwargs)


@registry.register_model_constructor("diver15_encoder")
def create_diver15_encoder(model_params):
    """Build the frozen DIVER-1.5 encoder from a release folder.

    Expected model_params:
        - weights: checkpoint name in <release_dir>/weights (default
          "puppet_BTB64_s42") or the path of a .pt file with its .yaml next to it.
        - release_dir: folder with puppet/ and weights/. Default: $DIVER15_RELEASE_DIR,
          else models/diver15/release.
        - read_depth: encoder blocks to run (default 1, the published read-out).
        - tap: "n_plus_org" (default, published), "org" or "n_token".
    """
    release_dir = _release_dir(model_params)
    puppet = _import_package(release_dir)
    weights, config = _weight_paths(release_dir, model_params.get("weights", DEFAULT_WEIGHTS))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = puppet.load_model(weights, config, device=device)
    return Diver15FeatureExtractor(
        model,
        input_scale=puppet.INPUT_SCALE,
        patch_len=puppet.PATCH_LEN,
        read_depth=model_params.get("read_depth", puppet.READ_DEPTH),
        tap=model_params.get("tap", puppet.FEATURE_TAP),
    ).to(device)
