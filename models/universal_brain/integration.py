"""Integration of the Universal Brain Model iEEG encoder as a frozen feature extractor.

The ``universal_brain`` package needs Python >= 3.12, so it is imported only when the
model is built. Other environments can still import this module.
"""

import contextlib
import os
import sys

import torch
import torch.nn as nn

from core import registry

# Fallback for the factor that maps positions in metres to about [-1, 1]. The value
# normally comes from the checkpoint config (tokenizers.ieeg ... position_extractor.factor).
DEFAULT_POSITION_FACTOR = 4.348
METRES_PER_UNIT = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}
POOLING_MODES = ("flatten", "mean")
LOCAL_RELEASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained_model")


def _resolve_model(model):
    """Prefer a local copy of a released size (pretrained_model/<size>/) over the Hub.

    Compute nodes often have no network, so a size name maps to the local release
    folder when that folder exists. Paths and absent sizes pass through unchanged.
    """
    local = os.path.join(LOCAL_RELEASE_DIR, str(model))
    if os.path.isfile(os.path.join(local, "config.json")):
        return local
    return model


def _position_factor(encoder):
    """Read the position factor of the iEEG tokenizer from the loaded encoder."""
    try:
        space = encoder.model.config.tokenizers[encoder.modality].patchifiers["space"]
        return float(space.position_extractor.factor)
    except (AttributeError, KeyError, TypeError):
        return DEFAULT_POSITION_FACTOR


def _channel_type_index(channel_type):
    """Index of an MNE channel type ("ecog", "seeg", "dbs") in the model's type table."""
    import neuralset as ns

    channel_types = ns.extractors.ChannelType.CH_TYPES
    if channel_type not in channel_types:
        raise ValueError(
            f"channel_type must be one of {channel_types}, got {channel_type!r}"
        )
    return channel_types.index(channel_type)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHADOWED_PACKAGE = "datasets"


def _is_repo_path(entry):
    """True when a sys.path entry is this repository's root (or the cwd alias for it)."""
    return os.path.abspath(entry or os.getcwd()) == REPO_ROOT


@contextlib.contextmanager
def _third_party_datasets_importable():
    """Let ``import datasets`` reach the Hugging Face package while the model is built.

    This repository has a top-level ``datasets`` package. The encoder's transformer
    (torchtitan) imports Hugging Face ``datasets`` at import time and gets ours
    instead. Inside this block our package and the repository root are hidden; both
    are restored on exit, so the benchmark keeps its own ``datasets`` afterwards.
    """
    is_ours = lambda name: name == SHADOWED_PACKAGE or name.startswith(  # noqa: E731
        SHADOWED_PACKAGE + "."
    )
    ours = {name: mod for name, mod in sys.modules.items() if is_ours(name)}
    saved_path = list(sys.path)
    for name in ours:
        del sys.modules[name]
    sys.path[:] = [entry for entry in sys.path if not _is_repo_path(entry)]
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for name in [name for name in sys.modules if is_ours(name)]:
            del sys.modules[name]
        sys.modules.update(ours)


class UniversalBrainFeatureExtractor(nn.Module):
    """Wrap a Universal Brain Model encoder behind ``encode_features(x, xyz_id=...)``.

    Input ``x`` is [batch, channels, samples] at 500 Hz, already robust-scaled per
    channel (``universal_brain_robust_scale``). ``xyz_id`` is [batch, channels, 3] MNI
    coordinates. The encoder returns one token per channel and 0.5-s patch.
    """

    def __init__(
        self,
        encoder,
        channel_type_index=None,
        position_factor=DEFAULT_POSITION_FACTOR,
        coordinate_unit="mm",
        pooling="flatten",
    ):
        super().__init__()
        if pooling not in POOLING_MODES:
            raise ValueError(f"pooling must be one of {POOLING_MODES}, got {pooling!r}")
        if coordinate_unit not in METRES_PER_UNIT:
            raise ValueError(
                f"coordinate_unit must be one of {tuple(METRES_PER_UNIT)}, "
                f"got {coordinate_unit!r}"
            )
        self.encoder = encoder
        self.channel_type_index = channel_type_index
        self.position_scale = METRES_PER_UNIT[coordinate_unit] * position_factor
        self.pooling = pooling

    def _channel_positions(self, xyz_id, x):
        """Convert MNI coordinates to the encoder's scale; unknown positions become 0."""
        positions = torch.as_tensor(xyz_id, dtype=torch.float32, device=x.device)
        if positions.ndim == 2:
            positions = positions.unsqueeze(0).expand(x.shape[0], -1, -1)
        if positions.shape[:2] != x.shape[:2]:
            raise ValueError(
                f"xyz_id {tuple(positions.shape)} does not match x {tuple(x.shape)}"
            )
        return torch.nan_to_num(positions * self.position_scale, nan=0.0)

    def _channel_types(self, x):
        """One type index per channel, or None when the type is not configured."""
        if self.channel_type_index is None:
            return None
        return torch.full(
            (x.shape[0], x.shape[1], 1),
            float(self.channel_type_index),
            device=x.device,
        )

    def encode_features(self, x, xyz_id=None, **_kwargs):
        """Return [batch, features]: all tokens flattened, or their mean."""
        if xyz_id is None:
            raise ValueError(
                "Universal Brain Model needs MNI coordinates (xyz_id) for each channel."
            )
        tokens = self.encoder(
            x,
            channel_positions=self._channel_positions(xyz_id, x),
            channel_types=self._channel_types(x),
        )  # [batch, channels * time_patches, width]
        if self.pooling == "mean":
            return tokens.mean(dim=1)
        return tokens.flatten(1)

    def forward(self, x, **kwargs):
        return self.encode_features(x, **kwargs)


@registry.register_model_constructor(
    "universal_brain_encoder", required_data_getter="diver_data_info"
)
def create_universal_brain_encoder(model_params):
    """Build the frozen iEEG encoder of a Universal Brain Model checkpoint.

    Expected model_params:
        - model: released size ("xtiny", "tiny", "small", "base") or the path of a
          local release folder (config.json + model.safetensors). Default "base".
          A size with a local copy in pretrained_model/<size>/ loads from that copy.
        - revision: Hugging Face revision for a released size (optional).
        - channel_type: "ecog", "seeg" or "dbs"; null leaves the type unknown.
        - coordinate_unit: unit of xyz_id, "mm" (default), "cm" or "m".
        - pooling: "flatten" (default) or "mean" over all tokens.

    MNI coordinates come from the ``diver_data_info`` data getter (column ``xyz_id``).
    """
    with _third_party_datasets_importable():
        from universal_brain import load_encoder

        encoder = load_encoder(
            _resolve_model(model_params.get("model", "base")),
            device="ieeg",
            revision=model_params.get("revision"),
            progress=False,
        )
    channel_type = model_params.get("channel_type")
    extractor = UniversalBrainFeatureExtractor(
        encoder,
        channel_type_index=(
            None if channel_type is None else _channel_type_index(channel_type)
        ),
        position_factor=_position_factor(encoder),
        coordinate_unit=model_params.get("coordinate_unit", "mm"),
        pooling=model_params.get("pooling", "flatten"),
    )
    return extractor.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
