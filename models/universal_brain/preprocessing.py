"""Per-channel robust scaling and clipping, as the Universal Brain Model iEEG tokenizer does."""

import numpy as np

from core import registry


def _robust_center_and_scale(channel_values):
    """Return (median, interquartile range) of one channel; the range is 1 when it is 0."""
    q25, median, q75 = np.percentile(channel_values, [25.0, 50.0, 75.0])
    iqr = q75 - q25
    return median, (iqr if iqr > 0 else 1.0)


@registry.register_data_preprocessor("universal_brain_robust_scale")
def universal_brain_robust_scale(data, preprocessor_params):
    """Scale each channel to (x - median) / IQR and clip to +-clamp.

    The pretraining pipeline fits a RobustScaler on each channel of a whole recording
    and clips at +-20. Here the statistics come from all windows passed in one call
    (one lag, or one chunk when chunked preprocessing is on), because the benchmark
    hands preprocessors windows and not the recording.

    Args:
        data: [num_windows, num_channels, num_samples].
        preprocessor_params: ``clamp`` (default 20.0).

    Returns:
        float32 array with the same shape as ``data``.
    """
    clamp = float((preprocessor_params or {}).get("clamp", 20.0))
    scaled = np.empty(data.shape, dtype=np.float32)
    for channel in range(data.shape[1]):
        values = data[:, channel, :]
        median, iqr = _robust_center_and_scale(values)
        scaled[:, channel, :] = (values - median) / iqr
    np.nan_to_num(scaled, copy=False, nan=0.0, posinf=clamp, neginf=-clamp)
    np.clip(scaled, -clamp, clamp, out=scaled)
    return scaled
