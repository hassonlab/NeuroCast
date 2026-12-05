import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from utils.dataset import InMemoryLagData, PreprocessedChunkStore
from utils.decoding_utils import InputStandardizer, _fold_input_normalization_stats


def _data(n=30, channels=4, time=5, seed=0):
    rng = np.random.default_rng(seed)
    scales = np.array([1e-6, 1e-3, 1.0, 50.0], dtype=np.float32)[:channels]
    offsets = np.array([2e-6, -1.0, 3.0, 100.0], dtype=np.float32)[:channels]
    X = rng.normal(size=(n, channels, time)).astype(np.float32)
    X = X * scales[None, :, None] + offsets[None, :, None]
    return X, rng.normal(size=n).astype(np.float32)


def _in_memory(X, y):
    return InMemoryLagData(
        neural_data=torch.as_tensor(X),
        targets=torch.as_tensor(y),
        data_df=pd.DataFrame({"start": np.arange(len(y), dtype=float)}),
        subject_channel_counts=[X.shape[1]],
    )


def test_stats_use_training_rows_only_and_standardize_each_channel():
    X, y = _data()
    tr_idx = np.arange(0, 20)
    mean, std = _fold_input_normalization_stats(_in_memory(X, y), tr_idx, fold=1)

    assert mean.shape == (1, X.shape[1], 1)
    train = X[tr_idx]
    np.testing.assert_allclose(mean.ravel(), train.mean(axis=(0, 2)), rtol=1e-5, atol=1e-12)
    np.testing.assert_allclose(std.ravel(), train.std(axis=(0, 2)), rtol=1e-4)

    z = (torch.as_tensor(train) - mean) / std
    np.testing.assert_allclose(z.mean(dim=(0, 2)), 0, atol=1e-4)
    np.testing.assert_allclose(z.std(dim=(0, 2), unbiased=False), 1, atol=1e-4)


def test_chunk_store_matches_in_memory(tmp_path):
    X, y = _data(seed=1)
    tr_idx = np.arange(5, 25)
    order = np.random.default_rng(2).permutation(len(y))
    paths, positions = [], []
    for k, rows in enumerate(np.array_split(order, 3)):
        path = tmp_path / f"chunk{k}.npz"
        np.savez(path, data=X[rows], targets=y[rows], row_positions=rows)
        paths.append(path)
        positions.append(rows)
    store = PreprocessedChunkStore(
        chunk_paths=paths,
        chunk_row_positions=positions,
        data_df=pd.DataFrame({"start": np.arange(len(y), dtype=float)}),
        targets=torch.as_tensor(y),
        subject_channel_counts=[X.shape[1]],
    )
    chunked = _fold_input_normalization_stats(store, tr_idx, fold=2)
    in_memory = _fold_input_normalization_stats(_in_memory(X, y), tr_idx, fold=2)
    for a, b in zip(chunked, in_memory):
        torch.testing.assert_close(a, b)


def test_standardizer_passes_normalized_input_and_extra_inputs():
    seen = {}

    class Probe(nn.Module):
        def forward(self, x, **kwargs):
            seen["x"], seen["kwargs"] = x, kwargs
            return x.sum(dim=(1, 2))

    mean = torch.tensor([1.0, -2.0]).reshape(1, 2, 1)
    std = torch.tensor([2.0, 0.5]).reshape(1, 2, 1)
    wrapped = InputStandardizer(Probe(), mean, std)
    x = torch.tensor([[[3.0, 1.0], [-2.0, -1.5]]])
    wrapped(x, extra=7)

    torch.testing.assert_close(seen["x"], torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]))
    assert seen["kwargs"] == {"extra": 7}
    assert set(wrapped.state_dict()) >= {"input_mean", "input_std"}
