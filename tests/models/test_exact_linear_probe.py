import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import LogisticRegression

import metrics  # noqa: F401 - registers losses and metrics
from core.config import DataParams, ModelSpec, TaskConfig, TrainingParams
from models.exact_linear_probe import (
    ExactLinearProbe,
    _fit_logistic,
    _fold_decompositions,
    create_exact_linear_probe,
)
from utils import decoding_utils
from utils.dataset import InMemoryLagData, PreprocessedChunkStore

DEVICE = torch.device("cpu")


def _lag_data(features, targets, block_rows=None):
    data = InMemoryLagData(
        neural_data=torch.as_tensor(features, dtype=torch.float32),
        targets=torch.as_tensor(targets),
        data_df=pd.DataFrame({"start": np.arange(len(targets), dtype=float)}),
        subject_channel_counts=[features.shape[1]],
    )
    if block_rows is not None:
        data.FEATURE_BLOCK_ROWS = block_rows
    return data


def _folds(n, n_folds=3):
    folds = []
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    for k in range(n_folds):
        test = np.arange(edges[k], edges[k + 1])
        rest = np.setdiff1d(np.arange(n), test)
        n_val = len(rest) // 4
        folds.append((rest[:-n_val], rest[-n_val:], test))
    return folds


def _training_params(loss, metric, smaller_is_better):
    return TrainingParams(
        losses=[loss],
        metrics=[] if metric == loss else [metric],
        early_stopping_metric=metric,
        smaller_is_better=smaller_is_better,
        batch_size=4,
    )


def _score_fn(training_params):
    all_fns = decoding_utils.setup_metrics_and_loss(training_params)

    def score(outputs, targets):
        result = decoding_utils.compute_all_metrics(outputs, targets, all_fns, {})
        result["loss"] = float(
            torch.as_tensor(
                decoding_utils.compute_loss(outputs, targets, training_params, all_fns)
            ).mean()
        )
        return result

    return score


def _splits(targets, fold):
    targets = torch.as_tensor(targets)
    return {name: targets[idx] for name, idx in zip(("train", "val", "test"), fold)}


def _standardize(features, train_idx):
    mean = features[train_idx].mean(0)
    std = features[train_idx].std(0)
    std[std == 0] = 1.0
    return (features - mean) / std


def _predict(probe, features):
    with torch.no_grad():
        return probe(torch.as_tensor(features, dtype=torch.float32)).double().numpy()


def test_ridge_matches_primal_fit_on_training_rows_only():
    rng = np.random.default_rng(0)
    n, p = 90, 200  # more features than rows, as with foundation features
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[:, 5] = 3.0  # constant column: std falls back to 1
    y = (X[:, :10].sum(1) + rng.normal(size=n)).astype(np.float32)
    folds = _folds(n)
    params = _training_params("mse", "mse", True)

    probe = ExactLinearProbe(output_dim=1)
    fit = probe.fit_exact(
        _lag_data(X, y, block_rows=17), folds, 1, _splits(y, folds[1]), params,
        _score_fn(params), DEVICE,
    )

    tr, _, te = folds[1]
    Z = _standardize(X.astype(np.float64), tr)
    lam = fit["regularization"]
    w = np.linalg.solve(Z[tr].T @ Z[tr] + lam * np.eye(p), Z[tr].T @ (y[tr] - y[tr].mean()))
    expected = Z[te] @ w + y[tr].mean()
    np.testing.assert_allclose(_predict(probe, X[te]), expected, rtol=1e-4, atol=1e-4)

    # The chosen penalty is the best validation score on the grid.
    val = [s["mse"] for s in fit["val_scores"]]
    assert fit["best_index"] == int(np.argmin(val))
    assert len(fit["regularizations"]) == 17


def test_binary_logistic_matches_feature_space_fit():
    rng = np.random.default_rng(1)
    n, p = 150, 12
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, 0] - X[:, 1] + 0.5 * rng.normal(size=n) > 0).astype(np.float32)
    folds = _folds(n)
    params = _training_params("bce_with_logits", "roc_auc", False)

    probe = ExactLinearProbe(output_dim=1)
    fit = probe.fit_exact(
        _lag_data(X, y), folds, 0, _splits(y, folds[0]), params, _score_fn(params), DEVICE
    )

    tr, _, te = folds[0]
    Z = _standardize(X.astype(np.float64), tr)
    ref = LogisticRegression(C=1.0 / (2 * fit["regularization"]), tol=1e-10, max_iter=10000)
    ref.fit(Z[tr], y[tr])
    np.testing.assert_allclose(
        _predict(probe, X[te]), ref.decision_function(Z[te]), rtol=1e-3, atol=1e-3
    )


def test_multiclass_logistic_matches_feature_space_fit():
    rng = np.random.default_rng(2)
    n, p = 180, 9
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = np.argmax(X[:, :3] + 0.5 * rng.normal(size=(n, 3)), axis=1)
    folds = _folds(n)
    params = _training_params("cross_entropy", "cross_entropy", True)

    probe = ExactLinearProbe(output_dim=3)
    fit = probe.fit_exact(
        _lag_data(X, y), folds, 2, _splits(y, folds[2]), params, _score_fn(params), DEVICE
    )

    tr, _, te = folds[2]
    Z = _standardize(X.astype(np.float64), tr)
    ref = LogisticRegression(C=1.0 / (2 * fit["regularization"]), tol=1e-10, max_iter=10000)
    ref.fit(Z[tr], y[tr])
    # Softmax logits are defined up to a per-row constant; compare centered logits.
    ours = _predict(probe, X[te])
    theirs = ref.decision_function(Z[te])
    np.testing.assert_allclose(
        ours - ours.mean(1, keepdims=True),
        theirs - theirs.mean(1, keepdims=True),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("lam", [1e-3, 1e3])
def test_logistic_solver_matches_sklearn_at_extreme_penalties(lam):
    """Weak penalties on separable data are the hard case for the solver."""
    rng = np.random.default_rng(5)
    n, r = 120, 200  # more coordinates than rows: training data is separable
    X = rng.normal(size=(n, r))
    y = (rng.random(n) > 0.5).astype(np.float64)
    # Build exact coordinates T = U diag(sqrt(e)) from the Gram matrix, as the probe does.
    eig, U = np.linalg.eigh(X @ X.T)
    U, eig = torch.as_tensor(U), torch.as_tensor(eig)
    T = U * eig.sqrt()

    beta, bias = _fit_logistic(
        T, eig, torch.as_tensor(y)[:, None], "binary", lam,
        torch.zeros(n, 1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64), 1000,
    )
    ref = LogisticRegression(C=1.0 / (2 * lam), tol=1e-12, max_iter=100000)
    ref.fit(T.numpy(), y)
    np.testing.assert_allclose(
        (T @ beta + bias).numpy().ravel(), ref.decision_function(T.numpy()),
        rtol=1e-4, atol=1e-4,
    )


def test_chunk_store_and_in_memory_give_the_same_decompositions(tmp_path):
    rng = np.random.default_rng(3)
    n, p = 40, 30
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = rng.normal(size=n).astype(np.float32)
    folds = _folds(n)

    # Chunks hold non-contiguous rows, as chunked preprocessing can produce.
    order = rng.permutation(n)
    paths, positions = [], []
    for k, rows in enumerate(np.array_split(order, 3)):
        path = tmp_path / f"chunk{k}.npz"
        np.savez(path, data=X[rows], targets=y[rows], row_positions=rows)
        paths.append(path)
        positions.append(rows)
    store = PreprocessedChunkStore(
        chunk_paths=paths,
        chunk_row_positions=positions,
        data_df=pd.DataFrame({"start": np.arange(n, dtype=float)}),
        targets=torch.as_tensor(y),
        subject_channel_counts=[p],
    )

    chunked = _fold_decompositions(store, folds, DEVICE)
    in_memory = _fold_decompositions(_lag_data(X, y), folds, DEVICE)
    for a, b in zip(chunked, in_memory):
        # Compare basis-independent quantities: K_tr = U diag(e) U^T and K_va,tr.
        for d in (a, b):
            d["K_train"] = d["U"] @ torch.diag(d["eig"]) @ d["U"].T
            d["K_val"] = d["KvaU"] @ d["U"].T
        for key in ("mean", "std", "eig", "K_train", "K_val"):
            torch.testing.assert_close(a[key], b[key], rtol=1e-9, atol=1e-9)

    # Cached on the lag data and cleared with it.
    assert _fold_decompositions(store, folds, DEVICE) is chunked
    store.cleanup()
    assert store.cache == {}


def test_constructor_requires_output_dim():
    with pytest.raises(ValueError, match="output_dim"):
        create_exact_linear_probe({})


def test_rejects_unsupported_losses():
    X = np.zeros((12, 3), dtype=np.float32)
    y = np.zeros(12, dtype=np.float32)
    params = _training_params("corr", "corr", False)
    with pytest.raises(ValueError, match="exact_linear_probe supports"):
        ExactLinearProbe(output_dim=1).fit_exact(
            _lag_data(X, y), _folds(12), 0, _splits(y, _folds(12)[0]), params,
            _score_fn(params), DEVICE,
        )


def test_train_decoding_model_uses_exact_fit(tmp_path):
    rng = np.random.default_rng(4)
    n, p = 60, 25
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, 0] + 0.1 * rng.normal(size=n)).astype(np.float32)
    params = _training_params("mse", "corr", False)
    params.n_folds = 3
    params.epochs = 1000  # ignored: no gradient training happens
    task_config = TaskConfig(task_name="smoke_task", data_params=DataParams())

    models, histories, cv_results, _ = decoding_utils.train_decoding_model(
        _lag_data(X, y),
        ModelSpec(constructor_name="exact_linear_probe", params={"output_dim": 1}),
        "smoke_task",
        task_config,
        lag=0,
        training_params=params,
        checkpoint_dir=str(tmp_path),
    )

    assert cv_results["num_epochs"] == [1, 1, 1]
    assert set(histories[0]) >= {"regularization", "regularization_grid"}
    assert len(cv_results["regularization"]) == 3
    assert all(h["num_epochs"] == 1 for h in histories)
    assert np.mean(cv_results["test_corr"]) > 0.9
    assert (tmp_path / "best_model_fold1.pt").exists()
