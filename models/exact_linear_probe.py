"""Linear probe fit exactly in sample (kernel) space with an L2 penalty chosen on validation.

Frozen foundation features have far more columns (electrodes x model width) than
rows, so every fit works with the n_train x n_train Gram matrix of fold-standardized
features rather than the feature covariance. Per fold:

1. Standardize features with training-row mean and std (one pass over feature blocks).
2. Build K = [train; val] x train Gram blocks for every fold at once (one pass over
   pairs of feature blocks), eigendecompose K_tr = U diag(e) U^T, and cache the result
   on the lag data so null repetitions reuse it.
3. Sweep the regularization grid on the validation split:
   - mse: kernel ridge, alpha = U diag(1 / (e + lam)) U^T (y - mean(y)).
   - bce_with_logits / cross_entropy: logistic ridge on exact coordinates
     T = U diag(sqrt(e)), which is equivalent to logistic ridge on the features,
     solved on the device with preconditioned L-BFGS warm started along the grid.
4. Map the chosen dual solution back to an ordinary linear layer on raw features,
   so evaluation, checkpoints, and saved predictions use the normal model path.

Test rows are never used for fitting or selection.
"""

import time
import warnings

import numpy as np
import torch
import torch.nn as nn

from core import registry

_LOSS_KINDS = {
    "mse": "ridge",
    "bce_with_logits": "binary",
    "cross_entropy": "multiclass",
}
_CACHE_KEY = "exact_linear_probe_folds"


class ExactLinearProbe(nn.Module):
    """Linear readout whose weights are set by `fit_exact`, not by gradient descent."""

    def __init__(
        self,
        output_dim: int,
        lambda_exponents=(-4.0, 4.0),
        num_lambdas: int = 17,
        max_iter: int = 1000,
    ):
        super().__init__()
        self.output_dim = int(output_dim)
        self.linear = nn.LazyLinear(self.output_dim)
        self.lambda_exponents = tuple(float(e) for e in lambda_exponents)
        self.num_lambdas = int(num_lambdas)
        self.max_iter = int(max_iter)

    def forward(self, x, **kwargs):
        x = self.linear(x.flatten(1))
        return x.squeeze(-1) if x.shape[-1] == 1 else x

    def fit_exact(
        self, lag_data, folds, fold_position, target_splits, training_params, score, device
    ):
        """Fit one fold and select the penalty on its validation split.

        Args:
            lag_data: `InMemoryLagData` or `PreprocessedChunkStore` for this lag.
            folds: every selected `(train, val, test)` fold of the lag, so the
                Gram pass can serve all folds at once.
            fold_position: index of the fold being fit within `folds`.
            target_splits: this fold's (normalized, possibly shuffled) targets.
            training_params: provides losses and the selection metric.
            score: `score(outputs, targets) -> metrics dict`, as in evaluation;
                used to pick the penalty on the validation split.
            device: torch device for the linear algebra.

        Returns:
            dict with the penalty grid `regularizations`, per-penalty
            `val_scores`, the selected `best_index`, the selected
            `regularization` strength, and per-step `timings` in seconds.
        """
        kind = _loss_kind(training_params)
        timings = {}
        start = time.time()
        fold = _fold_decompositions(lag_data, folds, device)[fold_position]
        timings["decomposition"] = time.time() - start
        U, eig, KvaU = (fold[k].to(device) for k in ("U", "eig", "KvaU"))
        n_train = U.shape[0]
        lambdas = (eig.sum().item() / n_train) * np.logspace(
            *self.lambda_exponents, self.num_lambdas
        )[::-1]  # strongest first, so logistic fits can warm start

        y_train, y_val = target_splits["train"], target_splits["val"]
        start = time.time()
        if kind == "ridge":
            fits = _ridge_path(U, eig, KvaU, y_train, lambdas)
        else:
            fits = _logistic_path(
                U, eig, KvaU, y_train, lambdas, kind, self.output_dim, self.max_iter
            )

        timings["penalty_fits"] = time.time() - start
        start = time.time()
        val_scores = [score(_as_outputs(fit["val"]), y_val) for fit in fits]
        timings["penalty_scoring"] = time.time() - start

        metric = training_params.early_stopping_metric
        values = np.array([s[metric] for s in val_scores], dtype=float)
        best = int(
            np.nanargmin(values)
            if training_params.smaller_is_better
            else np.nanargmax(values)
        )

        if best in (0, len(lambdas) - 1):
            warnings.warn(
                f"exact_linear_probe selected regularization {lambdas[best]:.3g}, at the "
                f"{'strong' if best == 0 else 'weak'} end of the grid; consider widening "
                "lambda_exponents.",
                stacklevel=2,
            )

        start = time.time()
        weights, bias = _primal_weights(
            lag_data, folds[fold_position][0], fold, fits[best], device
        )
        timings["weights"] = time.time() - start
        self.linear(torch.zeros(1, weights.shape[0], device=device))  # materialize
        with torch.no_grad():
            self.linear.weight.copy_(weights.T.to(self.linear.weight))
            self.linear.bias.copy_(bias.to(self.linear.bias))

        return {
            "regularizations": [float(lam) for lam in lambdas],
            "val_scores": val_scores,
            "best_index": best,
            "regularization": float(lambdas[best]),
            "timings": timings,
        }


def _loss_kind(training_params):
    losses = list(training_params.losses)
    if len(losses) != 1 or losses[0] not in _LOSS_KINDS:
        raise ValueError(
            "exact_linear_probe supports a single loss from "
            f"{sorted(_LOSS_KINDS)}; got {losses}."
        )
    return _LOSS_KINDS[losses[0]]


def _as_outputs(values):
    """Match the shapes the probe's forward produces (squeezed when one output)."""
    values = values.to(torch.float32).cpu()
    return values.squeeze(-1) if values.shape[-1] == 1 else values


def _ridge_path(U, eig, KvaU, y_train, lambdas):
    Y = y_train.reshape(len(y_train), -1).to(U)
    intercept = Y.mean(0)
    projected = U.T @ (Y - intercept)
    fits = []
    for lam in lambdas:
        shrink = 1.0 / (eig + lam)
        coef = shrink[:, None] * projected
        fits.append(
            {
                "val": KvaU @ coef + intercept,
                "alpha": U @ coef,
                "intercept": intercept,
            }
        )
    return fits


def _logistic_path(U, eig, KvaU, y_train, lambdas, kind, output_dim, max_iter):
    if kind == "binary" and output_dim != 1:
        raise ValueError("bce_with_logits needs output_dim: 1.")
    root = eig.sqrt()
    T_train = U * root
    T_val = KvaU / root
    if kind == "binary":
        targets = y_train.reshape(-1, 1).to(U)
    else:
        targets = y_train.reshape(-1).to(device=U.device, dtype=torch.long)
        if targets.min() < 0 or targets.max() >= output_dim:
            raise ValueError(f"cross_entropy labels must lie in [0, {output_dim}).")

    beta = U.new_zeros(U.shape[1], output_dim)
    bias = U.new_zeros(output_dim)
    fits = []
    for lam in lambdas:  # strongest first: each fit warm starts the next
        beta, bias = _fit_logistic(T_train, eig, targets, kind, lam, beta, bias, max_iter)
        fits.append(
            {
                "val": T_val @ beta + bias,
                # w = Z_train^T U diag(1 / sqrt(e)) beta
                "alpha": U @ (beta / root[:, None]),
                "intercept": bias,
            }
        )
    return fits


# Upper bound on the logistic loss curvature (sigma * (1 - sigma) <= 1/4).
_CURVATURE = 0.25


def _fit_logistic(T, eig, targets, kind, lam, beta0, bias0, max_iter, tol=1e-10):
    """Minimize sum(loss(T beta + b)) + lam * ||beta||^2 with preconditioned L-BFGS.

    T = U diag(sqrt(e)) has orthogonal columns with T^T T = diag(e), so the Hessian
    is close to diag(c * e + 2 * lam) for the curvature c of the loss. Optimizing
    scaled coordinates gamma = beta / scale with scale = (c * e + 2 * lam)^-1/2
    makes the problem well conditioned at every penalty, including weak ones where
    the unpenalized problem is separable.
    """
    n = T.shape[0]
    scale = (n / (_CURVATURE * eig + 2.0 * lam)).sqrt()[:, None]
    bias_scale = 1.0 / np.sqrt(_CURVATURE)
    gamma = (beta0 / scale).clone().requires_grad_(True)
    gamma_bias = (bias0 / bias_scale).clone().requires_grad_(True)

    def objective():
        beta = scale * gamma
        logits = T @ beta + bias_scale * gamma_bias
        if kind == "binary":
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, targets, reduction="sum"
            )
        else:
            loss = nn.functional.cross_entropy(logits, targets, reduction="sum")
        return (loss + lam * beta.square().sum()) / n

    optimizer = torch.optim.LBFGS(
        [gamma, gamma_bias],
        lr=1.0,
        max_iter=max_iter,
        history_size=20,
        tolerance_grad=tol,
        tolerance_change=1e-15,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        value = objective()
        value.backward()
        return value

    optimizer.step(closure)
    closure()
    grad_norm = max(gamma.grad.abs().max().item(), gamma_bias.grad.abs().max().item())
    if grad_norm > 1e-6:  # well above the float64 stopping floor
        warnings.warn(
            f"exact_linear_probe logistic fit at regularization {lam:.3g} stopped with "
            f"gradient {grad_norm:.2g} after max_iter={max_iter}.",
            stacklevel=2,
        )
    with torch.no_grad():
        return scale * gamma.detach(), bias_scale * gamma_bias.detach()


def _flat_block(lag_data, block_idx, device):
    rows, features = lag_data.feature_block(block_idx)
    return rows, features.reshape(len(rows), -1).to(device, torch.float64)


def _positions(indices, n_rows):
    positions = np.full(n_rows, -1, dtype=np.int64)
    positions[np.asarray(indices, dtype=np.int64)] = np.arange(len(indices))
    return positions


def _fold_decompositions(lag_data, folds, device):
    """Standardization stats and Gram eigendecompositions for every fold, cached per lag."""
    key = tuple(
        (np.asarray(tr).tobytes(), np.asarray(va).tobytes()) for tr, va, _ in folds
    )
    cached = lag_data.cache.get(_CACHE_KEY)
    if cached is not None and cached[0] == key:
        return cached[1]

    n_rows = len(lag_data.targets)
    train_pos = [_positions(tr, n_rows) for tr, _, _ in folds]
    left_pos = [_positions(np.concatenate([tr, va]), n_rows) for tr, va, _ in folds]
    num_blocks = lag_data.num_feature_blocks

    # Pass 1: training-row mean and std per fold.
    sums = sq_sums = None
    for block_idx in range(num_blocks):
        rows, X = _flat_block(lag_data, block_idx, device)
        if sums is None:
            sums = [X.new_zeros(X.shape[1]) for _ in folds]
            sq_sums = [X.new_zeros(X.shape[1]) for _ in folds]
        for f in range(len(folds)):
            mask = torch.as_tensor(train_pos[f][rows] >= 0, device=device)
            sums[f] += X[mask].sum(0)
            sq_sums[f] += X[mask].square().sum(0)
    means, stds = [], []
    for f, (tr, _, _) in enumerate(folds):
        mean = sums[f] / len(tr)
        std = (sq_sums[f] / len(tr) - mean.square()).clamp_min(0).sqrt()
        means.append(mean)
        stds.append(torch.where(std > 0, std, torch.ones_like(std)))

    # Pass 2: [train; val] x train Gram blocks of standardized features.
    grams = [
        torch.zeros(len(tr) + len(va), len(tr), dtype=torch.float64, device=device)
        for tr, va, _ in folds
    ]

    def add_block(f, rows_a, X_a, rows_b, X_b):
        left = left_pos[f][rows_a]
        right = train_pos[f][rows_b]
        keep_a, keep_b = left >= 0, right >= 0
        if not keep_a.any() or not keep_b.any():
            return
        A = (X_a[torch.as_tensor(keep_a, device=device)] - means[f]) / stds[f]
        B = (X_b[torch.as_tensor(keep_b, device=device)] - means[f]) / stds[f]
        li = torch.as_tensor(left[keep_a], device=device)
        ri = torch.as_tensor(right[keep_b], device=device)
        grams[f][li[:, None], ri[None, :]] = A @ B.T

    for a in range(num_blocks):
        rows_a, X_a = _flat_block(lag_data, a, device)
        for b in range(a, num_blocks):
            rows_b, X_b = (rows_a, X_a) if b == a else _flat_block(lag_data, b, device)
            for f in range(len(folds)):
                add_block(f, rows_a, X_a, rows_b, X_b)
                if b != a:
                    add_block(f, rows_b, X_b, rows_a, X_a)

    decompositions = []
    for f, (tr, _, _) in enumerate(folds):
        K_train, K_val = grams[f][: len(tr)], grams[f][len(tr) :]
        eig, U = torch.linalg.eigh(K_train)
        # Drop the null space of the training rows (it cannot affect predictions).
        tol = eig.max() * len(tr) * torch.finfo(torch.float64).eps
        keep = eig > tol
        U, eig = U[:, keep], eig[keep]
        decompositions.append(
            {
                "mean": means[f].cpu(),
                "std": stds[f].cpu(),
                "U": U.cpu(),
                "eig": eig.cpu(),
                "KvaU": (K_val @ U).cpu(),
            }
        )
        grams[f] = None
    lag_data.cache[_CACHE_KEY] = (key, decompositions)
    return decompositions


def _primal_weights(lag_data, train_indices, fold, fit, device):
    """Return raw-feature weights and bias for w_std = Z_train_std^T alpha."""
    mean, std = fold["mean"].to(device), fold["std"].to(device)
    alpha = fit["alpha"].to(device)
    train_pos = _positions(train_indices, len(lag_data.targets))
    weights_std = None
    for block_idx in range(lag_data.num_feature_blocks):
        rows, X = _flat_block(lag_data, block_idx, device)
        positions = train_pos[rows]
        keep = positions >= 0
        if weights_std is None:
            weights_std = X.new_zeros(X.shape[1], alpha.shape[1])
        if not keep.any():
            continue
        X_std = (X[torch.as_tensor(keep, device=device)] - mean) / std
        weights_std += X_std.T @ alpha[torch.as_tensor(positions[keep], device=device)]
    weights = weights_std / std[:, None]
    bias = fit["intercept"].to(device) - mean @ weights
    return weights, bias


@registry.register_model_constructor("exact_linear_probe")
def create_exact_linear_probe(model_params):
    if model_params.get("output_dim") is None:
        raise ValueError("exact_linear_probe requires output_dim.")
    return ExactLinearProbe(
        output_dim=model_params["output_dim"],
        lambda_exponents=model_params.get("lambda_exponents", (-4.0, 4.0)),
        num_lambdas=model_params.get("num_lambdas", 17),
        max_iter=model_params.get("max_iter", 1000),
    )
